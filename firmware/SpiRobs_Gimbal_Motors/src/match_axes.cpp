#include <Arduino.h>
#include <Wire.h>
#include <SimpleFOC.h>
#include <math.h>

// One-shot search: drive each Mini in open loop and see which AS5600 moves.
constexpr int PIN_I2C_SDA = 21;
constexpr int PIN_I2C_SCL = 22;
constexpr uint8_t MUX_ADDRESS = 0x70;
constexpr uint8_t AS5600_ADDRESS = 0x36;
constexpr int AXIS_COUNT = 4;
constexpr float MOVE_RAD_S = 0.9f;
constexpr uint32_t MOVE_MS = 1000;

struct AxisPins {
  int in1;
  int in2;
  int in3;
  int enable;
};

constexpr AxisPins AXIS_PINS[AXIS_COUNT] = {
    {26, 25, 33, 32},
    {13, 14, 27, 2},
    {5, 18, 19, 23},
    {15, 4, 16, 17},
};

BLDCDriver3PWM driver0(AXIS_PINS[0].in1, AXIS_PINS[0].in2, AXIS_PINS[0].in3, AXIS_PINS[0].enable);
BLDCDriver3PWM driver1(AXIS_PINS[1].in1, AXIS_PINS[1].in2, AXIS_PINS[1].in3, AXIS_PINS[1].enable);
BLDCDriver3PWM driver2(AXIS_PINS[2].in1, AXIS_PINS[2].in2, AXIS_PINS[2].in3, AXIS_PINS[2].enable);
BLDCDriver3PWM driver3(AXIS_PINS[3].in1, AXIS_PINS[3].in2, AXIS_PINS[3].in3, AXIS_PINS[3].enable);
BLDCDriver3PWM* drivers[AXIS_COUNT] = {&driver0, &driver1, &driver2, &driver3};
BLDCMotor motors[AXIS_COUNT] = {BLDCMotor(7), BLDCMotor(7), BLDCMotor(7), BLDCMotor(7)};

bool selectChannel(uint8_t channel) {
  Wire.beginTransmission(MUX_ADDRESS);
  Wire.write(static_cast<uint8_t>(1u << channel));
  return Wire.endTransmission(true) == 0;
}

bool readDegrees(uint8_t channel, float& degrees) {
  if (!selectChannel(channel)) return false;
  Wire.beginTransmission(AS5600_ADDRESS);
  Wire.write(0x0C);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(AS5600_ADDRESS, static_cast<uint8_t>(2)) != 2) return false;
  const uint16_t raw = (static_cast<uint16_t>(Wire.read()) << 8 | Wire.read()) & 0x0FFF;
  degrees = raw * 360.0f / 4096.0f;
  return true;
}

float wrapDelta(float from, float to) {
  float delta = to - from;
  while (delta > 180.0f) delta -= 360.0f;
  while (delta < -180.0f) delta += 360.0f;
  return delta;
}

void coastAll() {
  for (int axis = 0; axis < AXIS_COUNT; ++axis) {
    pinMode(AXIS_PINS[axis].enable, OUTPUT);
    digitalWrite(AXIS_PINS[axis].enable, LOW);
    drivers[axis]->disable();
  }
}

void testDriver(int axis, float voltage, float speed, uint32_t durationMs) {
  coastAll();
  delay(200);

  float start[AXIS_COUNT];
  float previous[AXIS_COUNT];
  float unwrapped[AXIS_COUNT] = {};
  bool seen[AXIS_COUNT] = {};
  for (int encoder = 0; encoder < AXIS_COUNT; ++encoder) {
    seen[encoder] = readDegrees(encoder, start[encoder]);
    previous[encoder] = start[encoder];
  }

  BLDCMotor& motor = motors[axis];
  drivers[axis]->voltage_limit = voltage;
  motor.controller = MotionControlType::velocity_openloop;
  motor.voltage_limit = voltage;
  motor.velocity_limit = 20.0f;
  motor.enable();

  const uint32_t started = millis();
  uint32_t lastSample = 0;
  while (millis() - started < durationMs) {
    motor.loopFOC();
    motor.move(speed);
    if (millis() - lastSample < 40) continue;
    lastSample = millis();
    for (int encoder = 0; encoder < AXIS_COUNT; ++encoder) {
      float now = 0.0f;
      if (!readDegrees(encoder, now)) continue;
      unwrapped[encoder] += wrapDelta(previous[encoder], now);
      previous[encoder] = now;
    }
  }
  motor.disable();
  coastAll();

  Serial.printf("Driver %d %.1fV %+.1frad/s %lums:", axis + 1, voltage, speed, static_cast<unsigned long>(durationMs));
  int best = -1;
  float bestMagnitude = 8.0f;
  for (int encoder = 0; encoder < AXIS_COUNT; ++encoder) {
    if (!seen[encoder]) {
      Serial.printf(" E%d=missing", encoder + 1);
      continue;
    }
    Serial.printf(" E%d=%+.1f", encoder + 1, unwrapped[encoder]);
    const float magnitude = fabsf(unwrapped[encoder]);
    if (magnitude > bestMagnitude) {
      bestMagnitude = magnitude;
      best = encoder;
    }
  }
  if (best < 0) Serial.println(" -> no encoder moved");
  else Serial.printf(" -> encoder %d\n", best + 1);
}

void setup() {
  for (int axis = 0; axis < AXIS_COUNT; ++axis) {
    pinMode(AXIS_PINS[axis].enable, OUTPUT);
    digitalWrite(AXIS_PINS[axis].enable, LOW);
  }
  Serial.begin(115200);
  delay(400);
  Serial.println("Driver/encoder search. Each driver turns for 1.5 s at 1.2 V.");

  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(400000);
  Wire.setTimeOut(10);

  for (int axis = 0; axis < AXIS_COUNT; ++axis) {
    drivers[axis]->voltage_power_supply = 12.0f;
    drivers[axis]->voltage_limit = 1.2f;
    drivers[axis]->pwm_frequency = 25000;
    if (!drivers[axis]->init()) {
      Serial.printf("ERROR: driver %d PWM init failed.\n", axis + 1);
      continue;
    }
    drivers[axis]->disable();
    motors[axis].linkDriver(drivers[axis]);
    motors[axis].init();
    motors[axis].disable();
  }

  coastAll();
  Serial.println("Ready. Send 1, 2, 3, or 4 to turn that driver. x coasts all.");
}

void loop() {
  if (!Serial.available()) return;
  const char command = static_cast<char>(Serial.read());
  if (command == '\r' || command == '\n') return;
  if (command >= '1' && command <= '4') testDriver(command - '1', 1.2f, 2.0f, 1500);
  else if (command == 's' || command == 'S') {
    testDriver(1, 1.2f, 2.0f, 1500);
    testDriver(1, 1.2f, -2.0f, 1500);
    testDriver(1, 1.0f, 0.9f, 3000);
    testDriver(0, 1.2f, 2.0f, 1500);
  }
  else if (command == 'x' || command == 'X') {
    coastAll();
    Serial.println("All drivers off.");
  }
}
