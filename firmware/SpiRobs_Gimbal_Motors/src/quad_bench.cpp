#include <Arduino.h>
#include <Wire.h>
#include <SimpleFOC.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ESP32-WROOM-32 on the DT-Y6549 terminal board.
// Phase order is IN1, IN2, IN3. Enables are separate so one driver can coast.
constexpr int PIN_I2C_SDA = 21;
constexpr int PIN_I2C_SCL = 22;
constexpr uint8_t MUX_ADDRESS = 0x70;
constexpr uint8_t AS5600_ADDRESS = 0x36;

constexpr int MOTOR_POLE_PAIRS = 7;
constexpr float SUPPLY_VOLTAGE_V = 12.0f;
constexpr float TORQUE_LIMIT_V = 12.0f;
constexpr float ALIGN_VOLTAGE_V = 1.0f;
constexpr float NUDGE_DEGREES = 20.0f;
constexpr float NUDGE_RAD_S = 0.7f;
constexpr float NUDGE_VOLTAGE_V = 1.5f;
constexpr int AXIS_COUNT = 4;

struct AxisPins {
  int in1;
  int in2;
  int in3;
  int enable;
  uint8_t channel;
};

// Mux channels were measured by driving each Mini in open loop.
// Drivers 1 and 2 move encoders 3 and 4. Drivers 3 and 4 move encoders 1 and 2.
constexpr AxisPins AXIS_PINS[AXIS_COUNT] = {
    {26, 25, 33, 32, 2},
    {13, 14, 27, 2, 3},
    {5, 18, 19, 23, 0},
    {15, 4, 16, 17, 1},
};

bool selectChannel(uint8_t channel) {
  Wire.beginTransmission(MUX_ADDRESS);
  Wire.write(static_cast<uint8_t>(1u << channel));
  return Wire.endTransmission(true) == 0;
}

void restoreBus() {
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(400000);
  Wire.setTimeOut(10);
}

class MuxSensor : public Sensor {
 public:
  MuxSensor(uint8_t channel, MagneticSensorI2C& device) : channel_(channel), device_(device) {}

  bool begin() {
    if (!selectChannel(channel_)) return false;
    Wire.beginTransmission(AS5600_ADDRESS);
    const uint8_t error = Wire.endTransmission(true);
    if (error != 0) return false;
    device_.init(&Wire);
    restoreBus();
    return true;
  }

  float getSensorAngle() override {
    if (!selectChannel(channel_)) return lastAngle_;
    lastAngle_ = device_.getSensorAngle();
    return lastAngle_;
  }

 private:
  uint8_t channel_;
  MagneticSensorI2C& device_;
  float lastAngle_ = 0.0f;
};

MagneticSensorI2C raw0(AS5600_I2C);
MagneticSensorI2C raw1(AS5600_I2C);
MagneticSensorI2C raw2(AS5600_I2C);
MagneticSensorI2C raw3(AS5600_I2C);
MuxSensor sensor0(2, raw0);
MuxSensor sensor1(3, raw1);
MuxSensor sensor2(0, raw2);
MuxSensor sensor3(1, raw3);

BLDCDriver3PWM driver0(AXIS_PINS[0].in1, AXIS_PINS[0].in2, AXIS_PINS[0].in3, AXIS_PINS[0].enable);
BLDCDriver3PWM driver1(AXIS_PINS[1].in1, AXIS_PINS[1].in2, AXIS_PINS[1].in3, AXIS_PINS[1].enable);
BLDCDriver3PWM driver2(AXIS_PINS[2].in1, AXIS_PINS[2].in2, AXIS_PINS[2].in3, AXIS_PINS[2].enable);
BLDCDriver3PWM driver3(AXIS_PINS[3].in1, AXIS_PINS[3].in2, AXIS_PINS[3].in3, AXIS_PINS[3].enable);
BLDCMotor motor0(MOTOR_POLE_PAIRS);
BLDCMotor motor1(MOTOR_POLE_PAIRS);
BLDCMotor motor2(MOTOR_POLE_PAIRS);
BLDCMotor motor3(MOTOR_POLE_PAIRS);

struct Axis {
  const char* name;
  MuxSensor* sensor;
  BLDCDriver3PWM* driver;
  BLDCMotor* motor;
  bool sensorReady;
  bool driverReady;
  bool focReady;
  bool running;
  float torque;
};

Axis axes[AXIS_COUNT] = {
    {"Motor 1", &sensor0, &driver0, &motor0, false, false, false, false, 0.0f},
    {"Motor 2", &sensor1, &driver1, &motor1, false, false, false, false, 0.0f},
    {"Motor 3", &sensor2, &driver2, &motor2, false, false, false, false, 0.0f},
    {"Motor 4", &sensor3, &driver3, &motor3, false, false, false, false, 0.0f},
};

int motorsOnSide[2] = {1, 1};
int singleAxis[2] = {0, 2};
bool torqueMode = false;
char serialLine[48];
size_t serialLineLength = 0;
uint32_t lastReportMs = 0;
uint32_t lastPlotMs = 0;

int sideOf(int axis) { return axis < 2 ? 0 : 1; }

int partnerOf(int axis) { return axis < 2 ? 1 : 3; }

bool sideAllows(int axis) {
  const int side = sideOf(axis);
  if (motorsOnSide[side] == 2) return true;
  return axis == singleAxis[side];
}

void holdEnableLow(int axis) {
  const int pin = AXIS_PINS[axis].enable;
  pinMode(pin, OUTPUT);
  digitalWrite(pin, LOW);
}

void coastAxis(int axis, bool announce) {
  Axis& item = axes[axis];
  item.torque = 0.0f;
  item.running = false;
  if (item.focReady) item.motor->disable();
  else if (item.driverReady) item.driver->disable();
  else holdEnableLow(axis);
  if (announce) Serial.printf("%s coasting.\n", item.name);
}

bool prepareAxis(int axis) {
  Axis& item = axes[axis];
  if (!sideAllows(axis)) {
    coastAxis(axis, false);
    Serial.printf("%s stays in coast. That side is set to 1 motor.\n", item.name);
    return false;
  }
  if (!item.driverReady || !item.sensorReady) {
    Serial.printf("ERROR: %s sensor=%s driver=%s.\n", item.name,
                  item.sensorReady ? "ready" : "missing",
                  item.driverReady ? "ready" : "failed");
    return false;
  }
  if (item.running) return true;

  item.motor->pole_pairs = MOTOR_POLE_PAIRS;
  item.motor->voltage_sensor_align = ALIGN_VOLTAGE_V;
  item.motor->velocity_limit = 20.0f;
  item.motor->voltage_limit = TORQUE_LIMIT_V;
  item.motor->torque_controller = TorqueControlType::voltage;
  item.motor->controller = MotionControlType::torque;

  if (!item.focReady) {
    item.motor->linkDriver(item.driver);
    item.motor->linkSensor(item.sensor);
    item.motor->init();
    if (item.motor->motor_status == FOCMotorStatus::motor_init_failed) {
      Serial.printf("ERROR: %s initialization failed; driver disabled.\n", item.name);
      item.driver->disable();
      return false;
    }
    Serial.printf("%s aligning. The shaft may move.\n", item.name);
    if (!item.motor->initFOC()) {
      Serial.printf("ERROR: %s FOC alignment failed; driver disabled.\n", item.name);
      item.motor->disable();
      return false;
    }
    item.focReady = true;
    const char* direction = item.motor->sensor_direction == Direction::CW ? "CW" :
                            item.motor->sensor_direction == Direction::CCW ? "CCW" : "unknown";
    Serial.printf("%s FOC ready. pole pairs %d, sensor direction %s.\n",
                  item.name, item.motor->pole_pairs, direction);
  } else {
    item.motor->enable();
  }

  item.running = true;
  torqueMode = true;
  return true;
}

bool setTorque(int axis, float requested) {
  if (!prepareAxis(axis)) return false;
  Axis& item = axes[axis];
  item.torque = constrain(requested, -TORQUE_LIMIT_V, TORQUE_LIMIT_V);
  item.motor->controller = MotionControlType::torque;
  item.motor->torque_controller = TorqueControlType::voltage;
  item.motor->voltage_limit = TORQUE_LIMIT_V;
  item.motor->move(item.torque);
  Serial.printf("%s torque target: %.2f V\n", item.name, item.torque);
  return true;
}

void setSide(int side, int count, int single) {
  if (count == 1) {
    if (sideOf(single) != side) {
      Serial.println("That motor is on the other side.");
      return;
    }
    singleAxis[side] = single;
    const int coasted = side == 0 ? 1 - single : 5 - single;
    coastAxis(coasted, false);
  }
  motorsOnSide[side] = count;
  if (count == 1) {
    Serial.printf("%s pair: %s only. %s coasting.\n",
                  side == 0 ? "Left" : "Right",
                  axes[singleAxis[side]].name,
                  axes[side == 0 ? 1 - singleAxis[side] : 5 - singleAxis[side]].name);
  } else {
    Serial.printf("%s pair: both motors available.\n", side == 0 ? "Left" : "Right");
  }
}

void stopAll() {
  torqueMode = false;
  for (int axis = 0; axis < AXIS_COUNT; ++axis) coastAxis(axis, false);
  Serial.println("All motors stopped; drivers disabled.");
}

void nudgeAxis(int axis, float direction) {
  Axis& item = axes[axis];
  if (!item.driverReady) {
    Serial.printf("ERROR: %s driver is not ready.\n", item.name);
    return;
  }

  item.running = false;
  item.torque = 0.0f;
  item.motor->linkDriver(item.driver);
  item.motor->controller = MotionControlType::velocity_openloop;
  item.motor->voltage_limit = NUDGE_VOLTAGE_V;
  item.motor->velocity_limit = 20.0f;
  if (!item.focReady) item.motor->init();
  item.motor->enable();

  const float degrees = direction * NUDGE_DEGREES;
  Serial.printf("%s moving %+.0f deg.\n", item.name, degrees);
  const uint32_t durationMs = static_cast<uint32_t>(fabsf(NUDGE_DEGREES * PI / 180.0f / NUDGE_RAD_S) * 1000.0f);
  const uint32_t started = millis();
  while (millis() - started < durationMs) {
    item.motor->loopFOC();
    item.motor->move(direction * NUDGE_RAD_S);
  }

  item.motor->disable();
  item.motor->controller = MotionControlType::torque;
  item.motor->torque_controller = TorqueControlType::voltage;
  item.motor->voltage_limit = TORQUE_LIMIT_V;
  Serial.printf("%s nudged, now coasting.\n", item.name);
}

void printHelp() {
  Serial.println("Commands: L1/L2 pick one left motor. R3/R4 pick one right motor.");
  Serial.println("          LB and RB use both motors on that side.");
  Serial.println("          The other motor on a 1-motor side is forced into coast.");
  Serial.println("          M1=<volts> .. M4=<volts>, signed, -12 to +12.");
  Serial.println("          M1X .. M4X coast one driver. x coasts all.");
  Serial.println("          N1+ .. N4+ or N1- .. N4- move that driver about 20 deg, then coast.");
}

void processSerialLine(const char* line) {
  if ((line[0] == 'L' || line[0] == 'R') && line[2] == '\0') {
    const int side = line[0] == 'L' ? 0 : 1;
    if (line[1] == 'B' || line[1] == 'b') {
      setSide(side, 2, singleAxis[side]);
      return;
    }
    if (line[1] >= '1' && line[1] <= '4') {
      setSide(side, 1, line[1] - '1');
      return;
    }
  }
  if (strcmp(line, "x") == 0 || strcmp(line, "X") == 0) {
    stopAll();
    return;
  }
  if (strcmp(line, "t") == 0 || strcmp(line, "T") == 0) {
    torqueMode = true;
    Serial.println("Torque mode ready. Drivers stay off until a motor command.");
    return;
  }
  if (strcmp(line, "?") == 0) {
    printHelp();
    return;
  }

  if (line[0] == 'M' && line[1] >= '1' && line[1] <= '4' && line[2] == 'X' && line[3] == '\0') {
    coastAxis(line[1] - '1', true);
    return;
  }
  if (line[0] == 'N' && line[1] >= '1' && line[1] <= '4' &&
      (line[2] == '+' || line[2] == '-') && line[3] == '\0') {
    nudgeAxis(line[1] - '1', line[2] == '+' ? 1.0f : -1.0f);
    return;
  }
  if (line[0] == 'M' && line[1] >= '1' && line[1] <= '4' && line[2] == '=') {
    char* end = nullptr;
    const float value = strtof(line + 3, &end);
    if (end == line + 3 || *end != '\0' || !isfinite(value)) {
      Serial.println("Invalid torque value. Use M1=-2.0; limits are +/-12 V.");
      return;
    }
    setTorque(line[1] - '1', value);
    return;
  }

  Serial.println("Unknown command. Send ? for help.");
}

void handleSerial() {
  while (Serial.available() > 0) {
    const char ch = static_cast<char>(Serial.read());
    if (ch == '\r') continue;
    if (ch == '\n') {
      serialLine[serialLineLength] = '\0';
      if (serialLineLength > 0) processSerialLine(serialLine);
      serialLineLength = 0;
    } else if (serialLineLength < sizeof(serialLine) - 1) {
      serialLine[serialLineLength++] = ch;
    } else {
      serialLineLength = 0;
      Serial.println("Command too long; discarded.");
    }
  }
}

void setup() {
  for (int axis = 0; axis < AXIS_COUNT; ++axis) {
    holdEnableLow(axis);
    pinMode(AXIS_PINS[axis].in1, OUTPUT);
    pinMode(AXIS_PINS[axis].in2, OUTPUT);
    pinMode(AXIS_PINS[axis].in3, OUTPUT);
    digitalWrite(AXIS_PINS[axis].in1, LOW);
    digitalWrite(AXIS_PINS[axis].in2, LOW);
    digitalWrite(AXIS_PINS[axis].in3, LOW);
  }

  Serial.begin(115200);
  delay(300);
  Serial.println("Quad SimpleFOC Mini + TCA9548A");
  Serial.println("Each side defaults to 1 motor. The other driver is in coast.");

  restoreBus();
  Wire.beginTransmission(MUX_ADDRESS);
  const uint8_t muxError = Wire.endTransmission(true);
  if (muxError != 0) {
    Serial.printf("ERROR: TCA9548A not found at 0x70 (I2C error %u).\n", muxError);
  } else {
    Serial.println("TCA9548A ready on GPIO 21/22.");
  }

  for (int axis = 0; axis < AXIS_COUNT; ++axis) {
    Axis& item = axes[axis];
    item.sensorReady = muxError == 0 && item.sensor->begin();
    Serial.printf("%s AS5600 %s on mux channel %u.\n", item.name,
                  item.sensorReady ? "ready" : "missing", AXIS_PINS[axis].channel);

    item.driver->voltage_power_supply = SUPPLY_VOLTAGE_V;
    item.driver->voltage_limit = TORQUE_LIMIT_V;
    item.driver->pwm_frequency = 25000;
    if (!item.driver->init()) {
      item.driverReady = false;
      holdEnableLow(axis);
      Serial.printf("ERROR: %s PWM driver initialization failed.\n", item.name);
    } else {
      item.driverReady = true;
      item.driver->disable();
    }
  }

  Serial.printf("Supply %.1f V; normal-mode cap %.1f V; torque-mode cap %.1f V; pole pairs %d.\n",
                SUPPLY_VOLTAGE_V, 3.0f, TORQUE_LIMIT_V, MOTOR_POLE_PAIRS);
  printHelp();
}

void loop() {
  handleSerial();

  for (int axis = 0; axis < AXIS_COUNT; ++axis) {
    Axis& item = axes[axis];
    if (!item.running) continue;
    item.motor->controller = MotionControlType::torque;
    item.motor->torque_controller = TorqueControlType::voltage;
    item.motor->voltage_limit = TORQUE_LIMIT_V;
    item.motor->loopFOC();
    item.motor->move(item.torque);
  }

  const uint32_t now = millis();
  if (now - lastReportMs >= 250) {
    lastReportMs = now;
    for (int axis = 0; axis < AXIS_COUNT; ++axis) {
      Axis& item = axes[axis];
      const float speed = item.running ? item.motor->shaft_velocity : 0.0f;
      const float uq = item.running ? item.motor->voltage.q : 0.0f;
      const float angle = item.focReady ? item.motor->shaft_angle * 180.0f / PI : 0.0f;
      Serial.printf("M%d on=%d torque=%.2f V speed=%.2f rad/s Uq=%.2f angle=%.1f%s",
                    axis + 1, item.running ? 1 : 0, item.torque, speed, uq, angle,
                    axis == AXIS_COUNT - 1 ? "\n" : "; ");
    }
  }

  if (now - lastPlotMs >= 50) {
    lastPlotMs = now;
    for (int axis = 0; axis < AXIS_COUNT; ++axis) {
      Axis& item = axes[axis];
      if (!item.sensorReady) continue;
      if (!item.running) item.sensor->update();
      Serial.printf(">encoder%d_deg:%.2f\n", axis + 1, item.sensor->getMechanicalAngle() * 180.0f / PI);
      Serial.printf(">encoder%d_velocity_rad_s:%.3f\n", axis + 1, item.sensor->getVelocity());
    }
  }
}
