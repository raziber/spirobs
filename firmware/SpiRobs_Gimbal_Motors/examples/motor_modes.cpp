#include <Arduino.h>
#include <Wire.h>
#include <SimpleFOC.h>
#include <math.h>

// ESP32-S3 -> SimpleFOC Mini v1.0
constexpr int PIN_IN1 = 4;
constexpr int PIN_IN2 = 5;
constexpr int PIN_IN3 = 6;
constexpr int PIN_ENABLE = 7;

// ESP32-S3 -> AS5600
constexpr int PIN_I2C_SDA = 8;
constexpr int PIN_I2C_SCL = 9;
constexpr uint8_t AS5600_ADDRESS = 0x36;

// Check these against the motor label/datasheet and your bench supply before use.
// A typical 2804 outrunner has 14 magnets (7 pole pairs), but 2804 is only a size code.
constexpr int MOTOR_POLE_PAIRS = 7;
constexpr float SUPPLY_VOLTAGE_V = 12.0f;

// Start gently: 3 rad/s is about 29 shaft RPM. Keep the voltage cap low for the first spin.
constexpr float START_SPEED_RAD_S = 3.0f;
constexpr float MAX_SPEED_RAD_S = 6.0f;
constexpr float MAX_PHASE_VOLTAGE_V = 3.0f;
constexpr float SENSOR_ALIGNMENT_VOLTAGE_V = 1.0f;
constexpr int KNOB_POSITIONS = 20;
constexpr float FULL_TURN_RAD = 2.0f * PI;
constexpr float KNOB_STEP_RAD = FULL_TURN_RAD / KNOB_POSITIONS;
constexpr float POSITION_GAIN = 10.0f;

enum class TestMode { Speed, HoldZero, Knob };
TestMode mode = TestMode::Speed;
float zeroAngleRad = 0.0f;
float targetAngleRad = 0.0f;
long knobIndex = 0;

MagneticSensorI2C sensor = MagneticSensorI2C(AS5600_I2C);
BLDCDriver3PWM driver = BLDCDriver3PWM(PIN_IN1, PIN_IN2, PIN_IN3, PIN_ENABLE);
BLDCMotor motor = BLDCMotor(MOTOR_POLE_PAIRS);

bool motorReady = false;
bool motorRunning = false;
bool driverReady = false;
float targetVelocityRadS = START_SPEED_RAD_S;
uint32_t lastReportMs = 0;
uint32_t lastPlotMs = 0;

void printHelp() {
  Serial.println("Commands: s=speed, p=hold zero, k=20-position knob, z=set zero here");
  Serial.println("          x=stop, +=faster, -=slower, ?=help");
  Serial.println("Speed units: rad/s. Stop leaves the driver disabled.");
}

void stopMotor() {
  targetVelocityRadS = 0.0f;
  motorRunning = false;
  if (motorReady) {
    motor.disable();
  } else if (driverReady) {
    driver.disable();
  } else {
    digitalWrite(PIN_ENABLE, LOW);
  }
  Serial.println("Motor stopped; driver disabled.");
}

bool prepareMotor() {
  if (!driverReady) {
    Serial.println("ERROR: startup failed. Check the sensor/driver and reset before starting.");
    return false;
  }
  if (motorRunning) {
    return true;
  }

  if (!motorReady) {
    motor.voltage_sensor_align = SENSOR_ALIGNMENT_VOLTAGE_V;
    motor.velocity_limit = MAX_SPEED_RAD_S;
    motor.voltage_limit = MAX_PHASE_VOLTAGE_V;
    motor.P_angle.P = POSITION_GAIN;
    motor.controller = MotionControlType::velocity;
    motor.torque_controller = TorqueControlType::voltage;
    motor.linkDriver(&driver);
    motor.linkSensor(&sensor);

    motor.init();
    if (motor.motor_status == FOCMotorStatus::motor_init_failed) {
      Serial.println("ERROR: motor initialization failed; driver disabled.");
      driver.disable();
      return false;
    }

    // This aligns the rotor and can move it briefly. Keep the shaft clear.
    if (!motor.initFOC()) {
      Serial.println("ERROR: FOC/sensor alignment failed; driver disabled.");
      motor.disable();
      return false;
    }
    motorReady = true;
    zeroAngleRad = motor.shaftAngle();
    Serial.println("FOC ready.");
  } else {
    motor.enable();
  }

  motorRunning = true;
  return true;
}

void selectMode(TestMode nextMode) {
  if (!prepareMotor()) return;
  motor.loopFOC();
  const float angle = motor.shaftAngle();
  mode = nextMode;
  motor.PID_velocity.reset();
  motor.P_angle.reset();
  if (mode == TestMode::Speed) {
    motor.controller = MotionControlType::velocity;
    targetVelocityRadS = START_SPEED_RAD_S;
    Serial.println("Speed mode: 3 rad/s.");
  } else {
    motor.controller = MotionControlType::angle;
    if (mode == TestMode::HoldZero) {
      // Choose the nearest equivalent zero, avoiding a whole-turn rewind.
      targetAngleRad = zeroAngleRad + roundf((angle - zeroAngleRad) / FULL_TURN_RAD) * FULL_TURN_RAD;
      Serial.println("Position mode: holding zero.");
    } else {
      knobIndex = lroundf((angle - zeroAngleRad) / KNOB_STEP_RAD);
      targetAngleRad = zeroAngleRad + knobIndex * KNOB_STEP_RAD;
      Serial.println("Knob mode: 20 positions per turn, spaced 18 degrees apart.");
    }
  }
  // Apply the new controller's target immediately, before acknowledging it.
  motor.move(mode == TestMode::Speed ? targetVelocityRadS : targetAngleRad);
  Serial.printf("Controller=%s, enabled=%d, applied target=%.3f\n",
                motor.controller == MotionControlType::velocity ? "velocity" : "angle",
                motor.enabled, motor.target);
}

void handleSerial() {
  while (Serial.available() > 0) {
    const char command = static_cast<char>(Serial.read());
    switch (command) {
      case 's':
      case 'S':
        selectMode(TestMode::Speed);
        break;
      case 'p':
      case 'P':
        selectMode(TestMode::HoldZero);
        break;
      case 'k':
      case 'K':
        selectMode(TestMode::Knob);
        break;
      case 'z':
      case 'Z':
        if (!motorReady) {
          Serial.println("Select a mode first to align FOC before setting zero.");
          break;
        }
        sensor.update();
        zeroAngleRad = motor.shaftAngle();
        targetAngleRad = zeroAngleRad;
        knobIndex = 0;
        motor.PID_velocity.reset();
        Serial.println("Zero set to the current shaft position.");
        break;
      case 'x':
      case 'X':
        stopMotor();
        break;
      case '+':
        if (mode != TestMode::Speed) break;
        targetVelocityRadS = min(targetVelocityRadS + 0.5f, MAX_SPEED_RAD_S);
        Serial.printf("Target: %.1f rad/s\n", targetVelocityRadS);
        break;
      case '-':
        if (mode != TestMode::Speed) break;
        targetVelocityRadS = max(targetVelocityRadS - 0.5f, 0.0f);
        Serial.printf("Target: %.1f rad/s\n", targetVelocityRadS);
        break;
      case '?':
      case 'h':
      case 'H':
        printHelp();
        break;
      case '\r':
      case '\n':
        break;
      default:
        Serial.println("Unknown command. Send ? for help.");
        break;
    }
  }
}

void setup() {
  // Keep the driver disabled while the MCU and sensor start up.
  pinMode(PIN_ENABLE, OUTPUT);
  digitalWrite(PIN_ENABLE, LOW);

  Serial.begin(115200);
  delay(300);
  Serial.println("SimpleFOC Mini + AS5600 speed, position, and knob test");

  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(400000);
  Wire.beginTransmission(AS5600_ADDRESS);
  if (Wire.endTransmission() != 0) {
    Serial.println("ERROR: AS5600 not found at I2C address 0x36. Driver remains disabled.");
    printHelp();
    return;
  }
  sensor.init(&Wire);

  driver.voltage_power_supply = SUPPLY_VOLTAGE_V;
  driver.voltage_limit = MAX_PHASE_VOLTAGE_V;
  if (!driver.init()) {
    Serial.println("ERROR: PWM driver initialization failed. Driver remains disabled.");
    printHelp();
    return;
  }
  driverReady = true;
  driver.disable();

  Serial.println("AS5600 and PWM driver ready. Select s, p, or k to enable the motor.");
  Serial.printf("Configured supply %.1f V; phase-voltage cap %.1f V; pole pairs %d.\n",
                SUPPLY_VOLTAGE_V, MAX_PHASE_VOLTAGE_V, MOTOR_POLE_PAIRS);
  printHelp();
}

void loop() {
  handleSerial();

  if (motorRunning) {
    motor.loopFOC();
    if (mode == TestMode::Knob) {
      // Unwrapped shaft angles keep the detents continuous across 0/360 degrees.
      const long nearestIndex = lroundf((motor.shaftAngle() - zeroAngleRad) / KNOB_STEP_RAD);
      if (nearestIndex != knobIndex) {
        knobIndex = nearestIndex;
        targetAngleRad = zeroAngleRad + knobIndex * KNOB_STEP_RAD;
        motor.PID_velocity.reset();
      }
    }
    motor.move(mode == TestMode::Speed ? targetVelocityRadS : targetAngleRad);

    const uint32_t now = millis();
    if (now - lastReportMs >= 250) {
      lastReportMs = now;
      if (mode == TestMode::Speed) {
        Serial.printf("speed: controller=%d enabled=%d target=%.2f rad/s measured=%.2f rad/s Uq=%.2f V\n",
                      static_cast<int>(motor.controller), motor.enabled,
                      motor.target, motor.shaft_velocity, motor.voltage.q);
      } else {
        const int detent = static_cast<int>((knobIndex % KNOB_POSITIONS + KNOB_POSITIONS) % KNOB_POSITIONS);
        Serial.printf("%s: controller=%d enabled=%d target=%.1f deg measured=%.1f deg error=%.1f deg speed=%.2f rad/s Uq=%.2f V\n",
                      mode == TestMode::Knob ? "knob" : "hold",
                      static_cast<int>(motor.controller), motor.enabled,
                      (targetAngleRad - zeroAngleRad) * 180.0f / PI,
                      (motor.shaft_angle - zeroAngleRad) * 180.0f / PI,
                      (targetAngleRad - motor.shaft_angle) * 180.0f / PI,
                      motor.shaft_velocity, motor.voltage.q);
        if (mode == TestMode::Knob) Serial.printf("knob index=%d\n", detent);
      }
    }
  } else if (driverReady) {
    sensor.update();
  }

  const uint32_t now = millis();
  if (driverReady && now - lastPlotMs >= 20) {
    lastPlotMs = now;
    // Teleplot samples use the encoder directly; velocity is measured, not commanded.
    Serial.printf(">encoder_deg:%.2f\n", sensor.getMechanicalAngle() * 180.0f / PI);
    Serial.printf(">encoder_velocity_rad_s:%.3f\n", sensor.getVelocity());
  }
}
