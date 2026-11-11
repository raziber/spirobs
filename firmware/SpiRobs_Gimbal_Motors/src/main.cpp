#include <Arduino.h>
#include <Wire.h>
#include <SimpleFOC.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ESP32-S3 -> SimpleFOC Mini v1.0
constexpr int PIN_IN1 = 4;
constexpr int PIN_IN2 = 5;
constexpr int PIN_IN3 = 6;
constexpr int PIN_ENABLE = 7;

// ESP32-S3 -> AS5600
constexpr int PIN_I2C_SDA = 8;
constexpr int PIN_I2C_SCL = 9;
// The second driver and encoder use the additional GPIOs from the proposed wiring.
constexpr int PIN2_IN1 = 10;
constexpr int PIN2_IN2 = 11;
constexpr int PIN2_IN3 = 12;
constexpr int PIN2_ENABLE = 13;
constexpr int PIN2_I2C_SDA = 15;
constexpr int PIN2_I2C_SCL = 16;
constexpr uint8_t AS5600_ADDRESS = 0x36;

// Check these against the motor label/datasheet and your bench supply before use.
// A typical 2804 outrunner has 14 magnets (7 pole pairs), but 2804 is only a size code.
constexpr int MOTOR_POLE_PAIRS = 7;
constexpr float SUPPLY_VOLTAGE_V = 12.0f;

// Start gently: 3 rad/s is about 29 shaft RPM. Keep the voltage cap low for the first spin.
constexpr float START_SPEED_RAD_S = 3.0f;
constexpr float MAX_SPEED_RAD_S = 6.0f;
constexpr float TUNE_MAX_SPEED_RAD_S = 15.0f;
constexpr float MAX_PHASE_VOLTAGE_V = 3.0f;
constexpr float TUNE_MIN_PHASE_VOLTAGE_V = 0.2f;
constexpr int TUNE_MIN_POLE_PAIRS = 1;
constexpr int TUNE_MAX_POLE_PAIRS = 21;
constexpr float TORQUE_TEST_VOLTAGE_LIMIT_V = 12.0f;
constexpr float MIN_PULL_VOLTAGE_V = 0.6f;
constexpr float M1_PULL_SIGN = 1.0f;
constexpr float M2_PULL_SIGN = -1.0f;
constexpr float TORQUE_RAMP_RATE_V_S = 0.25f;
constexpr float TOUCH_RAMP_V_S = 0.5f;
constexpr float TOUCH_MOVE_RAD_S = 0.4f;
constexpr float TOUCH_STALL_RAD_S = 0.12f;
constexpr float TOUCH_MIN_RISE_V = 0.35f;
constexpr uint32_t TOUCH_STALL_MS = 300;
constexpr float SENSOR_ALIGNMENT_VOLTAGE_V = 1.0f;
constexpr int KNOB_POSITIONS = 20;
constexpr float FULL_TURN_RAD = 2.0f * PI;
constexpr float KNOB_STEP_RAD = FULL_TURN_RAD / KNOB_POSITIONS;
constexpr float POSITION_GAIN = 10.0f;

enum class TestMode { Speed, HoldZero, Knob, Torque };
enum class PullPatternState { Idle, Packing, Reaching, Wrapping, Grasping };
TestMode mode = TestMode::Speed;
float zeroAngleRad = 0.0f;
float targetAngleRad = 0.0f;
long knobIndex = 0;

MagneticSensorI2C sensor = MagneticSensorI2C(AS5600_I2C);
BLDCDriver3PWM driver = BLDCDriver3PWM(PIN_IN1, PIN_IN2, PIN_IN3, PIN_ENABLE);
BLDCMotor motor = BLDCMotor(MOTOR_POLE_PAIRS);

bool motorInited = false;
bool motorReady = false;
bool motorRunning = false;
int activePolePairs = MOTOR_POLE_PAIRS;
float commandedSpeedRadS = START_SPEED_RAD_S;
float phaseVoltageV = MAX_PHASE_VOLTAGE_V;
bool driverReady = false;
bool sensorReady = false;
float targetVelocityRadS = START_SPEED_RAD_S;
uint32_t lastReportMs = 0;
uint32_t lastPlotMs = 0;

TwoWire& Wire2 = Wire1;
MagneticSensorI2C sensor2 = MagneticSensorI2C(AS5600_I2C);
BLDCDriver3PWM driver2 = BLDCDriver3PWM(PIN2_IN1, PIN2_IN2, PIN2_IN3, PIN2_ENABLE);
BLDCMotor motor2 = BLDCMotor(MOTOR_POLE_PAIRS);
bool sensor2Ready = false;
bool driver2Ready = false;
bool motor2Ready = false;
bool motor2Running = false;
bool dualTorqueMode = false;
bool pullPatternActive = false;
bool touchTestActive = false;
int touchRampAxis = 1;
bool touchSeenMotion = false;
uint32_t touchStallSinceMs = 0;
uint32_t touchLastMs = 0;
float touchRampVolts = MIN_PULL_VOLTAGE_V;
PullPatternState pullPatternState = PullPatternState::Idle;
uint32_t pullPatternStateStartedMs = 0;
float pullPatternPeak1V = MIN_PULL_VOLTAGE_V;
float pullPatternPeak2V = MIN_PULL_VOLTAGE_V;
float targetTorque1V = 0.0f;
float targetTorque2V = 0.0f;

char serialLine[32];
size_t serialLineLength = 0;

void printHelp() {
  Serial.println("Commands: s=speed, p=hold zero, k=20-position knob, t=dual torque, z=set zero here");
  Serial.println("          a=start pull pattern; n=next phase; x=stop both");
  Serial.println("          M1=<volts>, M2=<volts> (signed, -12.0 to +12.0); M1X/M2X stop one");
  Serial.println("          +=faster, -=slower in speed mode, ?=help");
  Serial.println("          pp=<1-21> pole pairs (stops and realigns on next s)");
  Serial.println("          spd=<rad/s> speed target 0 to 15; vq=<volts> phase cap 0.2 to 3");
  Serial.println("Torque mode holds string tension: Motor 1 at +0.6 V, Motor 2 at -0.6 V.");
  Serial.println("          ten1=<0-12>, ten2=<0-12> set pull tension; sign is applied for you");
  Serial.println("          touch1 / touch2: hold the other motor at 0.6 V and ramp until the shaft stalls");
  Serial.println("Stop leaves the driver disabled.");
}

void stopMotor() {
  targetVelocityRadS = 0.0f;
  motorRunning = false;
  motor2Running = false;
  dualTorqueMode = false;
  pullPatternActive = false;
  pullPatternState = PullPatternState::Idle;
  touchTestActive = false;
  targetTorque1V = 0.0f;
  targetTorque2V = 0.0f;
  if (motorReady) {
    motor.disable();
  } else if (driverReady) {
    driver.disable();
  } else {
    digitalWrite(PIN_ENABLE, LOW);
  }
  if (motor2Ready) {
    motor2.disable();
  } else if (driver2Ready) {
    driver2.disable();
  } else {
    digitalWrite(PIN2_ENABLE, LOW);
  }
  Serial.println("Both motors stopped; drivers disabled.");
}

bool prepareMotor() {
  if (!driverReady || !sensorReady) {
    Serial.println("ERROR: Motor 1 sensor/driver is not ready. Check wiring and reset.");
    return false;
  }
  if (motorRunning) {
    return true;
  }

  motor.pole_pairs = activePolePairs;
  motor.voltage_sensor_align = SENSOR_ALIGNMENT_VOLTAGE_V;
  motor.velocity_limit = TUNE_MAX_SPEED_RAD_S;
  motor.P_angle.P = POSITION_GAIN;
  motor.torque_controller = TorqueControlType::voltage;
  // Re-enable must not leave a torque-mode motor in velocity control.
  // A 0.6 V torque command would otherwise become a 0.6 rad/s crawl.
  if (dualTorqueMode) {
    motor.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
    motor.controller = MotionControlType::torque;
  } else {
    motor.voltage_limit = phaseVoltageV;
    motor.controller = MotionControlType::velocity;
  }
  if (!motorInited) {
    motor.linkDriver(&driver);
    motor.linkSensor(&sensor);
    motor.useMonitoring(Serial);
    motor.init();
    if (motor.motor_status == FOCMotorStatus::motor_init_failed) {
      Serial.println("ERROR: motor initialization failed; driver disabled.");
      driver.disable();
      return false;
    }
    motorInited = true;
  }

  if (!motorReady) {
    // This aligns the rotor and can move it briefly. Keep the shaft clear.
    if (!motor.initFOC()) {
      Serial.println("ERROR: FOC/sensor alignment failed; driver disabled.");
      motor.disable();
      return false;
    }
    motorReady = true;
    zeroAngleRad = motor.shaftAngle();
    const char* direction = motor.sensor_direction == Direction::CW ? "CW" :
                            motor.sensor_direction == Direction::CCW ? "CCW" : "unknown";
    Serial.printf("FOC ready. pole pairs %d, sensor direction %s.\n", motor.pole_pairs, direction);
  } else {
    motor.enable();
  }

  motorRunning = true;
  return true;
}

bool prepareMotor2() {
  if (!driver2Ready || !sensor2Ready) {
    Serial.println("ERROR: Motor 2 sensor/driver is not ready.");
    return false;
  }
  if (motor2Running) return true;

  motor2.pole_pairs = activePolePairs;
  motor2.voltage_sensor_align = SENSOR_ALIGNMENT_VOLTAGE_V;
  motor2.velocity_limit = TUNE_MAX_SPEED_RAD_S;
  motor2.P_angle.P = POSITION_GAIN;
  motor2.torque_controller = TorqueControlType::voltage;
  if (dualTorqueMode) {
    motor2.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
    motor2.controller = MotionControlType::torque;
  } else {
    motor2.voltage_limit = MAX_PHASE_VOLTAGE_V;
    motor2.controller = MotionControlType::velocity;
  }

  if (!motor2Ready) {
    motor2.linkDriver(&driver2);
    motor2.linkSensor(&sensor2);

    motor2.init();
    if (motor2.motor_status == FOCMotorStatus::motor_init_failed) {
      Serial.println("ERROR: Motor 2 initialization failed; driver disabled.");
      driver2.disable();
      return false;
    }
    if (!motor2.initFOC()) {
      Serial.println("ERROR: Motor 2 FOC/sensor alignment failed; driver disabled.");
      motor2.disable();
      return false;
    }
    motor2Ready = true;
    Serial.println("Motor 2 FOC ready.");
  } else {
    motor2.enable();
  }

  motor2Running = true;
  return true;
}

bool startDualTorqueMode() {
  const bool motor1HardwareReady = driverReady && sensorReady;
  const bool motor2HardwareReady = driver2Ready && sensor2Ready;
  if (!motor1HardwareReady && !motor2HardwareReady) {
    Serial.printf("ERROR: no complete motor axis. M1 sensor=%s driver=%s; M2 sensor=%s driver=%s.\n",
                  sensorReady ? "ready" : "missing", driverReady ? "ready" : "failed",
                  sensor2Ready ? "ready" : "missing", driver2Ready ? "ready" : "failed");
    return false;
  }

  const bool motor1Started = motor1HardwareReady && prepareMotor();
  const bool motor2Started = motor2HardwareReady && prepareMotor2();
  if (!motor1Started && !motor2Started) {
    stopMotor();
    return false;
  }

  dualTorqueMode = true;
  pullPatternActive = false;
  pullPatternState = PullPatternState::Idle;
  mode = TestMode::Torque;
  targetTorque1V = motor1Started ? M1_PULL_SIGN * MIN_PULL_VOLTAGE_V : 0.0f;
  targetTorque2V = motor2Started ? M2_PULL_SIGN * MIN_PULL_VOLTAGE_V : 0.0f;
  if (motor1Started) {
    motor.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
    motor.controller = MotionControlType::torque;
    motor.torque_controller = TorqueControlType::voltage;
    motor.move(targetTorque1V);
  }
  if (motor2Started) {
    motor2.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
    motor2.controller = MotionControlType::torque;
    motor2.torque_controller = TorqueControlType::voltage;
    motor2.move(targetTorque2V);
  }
  Serial.printf("Torque mode: M1 %s at %.2f V, M2 %s at %.2f V.\n",
                motor1Started ? "pulling" : "unavailable", targetTorque1V,
                motor2Started ? "pulling" : "unavailable", targetTorque2V);
  return true;
}

bool setTorqueTarget(int axis, float requestedVoltage);

bool configureTorqueAxis(int axis) {
  if (axis == 1) {
    if (!prepareMotor()) return false;
    motor.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
    motor.controller = MotionControlType::torque;
    motor.torque_controller = TorqueControlType::voltage;
  } else if (axis == 2) {
    if (!prepareMotor2()) return false;
    motor2.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
    motor2.controller = MotionControlType::torque;
    motor2.torque_controller = TorqueControlType::voltage;
  } else {
    return false;
  }
  dualTorqueMode = true;
  mode = TestMode::Torque;
  return true;
}

bool setPullTension(int axis, float magnitude) {
  if ((axis != 1 && axis != 2) || !isfinite(magnitude) || magnitude < 0.0f || magnitude > TORQUE_TEST_VOLTAGE_LIMIT_V) {
    Serial.println("Invalid tension. Use ten1=0.60 or ten2=0.60, from 0 to 12 V.");
    return false;
  }
  // Start only the requested axis. `t` is what turns both motors on together.
  if (!configureTorqueAxis(axis)) return false;
  const float signedVoltage = (axis == 1 ? M1_PULL_SIGN : M2_PULL_SIGN) * magnitude;
  return setTorqueTarget(axis, signedVoltage);
}

bool setTorqueTarget(int axis, float requestedVoltage) {
  if (!dualTorqueMode) {
    Serial.println("Enter dual torque mode with t before setting a torque target.");
    return false;
  }
  const float voltage = constrain(requestedVoltage, -TORQUE_TEST_VOLTAGE_LIMIT_V,
                                   TORQUE_TEST_VOLTAGE_LIMIT_V);
  if (pullPatternActive) {
    pullPatternActive = false;
    pullPatternState = PullPatternState::Idle;
    Serial.println("Pull pattern cancelled; manual torque control active.");
  }
  if (touchTestActive) {
    touchTestActive = false;
    Serial.println("Touch test cancelled; manual torque control active.");
  }
  if (axis == 1) {
    if (!motorRunning && !prepareMotor()) return false;
    targetTorque1V = voltage;
    motor.move(targetTorque1V);
    Serial.printf("Motor 1 torque target: %.2f V\n", targetTorque1V);
  } else {
    if (!motor2Running && !prepareMotor2()) return false;
    targetTorque2V = voltage;
    motor2.move(targetTorque2V);
    Serial.printf("Motor 2 torque target: %.2f V\n", targetTorque2V);
  }
  return true;
}

void enterPullPatternState(PullPatternState nextState, uint32_t nowMs) {
  pullPatternState = nextState;
  pullPatternStateStartedMs = nowMs;
  switch (nextState) {
    case PullPatternState::Packing: Serial.println("Pattern: Packing"); break;
    case PullPatternState::Reaching: Serial.println("Pattern: Reaching"); break;
    case PullPatternState::Wrapping: Serial.println("Pattern: Wrapping"); break;
    case PullPatternState::Grasping: Serial.println("Pattern: Grasping"); break;
    default: break;
  }
}

void updatePullPattern(uint32_t nowMs);
void finishPullPattern(const char* reason);

void advancePullPattern() {
  if (!pullPatternActive) {
    Serial.println("No pull pattern is active. Click Pull pattern first.");
    return;
  }

  const uint32_t nowMs = millis();
  updatePullPattern(nowMs);
  switch (pullPatternState) {
    case PullPatternState::Packing:
      pullPatternPeak1V = fabsf(targetTorque1V);
      enterPullPatternState(PullPatternState::Reaching, nowMs);
      break;
    case PullPatternState::Reaching:
      pullPatternPeak2V = fabsf(targetTorque2V);
      enterPullPatternState(PullPatternState::Wrapping, nowMs);
      break;
    case PullPatternState::Wrapping:
      if (fabsf(targetTorque1V) > MIN_PULL_VOLTAGE_V + 0.02f) {
        Serial.println("Motor 1 is still ramping down. Wait for 0.6 V, then click Next phase.");
        break;
      }
      targetTorque1V = M1_PULL_SIGN * MIN_PULL_VOLTAGE_V;
      enterPullPatternState(PullPatternState::Grasping, nowMs);
      break;
    case PullPatternState::Grasping:
      finishPullPattern("manually completed");
      break;
    default:
      Serial.println("No pull pattern is active. Click Pull pattern first.");
      break;
  }
}

void finishPullPattern(const char* reason) {
  Serial.printf("Pull pattern stopped: %s\n", reason);
  pullPatternActive = false;
  pullPatternState = PullPatternState::Idle;
  stopMotor();
}

bool startPullPattern() {
  if (!driverReady || !sensorReady || !driver2Ready || !sensor2Ready) {
    Serial.printf("Pattern needs both axes. M1 sensor=%s driver=%s; M2 sensor=%s driver=%s.\n",
                  sensorReady ? "ready" : "missing", driverReady ? "ready" : "failed",
                  sensor2Ready ? "ready" : "missing", driver2Ready ? "ready" : "failed");
    return false;
  }
  if (!startDualTorqueMode() || !motorRunning || !motor2Running) return false;

  pullPatternPeak1V = MIN_PULL_VOLTAGE_V;
  pullPatternPeak2V = MIN_PULL_VOLTAGE_V;
  targetTorque1V = M1_PULL_SIGN * MIN_PULL_VOLTAGE_V;
  targetTorque2V = M2_PULL_SIGN * MIN_PULL_VOLTAGE_V;
  pullPatternActive = true;
  enterPullPatternState(PullPatternState::Packing, millis());
  return true;
}

bool startTouchTest(int axis) {
  if (axis != 1 && axis != 2) return false;
  if (!startDualTorqueMode()) return false;
  if ((axis == 1 && !motorRunning) || (axis == 2 && !motor2Running)) {
    Serial.printf("ERROR: touch test needs motor %d running.\n", axis);
    return false;
  }
  pullPatternActive = false;
  pullPatternState = PullPatternState::Idle;
  touchRampAxis = axis;
  touchRampVolts = MIN_PULL_VOLTAGE_V;
  touchSeenMotion = false;
  touchStallSinceMs = 0;
  touchLastMs = millis();
  touchTestActive = true;
  const int holdAxis = axis == 1 ? 2 : 1;
  Serial.printf("Touch test: ramping motor %d from 0.60 V, motor %d held at 0.60 V.\n", axis, holdAxis);
  return true;
}

void updateTouchTest(uint32_t nowMs) {
  if (!touchTestActive) return;
  const float elapsedS = (nowMs - touchLastMs) / 1000.0f;
  touchLastMs = nowMs;
  if (elapsedS > 0.0f && elapsedS < 0.5f) {
    touchRampVolts = min(TORQUE_TEST_VOLTAGE_LIMIT_V, touchRampVolts + TOUCH_RAMP_V_S * elapsedS);
  }
  const float signedRamp = (touchRampAxis == 1 ? M1_PULL_SIGN : M2_PULL_SIGN) * touchRampVolts;
  const float signedHold = (touchRampAxis == 1 ? M2_PULL_SIGN : M1_PULL_SIGN) * MIN_PULL_VOLTAGE_V;
  if (touchRampAxis == 1) {
    targetTorque1V = signedRamp;
    if (motor2Running) targetTorque2V = signedHold;
  } else {
    targetTorque2V = signedRamp;
    if (motorRunning) targetTorque1V = signedHold;
  }

  const float speed = fabsf(touchRampAxis == 1 ? motor.shaft_velocity : motor2.shaft_velocity);
  if (speed >= TOUCH_MOVE_RAD_S) touchSeenMotion = true;
  const bool stalled = touchSeenMotion &&
                       touchRampVolts >= MIN_PULL_VOLTAGE_V + TOUCH_MIN_RISE_V &&
                       speed <= TOUCH_STALL_RAD_S;
  if (stalled) {
    if (touchStallSinceMs == 0) touchStallSinceMs = nowMs;
    else if (nowMs - touchStallSinceMs >= TOUCH_STALL_MS) {
      touchTestActive = false;
      Serial.printf("HIT motor %d at %.2f V, speed %.2f rad/s. Ramp held.\n",
                    touchRampAxis, touchRampVolts, speed);
    }
  } else {
    touchStallSinceMs = 0;
  }
  if (touchTestActive && touchRampVolts >= TORQUE_TEST_VOLTAGE_LIMIT_V - 0.01f) {
    touchTestActive = false;
    Serial.printf("NO HIT motor %d. Reached %.2f V, speed %.2f rad/s.\n",
                  touchRampAxis, touchRampVolts, speed);
  }
}

void updatePullPattern(uint32_t nowMs) {
  if (!pullPatternActive) return;
  const uint32_t stateElapsedMs = nowMs - pullPatternStateStartedMs;
  const float stateElapsedS = stateElapsedMs / 1000.0f;

  switch (pullPatternState) {
    case PullPatternState::Packing: {
      const float magnitude = MIN_PULL_VOLTAGE_V + TORQUE_RAMP_RATE_V_S * stateElapsedS;
      targetTorque1V = M1_PULL_SIGN * min(magnitude, TORQUE_TEST_VOLTAGE_LIMIT_V);
      targetTorque2V = M2_PULL_SIGN * MIN_PULL_VOLTAGE_V;
      break;
    }
    case PullPatternState::Reaching: {
      const float magnitude = MIN_PULL_VOLTAGE_V + TORQUE_RAMP_RATE_V_S * stateElapsedS;
      targetTorque1V = M1_PULL_SIGN * pullPatternPeak1V;
      targetTorque2V = M2_PULL_SIGN * min(magnitude, TORQUE_TEST_VOLTAGE_LIMIT_V);
      break;
    }
    case PullPatternState::Wrapping: {
      const float magnitude = max(MIN_PULL_VOLTAGE_V,
                                  pullPatternPeak1V - TORQUE_RAMP_RATE_V_S * stateElapsedS);
      targetTorque1V = M1_PULL_SIGN * magnitude;
      targetTorque2V = M2_PULL_SIGN * pullPatternPeak2V;
      break;
    }
    case PullPatternState::Grasping: {
      const float magnitude = pullPatternPeak2V + TORQUE_RAMP_RATE_V_S * stateElapsedS;
      targetTorque1V = M1_PULL_SIGN * MIN_PULL_VOLTAGE_V;
      targetTorque2V = M2_PULL_SIGN * min(magnitude, TORQUE_TEST_VOLTAGE_LIMIT_V);
      break;
    }
    default:
      break;
  }
}

void stopMotor2Only() {
  targetTorque2V = 0.0f;
  motor2Running = false;
  if (motor2Ready) motor2.disable();
  else if (driver2Ready) driver2.disable();
}

void stopMotor1Only() {
  targetTorque1V = 0.0f;
  motorRunning = false;
  if (motorReady) motor.disable();
  else if (driverReady) driver.disable();
}

void selectMode(TestMode nextMode) {
  pullPatternActive = false;
  pullPatternState = PullPatternState::Idle;
  if (dualTorqueMode) {
    stopMotor2Only();
    dualTorqueMode = false;
  }
  if (!prepareMotor()) return;
  motor.loopFOC();
  const float angle = motor.shaftAngle();
  mode = nextMode;
  motor.PID_velocity.reset();
  motor.P_angle.reset();
  if (mode == TestMode::Speed) {
    motor.voltage_limit = phaseVoltageV;
    motor.controller = MotionControlType::velocity;
    targetVelocityRadS = commandedSpeedRadS;
    Serial.printf("Speed mode: %.1f rad/s, phase cap %.1f V, pole pairs %d.\n",
                  targetVelocityRadS, phaseVoltageV, activePolePairs);
  } else {
    motor.voltage_limit = phaseVoltageV;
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
  const char* controllerName = motor.controller == MotionControlType::velocity ? "velocity" :
                               motor.controller == MotionControlType::torque ? "torque" : "angle";
  Serial.printf("Controller=%s, enabled=%d, applied target=%.3f\n",
                controllerName,
                motor.enabled, motor.target);
}

void processSerialLine(const char* line) {
  if (strcmp(line, "M1X") == 0) {
    pullPatternActive = false;
    pullPatternState = PullPatternState::Idle;
    stopMotor1Only();
    Serial.println("Motor 1 stopped.");
    return;
  }
  if (strcmp(line, "M2X") == 0) {
    pullPatternActive = false;
    pullPatternState = PullPatternState::Idle;
    stopMotor2Only();
    Serial.println("Motor 2 stopped.");
    return;
  }

  if (strncmp(line, "ten1=", 5) == 0 || strncmp(line, "ten2=", 5) == 0) {
    char* end = nullptr;
    const float magnitude = strtof(line + 5, &end);
    if (end == line + 5 || *end != '\0') {
      Serial.println("Invalid tension. Use ten1=0.60 or ten2=0.60, from 0 to 12 V.");
      return;
    }
    setPullTension(line[3] - '0', magnitude);
    return;
  }
  if (strcmp(line, "touch1") == 0 || strcmp(line, "touch2") == 0) {
    startTouchTest(line[5] - '0');
    return;
  }

  int axis = 0;
  const char* valueText = nullptr;
  if (strncmp(line, "M1=", 3) == 0) {
    axis = 1;
    valueText = line + 3;
  } else if (strncmp(line, "M2=", 3) == 0) {
    axis = 2;
    valueText = line + 3;
  }
  if (axis != 0) {
    char* end = nullptr;
    const float value = strtof(valueText, &end);
    if (end == valueText || *end != '\0' || !isfinite(value)) {
      Serial.println("Invalid torque value. Use M1=-2.0 or M2=2.0; limits are +/-12 V.");
      return;
    }
    if (!configureTorqueAxis(axis)) return;
    setTorqueTarget(axis, value);
    return;
  }

  if (strncmp(line, "pp=", 3) == 0) {
    char* end = nullptr;
    const long value = strtol(line + 3, &end, 10);
    if (end == line + 3 || *end != '\0' || value < TUNE_MIN_POLE_PAIRS || value > TUNE_MAX_POLE_PAIRS) {
      Serial.printf("Invalid pole pairs. Use pp=%d to pp=%d.\n", TUNE_MIN_POLE_PAIRS, TUNE_MAX_POLE_PAIRS);
      return;
    }
    stopMotor();
    activePolePairs = static_cast<int>(value);
    motor.pole_pairs = activePolePairs;
    motorReady = false;
    Serial.printf("Pole pairs set to %d. Motor stopped. Send s to align again.\n", activePolePairs);
    return;
  }
  if (strncmp(line, "spd=", 4) == 0) {
    char* end = nullptr;
    const float value = strtof(line + 4, &end);
    if (end == line + 4 || *end != '\0' || !isfinite(value) || value < 0.0f || value > TUNE_MAX_SPEED_RAD_S) {
      Serial.printf("Invalid speed. Use spd=0 to spd=%.0f.\n", TUNE_MAX_SPEED_RAD_S);
      return;
    }
    commandedSpeedRadS = value;
    if (motorRunning && mode == TestMode::Speed && !dualTorqueMode) targetVelocityRadS = commandedSpeedRadS;
    Serial.printf("Speed target %.1f rad/s.\n", commandedSpeedRadS);
    return;
  }
  if (strncmp(line, "vq=", 3) == 0) {
    char* end = nullptr;
    const float value = strtof(line + 3, &end);
    if (end == line + 3 || *end != '\0' || !isfinite(value) ||
        value < TUNE_MIN_PHASE_VOLTAGE_V || value > MAX_PHASE_VOLTAGE_V) {
      Serial.printf("Invalid phase voltage. Use vq=%.1f to vq=%.1f.\n",
                    TUNE_MIN_PHASE_VOLTAGE_V, MAX_PHASE_VOLTAGE_V);
      return;
    }
    phaseVoltageV = value;
    if (motorRunning && !dualTorqueMode) motor.voltage_limit = phaseVoltageV;
    Serial.printf("Phase voltage cap %.1f V.\n", phaseVoltageV);
    return;
  }

  if (strlen(line) != 1) {
    Serial.println("Unknown command. Send ? for help.");
    return;
  }
  const char command = line[0];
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
    case 't':
    case 'T':
      startDualTorqueMode();
      break;
    case 'a':
    case 'A':
      startPullPattern();
      break;
    case 'n':
    case 'N':
      advancePullPattern();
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
      if (mode == TestMode::Speed) {
        commandedSpeedRadS = min(commandedSpeedRadS + 0.5f, TUNE_MAX_SPEED_RAD_S);
        targetVelocityRadS = commandedSpeedRadS;
        Serial.printf("Target: %.1f rad/s\n", targetVelocityRadS);
      }
      break;
    case '-':
      if (mode == TestMode::Speed) {
        commandedSpeedRadS = max(commandedSpeedRadS - 0.5f, 0.0f);
        targetVelocityRadS = commandedSpeedRadS;
        Serial.printf("Target: %.1f rad/s\n", targetVelocityRadS);
      }
      break;
    case '?':
    case 'h':
    case 'H':
      printHelp();
      break;
    default:
      Serial.println("Unknown command. Send ? for help.");
      break;
  }
}

void handleSerial() {
  while (Serial.available() > 0) {
    const char ch = static_cast<char>(Serial.read());
    if (ch == '\r') continue;
    if (ch == '\n') {
      serialLine[serialLineLength] = '\0';
      if (serialLineLength > 0) processSerialLine(serialLine);
      serialLineLength = 0;
    } else if (serialLineLength == 0 && Serial.available() == 0 && strchr("aspktzxhH?+-ASPKTZX", ch) != nullptr) {
      // Preserve the original one-key serial workflow even when the terminal sends no newline.
      char oneCharCommand[2] = {ch, '\0'};
      processSerialLine(oneCharCommand);
    } else if (serialLineLength < sizeof(serialLine) - 1) {
      serialLine[serialLineLength++] = ch;
    } else {
      serialLineLength = 0;
      Serial.println("Command too long; discarded.");
    }
  }
}

bool beginSensor(TwoWire& bus, int sda, int scl, MagneticSensorI2C& sensor, const char* name) {
  bus.begin(sda, scl);
  bus.setClock(400000);
  bus.setTimeOut(50);
  bus.beginTransmission(AS5600_ADDRESS);
  const uint8_t error = bus.endTransmission();
  if (error != 0) {
    Serial.printf("ERROR: %s AS5600 not found on GPIO %d/%d (I2C error %u).\n", name, sda, scl, error);
    return false;
  }
  sensor.init(&bus);
  // SimpleFOC calls begin() with the default pins and drops this GPIO pair.
  bus.begin(sda, scl);
  bus.setClock(400000);
  bus.setTimeOut(50);
  Serial.printf("%s AS5600 ready on GPIO %d/%d.\n", name, sda, scl);
  return true;
}

void setup() {
  // Keep both drivers disabled while the MCU and sensors start up.
  pinMode(PIN_ENABLE, OUTPUT);
  digitalWrite(PIN_ENABLE, LOW);
  pinMode(PIN2_ENABLE, OUTPUT);
  digitalWrite(PIN2_ENABLE, LOW);

  Serial.begin(115200);
  delay(300);
  Serial.println("Dual SimpleFOC Mini + dual AS5600 motor test");
  Serial.println("Disconnect the camera module before motor testing: it shares GPIO 4-18.");

  sensorReady = beginSensor(Wire, PIN_I2C_SDA, PIN_I2C_SCL, sensor, "Motor 1");

  driver.voltage_power_supply = SUPPLY_VOLTAGE_V;
  driver.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
  if (!driver.init()) {
    Serial.println("ERROR: Motor 1 PWM driver initialization failed.");
  } else {
    driverReady = true;
    driver.disable();
  }

  sensor2Ready = beginSensor(Wire2, PIN2_I2C_SDA, PIN2_I2C_SCL, sensor2, "Motor 2");

  driver2.voltage_power_supply = SUPPLY_VOLTAGE_V;
  driver2.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
  if (!driver2.init()) {
    Serial.println("ERROR: Motor 2 PWM driver initialization failed.");
  } else {
    driver2Ready = true;
    driver2.disable();
  }

  Serial.printf("Motor 1: sensor %s, driver %s. Motor 2: sensor %s, driver %s.\n",
                sensorReady ? "ready" : "missing", driverReady ? "ready" : "failed",
                sensor2Ready ? "ready" : "missing", driver2Ready ? "ready" : "failed");
  Serial.printf("Supply %.1f V; normal-mode cap %.1f V; torque-mode cap %.1f V; pole pairs %d.\n",
                SUPPLY_VOLTAGE_V, MAX_PHASE_VOLTAGE_V,
                TORQUE_TEST_VOLTAGE_LIMIT_V, MOTOR_POLE_PAIRS);
  Serial.println("Drivers are off. Send t to hold the strings, or x to keep both drivers off.");
  printHelp();
}

void loop() {
  handleSerial();

  if (dualTorqueMode) {
    const uint32_t now = millis();
    if (motorRunning) {
      motor.controller = MotionControlType::torque;
      motor.torque_controller = TorqueControlType::voltage;
      motor.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
      motor.loopFOC();
    }
    if (motor2Running) {
      motor2.controller = MotionControlType::torque;
      motor2.torque_controller = TorqueControlType::voltage;
      motor2.voltage_limit = TORQUE_TEST_VOLTAGE_LIMIT_V;
      motor2.loopFOC();
    }
    updatePullPattern(now);
    updateTouchTest(now);
    if (motorRunning) motor.move(targetTorque1V);
    if (motor2Running) motor2.move(targetTorque2V);
    if (now - lastReportMs >= 250) {
      lastReportMs = now;
      const float angle1Deg = sensorReady ? sensor.getAngle() * 180.0f / PI : 0.0f;
      const float angle2Deg = sensor2Ready ? sensor2.getAngle() * 180.0f / PI : 0.0f;
      Serial.printf(
          "M1 on=%d torque=%.2f V speed=%.2f rad/s Uq=%.2f angle=%.1f; "
          "M2 on=%d torque=%.2f V speed=%.2f rad/s Uq=%.2f angle=%.1f\n",
          motorRunning ? 1 : 0, targetTorque1V, motorRunning ? motor.shaft_velocity : 0.0f,
          motorRunning ? motor.voltage.q : 0.0f, angle1Deg,
          motor2Running ? 1 : 0, targetTorque2V, motor2Running ? motor2.shaft_velocity : 0.0f,
          motor2Running ? motor2.voltage.q : 0.0f, angle2Deg);
    }
  } else if (motorRunning) {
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
  }
  if (!motorRunning && sensorReady) sensor.update();
  if (!motor2Running && sensor2Ready) sensor2.update();

  const uint32_t now = millis();
  if (now - lastPlotMs >= 20) {
    lastPlotMs = now;
    if (sensorReady) {
      Serial.printf(">encoder1_deg:%.2f\n", sensor.getMechanicalAngle() * 180.0f / PI);
      Serial.printf(">encoder1_velocity_rad_s:%.3f\n", sensor.getVelocity());
    }
    if (sensor2Ready) {
      Serial.printf(">encoder2_deg:%.2f\n", sensor2.getMechanicalAngle() * 180.0f / PI);
      Serial.printf(">encoder2_velocity_rad_s:%.3f\n", sensor2.getVelocity());
    }
  }
}
