#include "modes/ConstantForceMode.h"

#include <Arduino.h>

#include "CurrentSensor.h"
#include "CurrentTelemetry.h"
#include "ForceControlConfig.h"
#include "MotorDriver.h"
#include "SpiRobsConfig.h"

namespace spirobs::constant_force_mode {
namespace {

MotorDriver motor;
CurrentSensor current;

using namespace force_control_config;

float targetCurrentA = kDefaultTargetCurrentA;
float forceLimitA = kDefaultForceLimitA;
float integralPwm = kZeroCurrentA;
int commandPwm = kStoppedPwm;
bool controlEnabled = false;
uint32_t lastHeartbeatMs = 0;
uint32_t lastControlMs = 0;
uint32_t lastTelemetryMs = 0;
char commandBuffer[kCommandBufferSize] = {};
uint8_t commandLength = 0;

void printHardwareSummary() {
  Serial.println(F("SpiRobs constant-force mode v1"));
  Serial.println(F("This mode does not run the old forward/reverse phase test."));

  Serial.print(F("PWM pin: "));
  Serial.print(kLeftPwmPin);
  Serial.print(F(" DIR pin: "));
  Serial.println(kLeftDirPin);

  Serial.print(F("Current sense pin: GPIO"));
  Serial.println(kCurrentSensePin);
}

void printHelp() {
  Serial.println(F("Commands:"));
  Serial.println(F("  hb       heartbeat from UI; required while running"));
  Serial.println(F("  start    enable constant-force control"));
  Serial.println(F("  stop     disable motor output"));
  Serial.print(F("  t "));
  Serial.print(kTargetStepA, 3);
  Serial.println(F("   set signed target current in amps"));
  Serial.print(F("  limit "));
  Serial.print(kDefaultForceLimitA, 3);
  Serial.print(F(" set max absolute target current in amps, max "));
  Serial.print(kMaxAllowedTargetCurrentA, 3);
  Serial.println(F(" A"));
  Serial.print(F("  +        increase target by "));
  Serial.print(kTargetStepA, 3);
  Serial.println(F(" A"));
  Serial.print(F("  -        decrease target by "));
  Serial.print(kTargetStepA, 3);
  Serial.println(F(" A"));
  Serial.println(F("  0        set target to 0 A"));
  Serial.println(F("  p        set small positive pull"));
  Serial.println(F("  n        set small negative give"));
  Serial.println(F("  ?        print this help"));
}

void printConfig() {
  Serial.print(F("config:max_A:"));
  Serial.print(kMaxAllowedTargetCurrentA, kConfigPrecision);

  Serial.print(F("\tdefault_limit_A:"));
  Serial.print(kDefaultForceLimitA, kConfigPrecision);

  Serial.print(F("\tdefault_target_A:"));
  Serial.print(kDefaultTargetCurrentA, kConfigPrecision);

  Serial.print(F("\tstep_A:"));
  Serial.print(kTargetStepA, kConfigPrecision);

  Serial.print(F("\tmin_active_A:"));
  Serial.println(kMinimumActiveTargetA, kConfigPrecision);
}

void calibrateCurrentZero() {
  Serial.println(F("Calibrating current sensor zero. Motor must be stopped."));

  motor.stop();
  delay(kPreCalibrationDelayMs);

  float zeroVoltage = current.calibrateZero();

  Serial.print(F("Current zero voltage = "));
  Serial.print(zeroVoltage, 4);
  Serial.println(F(" V"));
}

void disableControl(const __FlashStringHelper* reason) {
  controlEnabled = false;
  integralPwm = kZeroCurrentA;
  commandPwm = kStoppedPwm;
  motor.stop();

  Serial.print(F("Control stopped: "));
  Serial.println(reason);
}

void enableControl() {
  controlEnabled = true;
  integralPwm = kZeroCurrentA;
  commandPwm = kStoppedPwm;
  lastHeartbeatMs = millis();
  motor.stop();

  Serial.println(F("Control started"));
}

float clampForceLimit(float limitA) {
  return constrain(abs(limitA), kZeroCurrentA, kMaxAllowedTargetCurrentA);
}

float clampTarget(float targetA) {
  return constrain(targetA, -forceLimitA, forceLimitA);
}

void setTargetCurrent(float targetA) {
  targetCurrentA = clampTarget(targetA);
  integralPwm = kZeroCurrentA;
  commandPwm = kStoppedPwm;
  motor.stop();

  Serial.print(F("Target current = "));
  Serial.print(targetCurrentA, 3);
  Serial.println(F(" A"));

  if (abs(targetCurrentA) < kMinimumActiveTargetA && controlEnabled) {
    disableControl(F("zero target"));
  }
}

void setForceLimit(float limitA) {
  forceLimitA = clampForceLimit(limitA);
  targetCurrentA = clampTarget(targetCurrentA);
  integralPwm = kZeroCurrentA;
  commandPwm = kStoppedPwm;

  Serial.print(F("Force limit = "));
  Serial.print(forceLimitA, 3);
  Serial.println(F(" A"));

  Serial.print(F("Target current = "));
  Serial.print(targetCurrentA, 3);
  Serial.println(F(" A"));
}

void handleCommandLine(char* command) {
  while (*command == ' ' || *command == '\t') {
    command++;
  }

  if (command[0] == '\0') {
    return;
  }

  if (strcmp(command, "hb") == 0) {
    lastHeartbeatMs = millis();
    return;
  }

  if (strcmp(command, "start") == 0) {
    enableControl();
    return;
  }

  if (strcmp(command, "stop") == 0) {
    disableControl(F("command"));
    return;
  }

  if (command[0] == '?') {
    printConfig();
    printHelp();
    return;
  }

  if (command[0] == '0') {
    setTargetCurrent(kZeroCurrentA);
    return;
  }

  if (command[0] == '+') {
    setTargetCurrent(targetCurrentA + kTargetStepA);
    return;
  }

  if (command[0] == '-') {
    setTargetCurrent(targetCurrentA - kTargetStepA);
    return;
  }

  if (command[0] == 'p') {
    setTargetCurrent(kDefaultTargetCurrentA);
    return;
  }

  if (command[0] == 'n') {
    setTargetCurrent(-kDefaultTargetCurrentA);
    return;
  }

  if (command[0] == 't') {
    setTargetCurrent(atof(command + 1));
    return;
  }

  if (strncmp(command, "limit", kLimitCommandPrefixLength) == 0) {
    setForceLimit(atof(command + kLimitCommandPrefixLength));
    return;
  }

  Serial.println(F("Unknown command. Send ? for help."));
}

void pollSerialCommands() {
  while (Serial.available() > 0) {
    char ch = static_cast<char>(Serial.read());

    if (ch == '\r') {
      continue;
    }

    if (ch == '\n') {
      commandBuffer[commandLength] = '\0';
      handleCommandLine(commandBuffer);
      commandLength = 0;
      return;
    }

    if (commandLength < sizeof(commandBuffer) - 1) {
      commandBuffer[commandLength++] = ch;
    }
  }
}

int updateForceController(const CurrentSample& sample, float dtS) {
  if (!controlEnabled) {
    motor.stop();
    commandPwm = kStoppedPwm;
    integralPwm = kZeroCurrentA;
    return commandPwm;
  }

  if (abs(targetCurrentA) < kMinimumActiveTargetA) {
    disableControl(F("zero target"));
    return commandPwm;
  }

  if (millis() - lastHeartbeatMs > kHeartbeatTimeoutMs) {
    disableControl(F("heartbeat timeout"));
    return commandPwm;
  }

  float errorA = targetCurrentA - sample.filteredA;
  float candidateIntegralPwm = integralPwm + errorA * kKiPwmPerAS * dtS;
  float unclampedPwm = errorA * kKpPwmPerA + candidateIntegralPwm;
  int targetPwm = constrain(static_cast<int>(roundf(unclampedPwm)), -kMaxControlPwm, kMaxControlPwm);

  bool saturatedHigh = targetPwm >= kMaxControlPwm && errorA > kPositiveErrorA;
  bool saturatedLow = targetPwm <= -kMaxControlPwm && errorA < kNegativeErrorA;
  if (!saturatedHigh && !saturatedLow) {
    integralPwm = candidateIntegralPwm;
  }

  int deltaPwm = constrain(targetPwm - commandPwm, -kMaxPwmStepPerControl, kMaxPwmStepPerControl);
  commandPwm += deltaPwm;
  motor.setSpeed(kMotorOutputSign * commandPwm);
  return commandPwm;
}

void printControlTelemetry(const CurrentSample& sample, int commandPwm) {
  Serial.print(F("mode_id:1\t"));

  Serial.print(F("enabled:"));
  Serial.print(controlEnabled ? 1 : 0);

  Serial.print(F("\tlimit_A:"));
  Serial.print(forceLimitA, 3);

  Serial.print(F("\t"));
  Serial.print(F("target_A:"));
  Serial.print(targetCurrentA, 3);

  Serial.print(F("\traw_A:"));
  Serial.print(sample.rawA, 3);

  Serial.print(F("\tfiltered_A:"));
  Serial.print(sample.filteredA, 3);

  Serial.print(F("\tabs_A:"));
  Serial.print(sample.absA, 3);

  Serial.print(F("\tpwm:"));
  Serial.println(commandPwm);
}

}  // namespace

void setup() {
  Serial.begin(kSerialBaud);
  delay(kStartupDelayMs);

  printHardwareSummary();

  motor.begin();
  current.begin();

  delay(kPreCalibrationDelayMs);
  calibrateCurrentZero();

  disableControl(F("boot"));
  setForceLimit(kDefaultForceLimitA);
  setTargetCurrent(kDefaultTargetCurrentA);
  printConfig();
  printHelp();

  lastControlMs = millis();
  lastTelemetryMs = millis();
}

void loop() {
  pollSerialCommands();

  uint32_t now = millis();
  if (now - lastControlMs < kControlPeriodMs) {
    return;
  }

  float dtS = (now - lastControlMs) / kMillisPerSecond;
  lastControlMs = now;

  CurrentSample sample = current.readSample();
  int commandPwm = updateForceController(sample, dtS);

  if (now - lastTelemetryMs >= kTelemetryPeriodMs) {
    lastTelemetryMs = now;
    printControlTelemetry(sample, commandPwm);
  }
}

}  // namespace spirobs::constant_force_mode
