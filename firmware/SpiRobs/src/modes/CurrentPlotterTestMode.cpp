#include "modes/CurrentPlotterTestMode.h"

#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "LoadCellCalibration.h"
#include "LoadCellSensor.h"
#include "MotorDriver.h"
#include "NetworkConsole.h"
#include "SpiRobsConfig.h"

#define Serial spirobs::networkConsole()

namespace spirobs::current_plotter_test_mode {
namespace {

constexpr uint32_t kSerialBaud = 115200;
constexpr uint32_t kStartupDelayMs = 1000;
constexpr uint32_t kPreCalibrationDelayMs = 500;
constexpr uint32_t kControlPeriodMs = 5;
constexpr uint32_t kTelemetryPeriodMs = 20;
constexpr uint32_t kLoadCellReconnectIntervalMs = 1000;
constexpr uint32_t kHeartbeatTimeoutMs = 700;
constexpr float kMillisPerSecond = 1000.0f;

constexpr int kDefaultTestPwm = 25;
constexpr int kMaxTestPwm = 80;
constexpr int kMaxControlPwm = 127;
constexpr int kStoppedPwm = 0;
constexpr int kMaxPwmStepPerControl = 4;

constexpr int kMotorAPullOutputSign = -1;
constexpr int kMotorBPullOutputSign = 1;
constexpr float kLoadCellAPullSenseSign = 1.0f;
constexpr float kLoadCellBPullSenseSign = 1.0f;

constexpr float kZeroForceA = 0.0f;
constexpr float kDefaultForceTargetA = kZeroForceA;
constexpr float kDefaultForceLimitA = 250.0f;
constexpr float kMaxAllowedForceA = 1000.0f;
constexpr float kMinimumActiveForceA = 0.0f;
constexpr float kZeroForceReleaseDeadbandA = 0.03f;
constexpr float kKpPwmPerA = 24.0f;
constexpr float kKiPwmPerAS = 60.0f;
constexpr float kPositiveErrorA = 0.0f;
constexpr float kNegativeErrorA = 0.0f;

constexpr uint8_t kCommandBufferSize = 64;
constexpr uint8_t kConfigPrecision = 3;

enum class MotorSelection {
  kNone,
  kMotorA,
  kMotorB,
  kBoth,
};

enum class RunMode {
  kManualPwm,
  kForceControl,
};

struct ForceController {
  float targetPullA = kDefaultForceTargetA;
  float limitA = kDefaultForceLimitA;
  float integralPwm = 0.0f;
  int commandPullPwm = kStoppedPwm;
};

MotorDriver motorA(kMotorAPwmPin, kMotorADirPin, kMotorAPwmChannel);
MotorDriver motorB(kMotorBPwmPin, kMotorBDirPin, kMotorBPwmChannel);
TwoWire loadCellWireB(1);
LoadCellSensor loadCellA(Wire, kLoadCellASdaPin, kLoadCellASclPin);
LoadCellSensor loadCellB(loadCellWireB, kLoadCellBSdaPin, kLoadCellBSclPin);

MotorSelection selection = MotorSelection::kMotorA;
RunMode runMode = RunMode::kManualPwm;
ForceController forceA;
ForceController forceB;
LoadCellSample latestSampleA;
LoadCellSample latestSampleB;

int commandPwm = kDefaultTestPwm;
int outputPwmA = kStoppedPwm;
int outputPwmB = kStoppedPwm;
bool outputEnabled = false;
uint32_t lastHeartbeatMs = 0;
uint32_t lastControlMs = 0;
uint32_t lastTelemetryMs = 0;
uint32_t lastLoadCellReconnectMs = 0;
char commandBuffer[kCommandBufferSize] = {};
uint8_t commandLength = 0;

const char* selectionName() {
  switch (selection) {
    case MotorSelection::kMotorA:
      return "A";
    case MotorSelection::kMotorB:
      return "B";
    case MotorSelection::kBoth:
      return "both";
    case MotorSelection::kNone:
    default:
      return "none";
  }
}

const char* runModeName() {
  switch (runMode) {
    case RunMode::kForceControl:
      return "force";
    case RunMode::kManualPwm:
    default:
      return "pwm";
  }
}

bool selectionIncludesA() {
  return selection == MotorSelection::kMotorA || selection == MotorSelection::kBoth;
}

bool selectionIncludesB() {
  return selection == MotorSelection::kMotorB || selection == MotorSelection::kBoth;
}

float absFloat(float value) {
  return value < 0.0f ? -value : value;
}

float loadCellCountsToForceUnits(float counts, float countsPerForceUnit) {
  return counts / countsPerForceUnit;
}

float pullForceA(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellAPullSenseSign * loadCellCountsToForceUnits(sample.filteredCounts, loadCellScaleA())
             : 0.0f;
}

float pullForceB(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellBPullSenseSign * loadCellCountsToForceUnits(sample.filteredCounts, loadCellScaleB())
             : 0.0f;
}

float rawForceA(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellAPullSenseSign * loadCellCountsToForceUnits(sample.deltaCounts, loadCellScaleA())
             : 0.0f;
}

float rawForceB(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellBPullSenseSign * loadCellCountsToForceUnits(sample.deltaCounts, loadCellScaleB())
             : 0.0f;
}

void resetForceController(ForceController& controller) {
  controller.integralPwm = 0.0f;
  controller.commandPullPwm = kStoppedPwm;
}

void resetForceControllers() {
  resetForceController(forceA);
  resetForceController(forceB);
}

void applyMotorOutputs(int pwmA, int pwmB) {
  outputPwmA = constrain(pwmA, -static_cast<int>(kMaxControlPwm), static_cast<int>(kMaxControlPwm));
  outputPwmB = constrain(pwmB, -static_cast<int>(kMaxControlPwm), static_cast<int>(kMaxControlPwm));
  motorA.setSpeed(outputPwmA);
  motorB.setSpeed(outputPwmB);
}

void stopMotorDrivers() {
  outputPwmA = kStoppedPwm;
  outputPwmB = kStoppedPwm;
  motorA.stop();
  motorB.stop();
}

void printHardwareSummary() {
  Serial.println(F("ESP32 Pololu G2 two-motor dashboard + dual force control"));

  Serial.print(F("Motor A PWM pin: "));
  Serial.print(kMotorAPwmPin);
  Serial.print(F(" DIR pin: "));
  Serial.println(kMotorADirPin);

  Serial.print(F("Motor B PWM pin: "));
  Serial.print(kMotorBPwmPin);
  Serial.print(F(" DIR pin: "));
  Serial.println(kMotorBDirPin);

  Serial.print(F("Load cell A SDA GPIO"));
  Serial.print(kLoadCellASdaPin);
  Serial.print(F(" SCL GPIO"));
  Serial.println(kLoadCellASclPin);

  Serial.print(F("Load cell B SDA GPIO"));
  Serial.print(kLoadCellBSdaPin);
  Serial.print(F(" SCL GPIO"));
  Serial.println(kLoadCellBSclPin);
}

void printConfig() {
  Serial.print(F("config:mode_id:3"));
  Serial.print(F("\tmax_pwm:"));
  Serial.print(kMaxTestPwm);
  Serial.print(F("\tdefault_pwm:"));
  Serial.print(kDefaultTestPwm);
  Serial.print(F("\tmax_force_A:"));
  Serial.print(kMaxAllowedForceA, kConfigPrecision);
  Serial.print(F("\tforce_limits_enabled:0"));
  Serial.print(F("\tdefault_limit_A:"));
  Serial.print(kDefaultForceLimitA, kConfigPrecision);
  Serial.print(F("\tdefault_target_A:"));
  Serial.print(kDefaultForceTargetA, kConfigPrecision);
  Serial.print(F("\tstep_A:"));
  Serial.print(0.01f, kConfigPrecision);
  Serial.print(F("\tmotor_A_pull_sign:"));
  Serial.print(kMotorAPullOutputSign);
  Serial.print(F("\tmotor_B_pull_sign:"));
  Serial.print(kMotorBPullOutputSign);
  Serial.print(F("\tmotor_A_pwm_pin:"));
  Serial.print(kMotorAPwmPin);
  Serial.print(F("\tmotor_A_dir_pin:"));
  Serial.print(kMotorADirPin);
  Serial.print(F("\tmotor_B_pwm_pin:"));
  Serial.print(kMotorBPwmPin);
  Serial.print(F("\tmotor_B_dir_pin:"));
  Serial.print(kMotorBDirPin);
  Serial.print(F("\tsensor_A_sda_pin:"));
  Serial.print(kLoadCellASdaPin);
  Serial.print(F("\tsensor_A_scl_pin:"));
  Serial.print(kLoadCellASclPin);
  Serial.print(F("\tsensor_B_sda_pin:"));
  Serial.print(kLoadCellBSdaPin);
  Serial.print(F("\tsensor_B_scl_pin:"));
  Serial.print(kLoadCellBSclPin);
  Serial.print(F("\tload_cell_i2c_addr:"));
  Serial.print(kLoadCellI2cAddress);
  Serial.print(F("\tload_cell_counts_per_force_A:"));
  Serial.print(loadCellScaleA(), kConfigPrecision);
  Serial.print(F("\tload_cell_counts_per_force_B:"));
  Serial.println(loadCellScaleB(), kConfigPrecision);
}

void printHelp() {
  Serial.println(F("Commands:"));
  Serial.println(F("  hb             heartbeat from dashboard while running"));
  Serial.println(F("  mode pwm       use manual PWM mode"));
  Serial.println(F("  mode force     use dual force mode"));
  Serial.println(F("  start          enable outputs in the selected mode"));
  Serial.println(F("  stop           stop both motors"));
  Serial.println(F("  sel a|b|both   select motors for manual PWM mode"));
  Serial.println(F("  pwm 25         set signed manual pull PWM command"));
  Serial.println(F("  force A B      set nonnegative pull-force targets"));
  Serial.println(F("  limit A B      set non-binding dashboard reference limits"));
  Serial.println(F("  tare           set current load-cell readings as zero"));
  Serial.println(F("  ?              print config and help"));
}

void printLoadCellStatus(char sensorId, const LoadCellSensor& sensor) {
  const LoadCellSample sample = sensor.lastSample();
  Serial.print(F("load_cell_"));
  Serial.print(sensorId);
  Serial.print(F("_status:"));
  Serial.print(sensor.connected() ? 1 : 0);
  Serial.print(F("\tsda_pin:"));
  Serial.print(sensor.sdaPin());
  Serial.print(F("\tscl_pin:"));
  Serial.print(sensor.sclPin());
  Serial.print(F("\tzero_raw:"));
  Serial.print(sample.zeroCounts);
  Serial.print(F("\tmissed_samples:"));
  Serial.print(sample.missedSamples);
  Serial.print(F("\treconnect_count:"));
  Serial.println(sample.reconnectCount);
}

void printLoadCellStatuses() {
  printLoadCellStatus('A', loadCellA);
  printLoadCellStatus('B', loadCellB);
}

void tareLoadCells() {
  Serial.println(F("Taring load cells. Motors must be stopped."));
  outputEnabled = false;
  resetForceControllers();
  stopMotorDrivers();
  delay(500);

  bool tareA = loadCellA.tare();
  bool tareB = loadCellB.tare();
  latestSampleA = loadCellA.lastSample();
  latestSampleB = loadCellB.lastSample();
  const bool savedA = tareA && saveLoadCellZero('A', latestSampleA.zeroCounts);
  const bool savedB = tareB && saveLoadCellZero('B', latestSampleB.zeroCounts);

  Serial.print(F("tare_status:"));
  Serial.print(tareA && tareB && savedA && savedB ? 1 : 0);
  Serial.print(F("\tA:"));
  Serial.print(tareA ? 1 : 0);
  Serial.print(F("\tB:"));
  Serial.print(tareB ? 1 : 0);
  Serial.print(F("\tzero_A:"));
  Serial.print(latestSampleA.zeroCounts);
  Serial.print(F("\tzero_B:"));
  Serial.print(latestSampleB.zeroCounts);
  Serial.print(F("\tzero_saved_A:"));
  Serial.print(savedA ? 1 : 0);
  Serial.print(F("\tzero_saved_B:"));
  Serial.println(savedB ? 1 : 0);

  printLoadCellStatuses();
}

void stopOutputs(const __FlashStringHelper* reason) {
  outputEnabled = false;
  resetForceControllers();
  stopMotorDrivers();

  Serial.print(F("Motors stopped: "));
  Serial.println(reason);
}

void startOutputs() {
  outputEnabled = true;
  lastHeartbeatMs = millis();

  Serial.print(F("Motors started: mode="));
  Serial.print(runModeName());
  Serial.print(F(" selection="));
  Serial.print(selectionName());
  Serial.print(F(" pwm="));
  Serial.print(commandPwm);
  Serial.print(F(" target_A="));
  Serial.print(forceA.targetPullA, 3);
  Serial.print(F(" target_B="));
  Serial.println(forceB.targetPullA, 3);
}

void setRunMode(RunMode nextMode) {
  if (runMode != nextMode) {
    outputEnabled = false;
    resetForceControllers();
    stopMotorDrivers();
  }

  runMode = nextMode;
  Serial.print(F("Run mode = "));
  Serial.println(runModeName());
}

void setSelection(MotorSelection nextSelection) {
  selection = nextSelection;

  Serial.print(F("Selection = "));
  Serial.println(selectionName());
}

int clampManualPwm(int pwm) {
  return constrain(pwm, -kMaxTestPwm, kMaxTestPwm);
}

float clampForceLimit(float limitA) {
  return absFloat(limitA);
}

float clampForceTarget(float targetA, float limitA) {
  (void)limitA;
  return targetA < kZeroForceA ? kZeroForceA : targetA;
}

void setCommandPwm(int pwm) {
  setRunMode(RunMode::kManualPwm);
  commandPwm = clampManualPwm(pwm);

  Serial.print(F("Manual pull PWM command = "));
  Serial.println(commandPwm);
}

void setForceTargets(float targetA, float targetB) {
  float nextTargetA = clampForceTarget(targetA, forceA.limitA);
  float nextTargetB = clampForceTarget(targetB, forceB.limitA);

  if (nextTargetA <= kMinimumActiveForceA && forceA.targetPullA > kMinimumActiveForceA) {
    resetForceController(forceA);
  }
  if (nextTargetB <= kMinimumActiveForceA && forceB.targetPullA > kMinimumActiveForceA) {
    resetForceController(forceB);
  }

  forceA.targetPullA = nextTargetA;
  forceB.targetPullA = nextTargetB;

  Serial.print(F("Force target A = "));
  Serial.print(forceA.targetPullA, 3);
  Serial.print(F(" B = "));
  Serial.println(forceB.targetPullA, 3);
}

void setForceLimits(float limitA, float limitB) {
  forceA.limitA = clampForceLimit(limitA);
  forceB.limitA = clampForceLimit(limitB);
  resetForceControllers();

  Serial.print(F("Force reference limit A = "));
  Serial.print(forceA.limitA, 3);
  Serial.print(F(" B = "));
  Serial.println(forceB.limitA, 3);
}

bool parseFloatPair(const char* text, float& first, float& second) {
  while (*text == ' ' || *text == '\t') {
    text++;
  }

  char* end = nullptr;
  first = strtof(text, &end);
  if (end == text) {
    return false;
  }

  while (*end == ' ' || *end == '\t' || *end == ',') {
    end++;
  }

  char* secondEnd = nullptr;
  second = strtof(end, &secondEnd);
  if (secondEnd == end) {
    second = first;
  }

  return true;
}

void setSelectionFromCommand(const char* value) {
  while (*value == ' ' || *value == '\t') {
    value++;
  }

  if (strcmp(value, "a") == 0 || strcmp(value, "A") == 0) {
    setSelection(MotorSelection::kMotorA);
    return;
  }

  if (strcmp(value, "b") == 0 || strcmp(value, "B") == 0) {
    setSelection(MotorSelection::kMotorB);
    return;
  }

  if (strcmp(value, "both") == 0 || strcmp(value, "all") == 0 || strcmp(value, "ab") == 0) {
    setSelection(MotorSelection::kBoth);
    return;
  }

  if (strcmp(value, "none") == 0 || strcmp(value, "off") == 0) {
    setSelection(MotorSelection::kNone);
    return;
  }

  Serial.println(F("Unknown selection. Use a, b, both, or none."));
}

void setRunModeFromCommand(const char* value) {
  while (*value == ' ' || *value == '\t') {
    value++;
  }

  if (strcmp(value, "pwm") == 0 || strcmp(value, "manual") == 0) {
    setRunMode(RunMode::kManualPwm);
    return;
  }

  if (strcmp(value, "force") == 0 || strcmp(value, "control") == 0) {
    setRunMode(RunMode::kForceControl);
    return;
  }

  Serial.println(F("Unknown mode. Use pwm or force."));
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
    startOutputs();
    return;
  }

  if (strcmp(command, "stop") == 0) {
    stopOutputs(F("command"));
    return;
  }

  if (strcmp(command, "tare") == 0 || strcmp(command, "zero") == 0) {
    tareLoadCells();
    return;
  }

  if (command[0] == '?') {
    printConfig();
    printHelp();
    return;
  }

  if (strncmp(command, "mode", 4) == 0) {
    setRunModeFromCommand(command + 4);
    return;
  }

  if (strncmp(command, "sel", 3) == 0) {
    setSelectionFromCommand(command + 3);
    return;
  }

  if (strncmp(command, "pwm", 3) == 0) {
    setCommandPwm(atoi(command + 3));
    return;
  }

  if (strncmp(command, "force", 5) == 0 || strncmp(command, "target", 6) == 0) {
    float targetA = 0.0f;
    float targetB = 0.0f;
    const char* values = command[0] == 'f' ? command + 5 : command + 6;
    if (parseFloatPair(values, targetA, targetB)) {
      setRunMode(RunMode::kForceControl);
      setForceTargets(targetA, targetB);
    } else {
      Serial.println(F("Could not parse force targets."));
    }
    return;
  }

  if (strncmp(command, "limit", 5) == 0) {
    float limitA = 0.0f;
    float limitB = 0.0f;
    if (parseFloatPair(command + 5, limitA, limitB)) {
      setForceLimits(limitA, limitB);
    } else {
      Serial.println(F("Could not parse force limits."));
    }
    return;
  }

  if (command[0] == '0') {
    setForceTargets(kZeroForceA, kZeroForceA);
    commandPwm = kStoppedPwm;
    stopOutputs(F("zero command"));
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

int updateForceController(ForceController& controller, float measuredPullForce, float dtS) {
  if (controller.targetPullA <= kMinimumActiveForceA && measuredPullForce <= kZeroForceReleaseDeadbandA) {
    resetForceController(controller);
    return kStoppedPwm;
  }

  float errorA = controller.targetPullA - measuredPullForce;
  float candidateIntegralPwm = controller.integralPwm + errorA * kKiPwmPerAS * dtS;
  float unclampedPwm = errorA * kKpPwmPerA + candidateIntegralPwm;
  int targetPwm = constrain(static_cast<int>(roundf(unclampedPwm)), -kMaxControlPwm, kMaxControlPwm);

  bool saturatedHigh = targetPwm >= kMaxControlPwm && errorA > kPositiveErrorA;
  bool saturatedLow = targetPwm <= -kMaxControlPwm && errorA < kNegativeErrorA;
  if (!saturatedHigh && !saturatedLow) {
    controller.integralPwm = candidateIntegralPwm;
  }

  int deltaPwm = constrain(targetPwm - controller.commandPullPwm, -kMaxPwmStepPerControl, kMaxPwmStepPerControl);
  controller.commandPullPwm += deltaPwm;
  return controller.commandPullPwm;
}

void updateMotorOutputs(const LoadCellSample& sampleA, const LoadCellSample& sampleB, float dtS) {
  if (!outputEnabled) {
    resetForceControllers();
    stopMotorDrivers();
    return;
  }

  if (millis() - lastHeartbeatMs > kHeartbeatTimeoutMs) {
    stopOutputs(F("heartbeat timeout"));
    return;
  }

  if (runMode == RunMode::kManualPwm) {
    resetForceControllers();
    applyMotorOutputs(selectionIncludesA() ? kMotorAPullOutputSign * commandPwm : kStoppedPwm,
                      selectionIncludesB() ? kMotorBPullOutputSign * commandPwm : kStoppedPwm);
    return;
  }

  if ((forceA.targetPullA > kMinimumActiveForceA || outputPwmA != 0) && !sampleA.valid) {
    stopOutputs(F("load cell A not ready"));
    return;
  }

  if ((forceB.targetPullA > kMinimumActiveForceA || outputPwmB != 0) && !sampleB.valid) {
    stopOutputs(F("load cell B not ready"));
    return;
  }

  int pullPwmA = updateForceController(forceA, pullForceA(sampleA), dtS);
  int pullPwmB = updateForceController(forceB, pullForceB(sampleB), dtS);
  applyMotorOutputs(kMotorAPullOutputSign * pullPwmA, kMotorBPullOutputSign * pullPwmB);
}

bool forceAActive() {
  return runMode == RunMode::kForceControl && (forceA.targetPullA > kMinimumActiveForceA || outputPwmA != 0);
}

bool forceBActive() {
  return runMode == RunMode::kForceControl && (forceB.targetPullA > kMinimumActiveForceA || outputPwmB != 0);
}

void printDashboardTelemetry(const LoadCellSample& sampleA, const LoadCellSample& sampleB) {
  Serial.print(F("mode_id:3"));

  Serial.print(F("\trun_mode:"));
  Serial.print(runMode == RunMode::kForceControl ? 1 : 0);

  Serial.print(F("\tenabled:"));
  Serial.print(outputEnabled ? 1 : 0);

  Serial.print(F("\tselected_A:"));
  Serial.print(runMode == RunMode::kManualPwm ? (selectionIncludesA() ? 1 : 0) : (forceAActive() ? 1 : 0));

  Serial.print(F("\tselected_B:"));
  Serial.print(runMode == RunMode::kManualPwm ? (selectionIncludesB() ? 1 : 0) : (forceBActive() ? 1 : 0));

  Serial.print(F("\tlimit_A:"));
  Serial.print(forceA.limitA, 3);

  Serial.print(F("\tlimit_B:"));
  Serial.print(forceB.limitA, 3);

  Serial.print(F("\ttarget_A:"));
  Serial.print(forceA.targetPullA, 3);

  Serial.print(F("\ttarget_B:"));
  Serial.print(forceB.targetPullA, 3);

  Serial.print(F("\tpull_A:"));
  Serial.print(pullForceA(sampleA), 3);

  Serial.print(F("\tpull_B:"));
  Serial.print(pullForceB(sampleB), 3);

  Serial.print(F("\tpwm_A:"));
  Serial.print(outputPwmA);

  Serial.print(F("\tpwm_B:"));
  Serial.print(outputPwmB);

  Serial.print(F("\traw_A:"));
  Serial.print(rawForceA(sampleA), 3);
  Serial.print(F("\tfiltered_A:"));
  Serial.print(pullForceA(sampleA), 3);
  Serial.print(F("\tabs_A:"));
  Serial.print(absFloat(pullForceA(sampleA)), 3);

  Serial.print(F("\traw_B:"));
  Serial.print(rawForceB(sampleB), 3);
  Serial.print(F("\tfiltered_B:"));
  Serial.print(pullForceB(sampleB), 3);
  Serial.print(F("\tabs_B:"));
  Serial.print(absFloat(pullForceB(sampleB)), 3);

  Serial.print(F("\tload_ready_A:"));
  Serial.print(sampleA.connected ? 1 : 0);
  Serial.print(F("\tload_valid_A:"));
  Serial.print(sampleA.valid ? 1 : 0);
  Serial.print(F("\tload_raw_A:"));
  Serial.print(sampleA.rawCounts);
  Serial.print(F("\tload_delta_A:"));
  Serial.print(sampleA.deltaCounts);
  Serial.print(F("\tload_filtered_A:"));
  Serial.print(sampleA.filteredCounts, 1);
  Serial.print(F("\tload_zero_A:"));
  Serial.print(sampleA.zeroCounts);
  Serial.print(F("\tload_missed_A:"));
  Serial.print(sampleA.missedSamples);
  Serial.print(F("\tload_reconnect_A:"));
  Serial.print(sampleA.reconnectCount);

  Serial.print(F("\tload_ready_B:"));
  Serial.print(sampleB.connected ? 1 : 0);
  Serial.print(F("\tload_valid_B:"));
  Serial.print(sampleB.valid ? 1 : 0);
  Serial.print(F("\tload_raw_B:"));
  Serial.print(sampleB.rawCounts);
  Serial.print(F("\tload_delta_B:"));
  Serial.print(sampleB.deltaCounts);
  Serial.print(F("\tload_filtered_B:"));
  Serial.print(sampleB.filteredCounts, 1);
  Serial.print(F("\tload_zero_B:"));
  Serial.print(sampleB.zeroCounts);
  Serial.print(F("\tload_missed_B:"));
  Serial.print(sampleB.missedSamples);
  Serial.print(F("\tload_reconnect_B:"));
  Serial.print(sampleB.reconnectCount);

  Serial.print(F("\tcounts_per_force_A:"));
  Serial.print(loadCellScaleA(), 3);
  Serial.print(F("\tcounts_per_force_B:"));
  Serial.print(loadCellScaleB(), 3);

  Serial.println();
}

void reconnectMissingLoadCells(uint32_t nowMs) {
  if (nowMs - lastLoadCellReconnectMs < kLoadCellReconnectIntervalMs) {
    return;
  }
  lastLoadCellReconnectMs = nowMs;

  bool attempted = false;
  if (!loadCellA.connected()) {
    attempted = true;
    loadCellA.reconnect();
    latestSampleA = loadCellA.lastSample();
  }
  if (!loadCellB.connected()) {
    attempted = true;
    loadCellB.reconnect();
    latestSampleB = loadCellB.lastSample();
  }

  if (attempted) {
    printLoadCellStatuses();
  }
}

}  // namespace

void setup() {
  Serial.begin(kSerialBaud);
  delay(kStartupDelayMs);

  beginLoadCellCalibration();
  loadCellA.setZeroCounts(loadCellZeroA());
  loadCellB.setZeroCounts(loadCellZeroB());

  printHardwareSummary();

  motorA.begin();
  motorB.begin();
  loadCellA.begin();
  loadCellB.begin();

  delay(kPreCalibrationDelayMs);
  printLoadCellStatuses();
  stopOutputs(F("boot"));
  setForceLimits(kDefaultForceLimitA, kDefaultForceLimitA);
  setForceTargets(kDefaultForceTargetA, kDefaultForceTargetA);
  printConfig();
  printHelp();

  latestSampleA = loadCellA.readSample();
  latestSampleB = loadCellB.readSample();
  lastControlMs = millis();
  lastTelemetryMs = millis();
  lastLoadCellReconnectMs = millis();
}

void loop() {
  pollSerialCommands();

  uint32_t now = millis();
  reconnectMissingLoadCells(now);

  if (now - lastControlMs >= kControlPeriodMs) {
    float dtS = (now - lastControlMs) / kMillisPerSecond;
    lastControlMs = now;
    latestSampleA = loadCellA.readSample();
    latestSampleB = loadCellB.readSample();
    updateMotorOutputs(latestSampleA, latestSampleB, dtS);
  }

  if (now - lastTelemetryMs >= kTelemetryPeriodMs) {
    lastTelemetryMs = now;
    printDashboardTelemetry(latestSampleA, latestSampleB);
  }
}

}  // namespace spirobs::current_plotter_test_mode
