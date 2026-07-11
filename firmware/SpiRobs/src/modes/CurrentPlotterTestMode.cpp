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

constexpr uint32_t kSerialBaud = 230400;
constexpr uint32_t kStartupDelayMs = 1000;
constexpr uint32_t kPreCalibrationDelayMs = 500;
constexpr uint32_t kControlPeriodMs = 5;
constexpr uint32_t kTelemetryPeriodMs = 50;
constexpr uint32_t kLoadCellReconnectIntervalMs = 1000;
constexpr uint32_t kHeartbeatTimeoutMs = 700;
constexpr uint32_t kForceSampleTimeoutMs = 100;
constexpr float kMillisPerSecond = 1000.0f;

constexpr int kDefaultTestPwm = 25;
constexpr int kMaxTestPwm = 80;
constexpr int kMaxControlPwm = 127;
constexpr int kMaxForcePullPwm = 30;
constexpr int kMaxForceReleasePwm = 20;
constexpr int kMaxDampingPwm = 15;
constexpr int kStoppedPwm = 0;
constexpr int kMaxPwmStepPerControl = 1;
constexpr float kMaxFreshSampleDtS = 0.100f;

constexpr int kMotorAPullOutputSign = -1;
constexpr int kMotorBPullOutputSign = 1;
constexpr float kLoadCellAPullSenseSign = 1.0f;
constexpr float kLoadCellBPullSenseSign = 1.0f;

constexpr float kZeroForce = 0.0f;
constexpr float kDefaultRequestedForce = kZeroForce;
constexpr float kDefaultForceLimit = 250.0f;
constexpr float kMaxAllowedForce = 1000.0f;
constexpr float kDefaultMinimumTautForce = 20.0f;
constexpr float kDefaultTargetRampGfPerSecond = 25.0f;
constexpr float kMinimumTargetRampGfPerSecond = 1.0f;
constexpr float kMaximumTargetRampGfPerSecond = 500.0f;
constexpr float kForceTargetStep = 1.0f;
constexpr float kForceErrorDeadbandGf = 1.0f;
constexpr float kForceLimitReleaseHysteresisGf = 5.0f;
constexpr float kKpPwmPerGf = 0.30f;
// Integral supplies the nonzero holding PWM that P-only control cannot provide
// through motor dead zone and cord friction. Keep it deliberately slow while
// the coupled mechanism is being tuned.
constexpr float kKiPwmPerGfSecond = 0.10f;
constexpr float kKdPwmPerGfPerSecond = 0.06f;
constexpr float kForceRateFilterAlpha = 0.15f;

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
  float requestedForce = kDefaultRequestedForce;
  float limitForce = kDefaultForceLimit;
  float rampedTargetForce = kDefaultRequestedForce;
  float integralPwm = 0.0f;
  float filteredForceRateGfPerSecond = 0.0f;
  float dampingPwm = 0.0f;
  float previousMeasuredForce = 0.0f;
  float lastErrorForce = 0.0f;
  float lastDtS = 0.0f;
  int commandPullPwm = kStoppedPwm;
  uint32_t lastFreshUpdateMs = 0;
  bool targetInitialized = false;
  bool measurementInitialized = false;
  bool limitReleaseActive = false;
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
float minimumTautForce = kDefaultMinimumTautForce;
float targetRampGfPerSecond = kDefaultTargetRampGfPerSecond;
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

float loadCellCountsToGramForce(float counts, float countsPerGramForce) {
  return counts / countsPerGramForce;
}

float pullForceA(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellAPullSenseSign * loadCellCountsToGramForce(sample.filteredCounts, loadCellScaleA())
             : 0.0f;
}

float pullForceB(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellBPullSenseSign * loadCellCountsToGramForce(sample.filteredCounts, loadCellScaleB())
             : 0.0f;
}

float unfilteredForceA(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellAPullSenseSign * loadCellCountsToGramForce(sample.deltaCounts, loadCellScaleA())
             : 0.0f;
}

float unfilteredForceB(const LoadCellSample& sample) {
  return sample.valid
             ? kLoadCellBPullSenseSign * loadCellCountsToGramForce(sample.deltaCounts, loadCellScaleB())
             : 0.0f;
}

void resetForceController(ForceController& controller) {
  controller.rampedTargetForce = kDefaultRequestedForce;
  controller.integralPwm = 0.0f;
  controller.filteredForceRateGfPerSecond = 0.0f;
  controller.dampingPwm = 0.0f;
  controller.previousMeasuredForce = 0.0f;
  controller.lastErrorForce = 0.0f;
  controller.lastDtS = 0.0f;
  controller.commandPullPwm = kStoppedPwm;
  controller.lastFreshUpdateMs = 0;
  controller.targetInitialized = false;
  controller.measurementInitialized = false;
  controller.limitReleaseActive = false;
}

float desiredControlTargetForce(const ForceController& controller) {
  const float safeTargetCeiling = max(kZeroForce,
                                      controller.limitForce - kForceLimitReleaseHysteresisGf);
  return min(max(controller.requestedForce, minimumTautForce), safeTargetCeiling);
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
  Serial.println(F("Force unit: gf (gram-force)"));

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
  Serial.print(kMaxAllowedForce, kConfigPrecision);
  Serial.print(F("\tforce_limits_enabled:1"));
  Serial.print(F("\tforce_unit_gf:1"));
  Serial.print(F("\tcalibration_saved_A:"));
  Serial.print(loadCellCalibrationIsSaved('A') ? 1 : 0);
  Serial.print(F("\tcalibration_saved_B:"));
  Serial.print(loadCellCalibrationIsSaved('B') ? 1 : 0);
  Serial.print(F("\tscale_saved_A:"));
  Serial.print(loadCellScaleIsSaved('A') ? 1 : 0);
  Serial.print(F("\tscale_saved_B:"));
  Serial.print(loadCellScaleIsSaved('B') ? 1 : 0);
  Serial.print(F("\tzero_saved_A:"));
  Serial.print(loadCellZeroIsSaved('A') ? 1 : 0);
  Serial.print(F("\tzero_saved_B:"));
  Serial.print(loadCellZeroIsSaved('B') ? 1 : 0);
  Serial.print(F("\tmax_force_pull_pwm:"));
  Serial.print(kMaxForcePullPwm);
  Serial.print(F("\tmax_force_release_pwm:"));
  Serial.print(kMaxForceReleasePwm);
  Serial.print(F("\tkp_pwm_per_gf:"));
  Serial.print(kKpPwmPerGf, kConfigPrecision);
  Serial.print(F("\tki_pwm_per_gf_s:"));
  Serial.print(kKiPwmPerGfSecond, kConfigPrecision);
  Serial.print(F("\tkd_pwm_per_gf_s:"));
  Serial.print(kKdPwmPerGfPerSecond, kConfigPrecision);
  Serial.print(F("\tdefault_limit_A:"));
  Serial.print(kDefaultForceLimit, kConfigPrecision);
  Serial.print(F("\tdefault_target_A:"));
  Serial.print(kDefaultRequestedForce, kConfigPrecision);
  Serial.print(F("\tminimum_taut_force:"));
  Serial.print(minimumTautForce, kConfigPrecision);
  Serial.print(F("\ttarget_ramp_gf_s:"));
  Serial.print(targetRampGfPerSecond, kConfigPrecision);
  Serial.print(F("\tstep_A:"));
  Serial.print(kForceTargetStep, kConfigPrecision);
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
  Serial.println(F("  force A B      set nonnegative requested-force targets in gf"));
  Serial.println(F("  taut F         set the minimum taut force in gf"));
  Serial.println(F("  ramp R         set force-target ramp rate in gf/s"));
  Serial.println(F("  limit A B      set enforced per-cord maximum targets in gf"));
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
  if (runMode == RunMode::kForceControl &&
      (!loadCellCalibrationIsSaved('A') || !loadCellCalibrationIsSaved('B'))) {
    stopOutputs(F("saved signed gf calibration required for both load cells"));
    return;
  }

  const uint32_t nowMs = millis();
  resetForceControllers();
  if (runMode == RunMode::kForceControl) {
    forceA.lastFreshUpdateMs = nowMs;
    forceB.lastFreshUpdateMs = nowMs;
  }
  outputEnabled = true;
  lastHeartbeatMs = nowMs;

  Serial.print(F("Motors started: mode="));
  Serial.print(runModeName());
  Serial.print(F(" selection="));
  Serial.print(selectionName());
  Serial.print(F(" pwm="));
  Serial.print(commandPwm);
  Serial.print(F(" target_A="));
  Serial.print(forceA.requestedForce, 3);
  Serial.print(F(" target_B="));
  Serial.println(forceB.requestedForce, 3);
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

float clampForceLimit(float limitForce) {
  return absFloat(limitForce);
}

float clampForceTarget(float targetForce, float limitForce) {
  const float enforcedLimit = min(absFloat(limitForce), kMaxAllowedForce);
  return constrain(targetForce, kZeroForce, enforcedLimit);
}

void setCommandPwm(int pwm) {
  setRunMode(RunMode::kManualPwm);
  commandPwm = clampManualPwm(pwm);

  Serial.print(F("Manual pull PWM command = "));
  Serial.println(commandPwm);
}

void setForceTargets(float targetA, float targetB) {
  forceA.requestedForce = clampForceTarget(targetA, forceA.limitForce);
  forceB.requestedForce = clampForceTarget(targetB, forceB.limitForce);

  Serial.print(F("Requested force A = "));
  Serial.print(forceA.requestedForce, 3);
  Serial.print(F(" B = "));
  Serial.println(forceB.requestedForce, 3);
}

void setMinimumTautForce(float force) {
  minimumTautForce = constrain(force, kZeroForce, kMaxAllowedForce);

  Serial.print(F("Minimum taut force = "));
  Serial.println(minimumTautForce, 3);
}

void setTargetRamp(float gfPerSecond) {
  targetRampGfPerSecond = constrain(gfPerSecond,
                                   kMinimumTargetRampGfPerSecond,
                                   kMaximumTargetRampGfPerSecond);

  Serial.print(F("Force target ramp = "));
  Serial.print(targetRampGfPerSecond, 3);
  Serial.println(F(" gf/s"));
}

void setForceLimits(float limitA, float limitB) {
  forceA.limitForce = clampForceLimit(limitA);
  forceB.limitForce = clampForceLimit(limitB);
  forceA.requestedForce = clampForceTarget(forceA.requestedForce, forceA.limitForce);
  forceB.requestedForce = clampForceTarget(forceB.requestedForce, forceB.limitForce);
  resetForceControllers();

  Serial.print(F("Force reference limit A = "));
  Serial.print(forceA.limitForce, 3);
  Serial.print(F(" B = "));
  Serial.println(forceB.limitForce, 3);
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

  if (strncmp(command, "taut", 4) == 0) {
    char* end = nullptr;
    float force = strtof(command + 4, &end);
    if (end != command + 4) {
      setMinimumTautForce(force);
    } else {
      Serial.println(F("Could not parse minimum taut force."));
    }
    return;
  }

  if (strncmp(command, "ramp", 4) == 0) {
    char* end = nullptr;
    float gfPerSecond = strtof(command + 4, &end);
    if (end != command + 4) {
      setTargetRamp(gfPerSecond);
    } else {
      Serial.println(F("Could not parse target ramp."));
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

  if (strcmp(command, "0") == 0) {
    setRunMode(RunMode::kForceControl);
    setForceTargets(kZeroForce, kZeroForce);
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
  const float desiredTargetForce = desiredControlTargetForce(controller);
  if (!controller.targetInitialized) {
    controller.rampedTargetForce = constrain(measuredPullForce, kZeroForce, controller.limitForce);
    controller.targetInitialized = true;
  } else if (dtS > 0.0f) {
    const float maxTargetStep = targetRampGfPerSecond * dtS;
    controller.rampedTargetForce += constrain(desiredTargetForce - controller.rampedTargetForce,
                                              -maxTargetStep,
                                              maxTargetStep);
  }

  if (!controller.measurementInitialized) {
    controller.previousMeasuredForce = measuredPullForce;
    controller.filteredForceRateGfPerSecond = 0.0f;
    controller.measurementInitialized = true;
  } else if (dtS > 0.0f) {
    const float rawForceRate = (measuredPullForce - controller.previousMeasuredForce) / dtS;
    controller.filteredForceRateGfPerSecond +=
        (rawForceRate - controller.filteredForceRateGfPerSecond) * kForceRateFilterAlpha;
    controller.previousMeasuredForce = measuredPullForce;
  }
  controller.dampingPwm = constrain(
      -kKdPwmPerGfPerSecond * controller.filteredForceRateGfPerSecond,
      -static_cast<float>(kMaxDampingPwm),
      static_cast<float>(kMaxDampingPwm));

  if (controller.limitReleaseActive) {
    controller.limitReleaseActive =
        measuredPullForce > controller.limitForce - kForceLimitReleaseHysteresisGf;
  } else {
    controller.limitReleaseActive = measuredPullForce >= controller.limitForce;
  }

  if (controller.limitReleaseActive) {
    controller.integralPwm = 0.0f;
    controller.commandPullPwm = -kMaxForceReleasePwm;
    controller.lastErrorForce = controller.rampedTargetForce - measuredPullForce;
    controller.lastDtS = dtS;
    return controller.commandPullPwm;
  }

  const float errorForce = controller.rampedTargetForce - measuredPullForce;
  const bool withinDeadband = absFloat(errorForce) <= kForceErrorDeadbandGf;
  const bool targetRamping = absFloat(desiredTargetForce - controller.rampedTargetForce) > kForceErrorDeadbandGf;
  const bool integralMustUnwind = controller.integralPwm * errorForce < 0.0f;
  const bool integrate = !withinDeadband && (!targetRamping || integralMustUnwind);
  const float candidateIntegralPwm = !integrate
                                         ? controller.integralPwm
                                         : constrain(
                                               controller.integralPwm + errorForce * kKiPwmPerGfSecond * dtS,
                                               -static_cast<float>(kMaxForceReleasePwm),
                                               static_cast<float>(kMaxForcePullPwm));
  const float proportionalPwm = withinDeadband ? 0.0f : errorForce * kKpPwmPerGf;
  const float unclampedPwm = proportionalPwm + candidateIntegralPwm + controller.dampingPwm;
  int targetPwm = constrain(static_cast<int>(roundf(unclampedPwm)),
                            -kMaxForceReleasePwm, kMaxForcePullPwm);

  const bool saturatedHigh = targetPwm >= kMaxForcePullPwm && errorForce > 0.0f;
  const bool saturatedLow = targetPwm <= -kMaxForceReleasePwm && errorForce < 0.0f;
  if (!saturatedHigh && !saturatedLow) {
    controller.integralPwm = candidateIntegralPwm;
  }

  int deltaPwm = constrain(targetPwm - controller.commandPullPwm, -kMaxPwmStepPerControl, kMaxPwmStepPerControl);
  controller.commandPullPwm += deltaPwm;
  controller.lastErrorForce = errorForce;
  controller.lastDtS = dtS;
  return controller.commandPullPwm;
}

void updateFreshForceController(ForceController& controller,
                                float measuredPullForce,
                                uint32_t nowMs) {
  float dtS = 0.0f;
  if (controller.lastFreshUpdateMs != 0) {
    dtS = min((nowMs - controller.lastFreshUpdateMs) / kMillisPerSecond, kMaxFreshSampleDtS);
  }
  controller.lastFreshUpdateMs = nowMs;
  updateForceController(controller, measuredPullForce, dtS);
}

void updateMotorOutputs(const LoadCellSample& sampleA,
                        const LoadCellSample& sampleB,
                        uint32_t nowMs) {
  if (!outputEnabled) {
    resetForceControllers();
    stopMotorDrivers();
    return;
  }

  if (nowMs - lastHeartbeatMs > kHeartbeatTimeoutMs) {
    stopOutputs(F("heartbeat timeout"));
    return;
  }

  if (runMode == RunMode::kManualPwm) {
    resetForceControllers();
    applyMotorOutputs(selectionIncludesA() ? kMotorAPullOutputSign * commandPwm : kStoppedPwm,
                      selectionIncludesB() ? kMotorBPullOutputSign * commandPwm : kStoppedPwm);
    return;
  }

  if (!sampleA.valid) {
    stopOutputs(F("load cell A not ready"));
    return;
  }

  if (!sampleB.valid) {
    stopOutputs(F("load cell B not ready"));
    return;
  }

  if (nowMs - forceA.lastFreshUpdateMs > kForceSampleTimeoutMs) {
    stopOutputs(F("load cell A sample timeout"));
    return;
  }

  if (nowMs - forceB.lastFreshUpdateMs > kForceSampleTimeoutMs) {
    stopOutputs(F("load cell B sample timeout"));
    return;
  }

  if (sampleA.fresh) {
    updateFreshForceController(forceA, pullForceA(sampleA), nowMs);
  }
  if (sampleB.fresh) {
    updateFreshForceController(forceB, pullForceB(sampleB), nowMs);
  }

  applyMotorOutputs(kMotorAPullOutputSign * forceA.commandPullPwm,
                    kMotorBPullOutputSign * forceB.commandPullPwm);
}

bool forceAActive() {
  return runMode == RunMode::kForceControl;
}

bool forceBActive() {
  return runMode == RunMode::kForceControl;
}

void printDashboardTelemetry(const LoadCellSample& sampleA, const LoadCellSample& sampleB) {
  const float measuredForceA = pullForceA(sampleA);
  const float measuredForceB = pullForceB(sampleB);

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
  Serial.print(forceA.limitForce, 3);

  Serial.print(F("\tlimit_B:"));
  Serial.print(forceB.limitForce, 3);

  Serial.print(F("\ttarget_A:"));
  Serial.print(forceA.requestedForce, 3);

  Serial.print(F("\ttarget_B:"));
  Serial.print(forceB.requestedForce, 3);

  Serial.print(F("\tcontrol_target_A:"));
  Serial.print(forceA.rampedTargetForce, 3);

  Serial.print(F("\tcontrol_target_B:"));
  Serial.print(forceB.rampedTargetForce, 3);

  Serial.print(F("\tdesired_target_A:"));
  Serial.print(desiredControlTargetForce(forceA), 3);

  Serial.print(F("\tdesired_target_B:"));
  Serial.print(desiredControlTargetForce(forceB), 3);

  Serial.print(F("\tminimum_taut_force:"));
  Serial.print(minimumTautForce, 3);

  Serial.print(F("\tpull_A:"));
  Serial.print(measuredForceA, 3);

  Serial.print(F("\tpull_B:"));
  Serial.print(measuredForceB, 3);

  Serial.print(F("\tintegral_pwm_A:"));
  Serial.print(forceA.integralPwm, 3);

  Serial.print(F("\tintegral_pwm_B:"));
  Serial.print(forceB.integralPwm, 3);

  Serial.print(F("\tdamping_pwm_A:"));
  Serial.print(forceA.dampingPwm, 3);

  Serial.print(F("\tdamping_pwm_B:"));
  Serial.print(forceB.dampingPwm, 3);

  Serial.print(F("\tforce_rate_A:"));
  Serial.print(forceA.filteredForceRateGfPerSecond, 2);

  Serial.print(F("\tforce_rate_B:"));
  Serial.print(forceB.filteredForceRateGfPerSecond, 2);

  Serial.print(F("\tlimit_release_A:"));
  Serial.print(forceA.limitReleaseActive ? 1 : 0);

  Serial.print(F("\tlimit_release_B:"));
  Serial.print(forceB.limitReleaseActive ? 1 : 0);

  Serial.print(F("\tpwm_A:"));
  Serial.print(outputPwmA);

  Serial.print(F("\tpwm_B:"));
  Serial.print(outputPwmB);

  Serial.print(F("\tcontrol_pwm_A:"));
  Serial.print(forceA.commandPullPwm);

  Serial.print(F("\tcontrol_pwm_B:"));
  Serial.print(forceB.commandPullPwm);

  Serial.print(F("\tunfiltered_A:"));
  Serial.print(unfilteredForceA(sampleA), 3);

  Serial.print(F("\tunfiltered_B:"));
  Serial.print(unfilteredForceB(sampleB), 3);

  Serial.print(F("\tload_ready_A:"));
  Serial.print(sampleA.connected ? 1 : 0);
  Serial.print(F("\tload_valid_A:"));
  Serial.print(sampleA.valid ? 1 : 0);
  Serial.print(F("\tload_missed_A:"));
  Serial.print(sampleA.missedSamples);
  Serial.print(F("\tload_reconnect_A:"));
  Serial.print(sampleA.reconnectCount);

  Serial.print(F("\tload_ready_B:"));
  Serial.print(sampleB.connected ? 1 : 0);
  Serial.print(F("\tload_valid_B:"));
  Serial.print(sampleB.valid ? 1 : 0);
  Serial.print(F("\tload_missed_B:"));
  Serial.print(sampleB.missedSamples);
  Serial.print(F("\tload_reconnect_B:"));
  Serial.print(sampleB.reconnectCount);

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
  setForceLimits(kDefaultForceLimit, kDefaultForceLimit);
  setMinimumTautForce(kDefaultMinimumTautForce);
  setForceTargets(kDefaultRequestedForce, kDefaultRequestedForce);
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
    lastControlMs = now;
    latestSampleA = loadCellA.readSample();
    latestSampleB = loadCellB.readSample();
    updateMotorOutputs(latestSampleA, latestSampleB, now);
  }

  if (now - lastTelemetryMs >= kTelemetryPeriodMs) {
    lastTelemetryMs = now;
    printDashboardTelemetry(latestSampleA, latestSampleB);
  }
}

}  // namespace spirobs::current_plotter_test_mode
