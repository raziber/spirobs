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
// Background browser tabs commonly clamp JavaScript timers to about 1 s.
// Keep the motor heartbeat finite, but allow ordinary window switching.
constexpr uint32_t kHeartbeatTimeoutMs = 2500;
constexpr uint32_t kForceSampleTimeoutMs = 100;
constexpr float kMillisPerSecond = 1000.0f;

constexpr int kDefaultTestPwm = 25;
constexpr int kMaxTestPwm = 80;
constexpr int kMaxControlPwm = 127;
constexpr int kMaxTunableForcePwm = 40;
constexpr int kMaxForceReleasePwm = 20;
constexpr int kMaxCommonControlPwm = 25;
constexpr int kMaxDifferentialControlPwm = 25;
constexpr int kMaxJogPwm = 25;
constexpr int kStoppedPwm = 0;
constexpr int kMaxPwmStepPerControl = 1;
constexpr float kMaxFreshSampleDtS = 0.100f;
constexpr uint32_t kDefaultJogDurationMs = 150;
constexpr uint32_t kMinimumJogDurationMs = 50;
constexpr uint32_t kMaximumJogDurationMs = 500;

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
// The user-facing targets remain A/B forces. Internally the controller uses
// common force Fc=(Fa+Fb)/2 and differential force Fd=(Fa-Fb)/2 so the two
// motors do not independently fight through the shared mechanism.
constexpr float kCommonKpPwmPerGf = 0.12f;
constexpr float kDifferentialKpPwmPerGf = 0.18f;
constexpr float kCommonKdPwmPerGfPerSecond = 0.04f;
constexpr float kDifferentialKdPwmPerGfPerSecond = 0.08f;
// Integral is intentionally disabled for the first coupled-controller tests.
// It will be reintroduced only after P+D motion is stable and motor dead-zone
// behavior has been measured.
constexpr float kCommonKiPwmPerGfSecond = 0.0f;
constexpr float kDifferentialKiPwmPerGfSecond = 0.0f;
constexpr float kForceRateFilterAlpha = 0.15f;
// Tension PI uses load-cell response rate as a motion proxy because this
// hardware has no capstan encoder. These thresholds therefore detect
// "commanded but no tension response", not literal shaft velocity.
constexpr float kTensionStuckErrorGf = 3.0f;
constexpr int kTensionStuckCommandPwm = 2;
constexpr float kTensionStationaryRateGfPerSecond = 1.0f;
constexpr float kTensionMovingRateGfPerSecond = 3.0f;
constexpr uint32_t kTensionStuckDwellMs = 250;
constexpr uint32_t kTensionSlippingDwellMs = 150;
constexpr float kTensionBreakawayRampPwmPerSecond = 10.0f;
constexpr int kTensionSlackRecoveryPwm = 8;
constexpr int kTensionRunningFrictionPwm = 4;
constexpr float kTensionSlackExitHysteresisGf = 3.0f;
constexpr float kTensionIntegralLimitFraction = 0.60f;

constexpr uint16_t kCommandBufferSize = 192;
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
  kJogTest,
};

enum class JogAxis {
  kCommon,
  kDifferential,
};

enum class ForceControllerType {
  kCoupledPid,
  kIndependentPid,
  kBangBang,
  kTensionPi,
};

enum class TensionState {
  kNormal,
  kStuck,
  kSlipping,
  kSlack,
};

struct ControllerTuning {
  float kp1 = kCommonKpPwmPerGf;
  float ki1 = kCommonKiPwmPerGfSecond;
  float kd1 = kCommonKdPwmPerGfPerSecond;
  float kp2 = kDifferentialKpPwmPerGf;
  float ki2 = kDifferentialKiPwmPerGfSecond;
  float kd2 = kDifferentialKdPwmPerGfPerSecond;
  float deadbandGf = kForceErrorDeadbandGf;
  int maxPwm1 = kMaxCommonControlPwm;
  int maxPwm2 = kMaxDifferentialControlPwm;
  int bangPullPwm = 25;
  int bangReleasePwm = 20;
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

struct CoupledForceController {
  float commonForce = 0.0f;
  float differentialForce = 0.0f;
  float commonTargetForce = 0.0f;
  float differentialTargetForce = 0.0f;
  float commonErrorForce = 0.0f;
  float differentialErrorForce = 0.0f;
  float commonIntegralPwm = 0.0f;
  float differentialIntegralPwm = 0.0f;
  float filteredCommonForceRate = 0.0f;
  float filteredDifferentialForceRate = 0.0f;
  float commonDampingPwm = 0.0f;
  float differentialDampingPwm = 0.0f;
  float previousCommonForce = 0.0f;
  float previousDifferentialForce = 0.0f;
  float commonCommandPwm = 0.0f;
  float differentialCommandPwm = 0.0f;
  uint32_t lastUpdateMs = 0;
  uint32_t consumedSampleCountA = 0;
  uint32_t consumedSampleCountB = 0;
  bool measurementInitialized = false;
};

struct TensionCableController {
  TensionState state = TensionState::kNormal;
  uint32_t stateSinceMs = 0;
  uint32_t stuckEvidenceSinceMs = 0;
  float breakawayBoostPwm = 0.0f;
  float frictionPwm = 0.0f;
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
CoupledForceController coupledForce;
TensionCableController tensionA;
TensionCableController tensionB;
ForceControllerType forceControllerType = ForceControllerType::kCoupledPid;
ControllerTuning controllerTuning;
JogAxis jogAxis = JogAxis::kCommon;
int jogDirection = 1;
int jogCommandPwmA = 0;
int jogCommandPwmB = 0;
uint32_t jogStartedMs = 0;
uint32_t jogEndsMs = 0;
uint32_t jogDurationMs = kDefaultJogDurationMs;
bool jogActive = false;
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
    case RunMode::kJogTest:
      return "jog";
    case RunMode::kForceControl:
      return "force";
    case RunMode::kManualPwm:
    default:
      return "pwm";
  }
}

int runModeTelemetryId() {
  if (runMode == RunMode::kJogTest) {
    return 2;
  }
  return runMode == RunMode::kForceControl ? 1 : 0;
}

const char* jogAxisName() {
  return jogAxis == JogAxis::kDifferential ? "differential" : "common";
}

const char* forceControllerName() {
  switch (forceControllerType) {
    case ForceControllerType::kTensionPi:
      return "tension";
    case ForceControllerType::kIndependentPid:
      return "independent";
    case ForceControllerType::kBangBang:
      return "bangbang";
    case ForceControllerType::kCoupledPid:
    default:
      return "coupled";
  }
}

int forceControllerTelemetryId() {
  switch (forceControllerType) {
    case ForceControllerType::kIndependentPid:
      return 1;
    case ForceControllerType::kBangBang:
      return 2;
    case ForceControllerType::kTensionPi:
      return 3;
    case ForceControllerType::kCoupledPid:
    default:
      return 0;
  }
}

int tensionStateTelemetryId(TensionState state) {
  switch (state) {
    case TensionState::kStuck:
      return 1;
    case TensionState::kSlipping:
      return 2;
    case TensionState::kSlack:
      return 3;
    case TensionState::kNormal:
    default:
      return 0;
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

void resetCoupledForceController() {
  coupledForce = CoupledForceController{};
}

void resetTensionControllers() {
  tensionA = TensionCableController{};
  tensionB = TensionCableController{};
}

void resetJogTest() {
  jogCommandPwmA = 0;
  jogCommandPwmB = 0;
  jogStartedMs = 0;
  jogEndsMs = 0;
  jogActive = false;
}

float desiredControlTargetForce(const ForceController& controller) {
  const float safeTargetCeiling = max(kZeroForce,
                                      controller.limitForce - kForceLimitReleaseHysteresisGf);
  return min(max(controller.requestedForce, minimumTautForce), safeTargetCeiling);
}

void resetForceControllers() {
  resetForceController(forceA);
  resetForceController(forceB);
  resetCoupledForceController();
  resetTensionControllers();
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
  Serial.print(kMaxTunableForcePwm);
  Serial.print(F("\tmax_force_release_pwm:"));
  Serial.print(kMaxForceReleasePwm);
  Serial.print(F("\tmax_tunable_force_pwm:"));
  Serial.print(kMaxTunableForcePwm);
  Serial.print(F("\tmax_jog_pwm:"));
  Serial.print(kMaxJogPwm);
  Serial.print(F("\tdefault_jog_ms:"));
  Serial.print(kDefaultJogDurationMs);
  Serial.print(F("\tmin_jog_ms:"));
  Serial.print(kMinimumJogDurationMs);
  Serial.print(F("\tmax_jog_ms:"));
  Serial.print(kMaximumJogDurationMs);
  Serial.print(F("\tcontroller_type:"));
  Serial.print(forceControllerTelemetryId());

  Serial.print(F("\tcontroller_kp1:"));
  Serial.print(controllerTuning.kp1, kConfigPrecision);
  Serial.print(F("\tcontroller_ki1:"));
  Serial.print(controllerTuning.ki1, kConfigPrecision);
  Serial.print(F("\tcontroller_kd1:"));
  Serial.print(controllerTuning.kd1, kConfigPrecision);
  Serial.print(F("\tcontroller_kp2:"));
  Serial.print(controllerTuning.kp2, kConfigPrecision);
  Serial.print(F("\tcontroller_ki2:"));
  Serial.print(controllerTuning.ki2, kConfigPrecision);
  Serial.print(F("\tcontroller_kd2:"));
  Serial.print(controllerTuning.kd2, kConfigPrecision);
  Serial.print(F("\tcontroller_deadband_gf:"));
  Serial.print(controllerTuning.deadbandGf, kConfigPrecision);
  Serial.print(F("\tcontroller_max_pwm1:"));
  Serial.print(controllerTuning.maxPwm1);
  Serial.print(F("\tcontroller_max_pwm2:"));
  Serial.print(controllerTuning.maxPwm2);
  Serial.print(F("\tcontroller_bang_pull_pwm:"));
  Serial.print(controllerTuning.bangPullPwm);
  Serial.print(F("\tcontroller_bang_release_pwm:"));
  Serial.print(controllerTuning.bangReleasePwm);
  Serial.print(F("\ttension_stuck_error_gf:"));
  Serial.print(kTensionStuckErrorGf, kConfigPrecision);
  Serial.print(F("\ttension_stuck_command_pwm:"));
  Serial.print(kTensionStuckCommandPwm);
  Serial.print(F("\ttension_stationary_rate_gf_s:"));
  Serial.print(kTensionStationaryRateGfPerSecond, kConfigPrecision);
  Serial.print(F("\ttension_moving_rate_gf_s:"));
  Serial.print(kTensionMovingRateGfPerSecond, kConfigPrecision);
  Serial.print(F("\ttension_stuck_dwell_ms:"));
  Serial.print(kTensionStuckDwellMs);
  Serial.print(F("\ttension_slipping_dwell_ms:"));
  Serial.print(kTensionSlippingDwellMs);
  Serial.print(F("\ttension_breakaway_ramp_pwm_s:"));
  Serial.print(kTensionBreakawayRampPwmPerSecond, kConfigPrecision);
  Serial.print(F("\ttension_slack_recovery_pwm:"));
  Serial.print(kTensionSlackRecoveryPwm);
  Serial.print(F("\ttension_running_friction_pwm:"));
  Serial.print(kTensionRunningFrictionPwm);
  Serial.print(F("\ttension_slack_exit_hysteresis_gf:"));
  Serial.print(kTensionSlackExitHysteresisGf, kConfigPrecision);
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
  Serial.println(F("  jog AXIS DIR PWM MS MAX_A MAX_B  one safe common/differential pulse"));
  Serial.println(F("  control TYPE KP1 KI1 KD1 KP2 KI2 KD2 BAND MAX1 MAX2 PULL RELEASE"));
  Serial.println(F("    TYPE tension: A/B PI; PULL=A breakaway PWM, RELEASE=B breakaway PWM"));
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
  resetJogTest();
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
  Serial.print(forceB.requestedForce, 3);
  Serial.print(F(" controller="));
  Serial.println(forceControllerName());
}

void setRunMode(RunMode nextMode) {
  if (runMode != nextMode) {
    outputEnabled = false;
    resetJogTest();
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

void startJogTest(JogAxis axis,
                  int direction,
                  int pwm,
                  uint32_t durationMs,
                  float limitA,
                  float limitB) {
  stopOutputs(F("preparing jog test"));
  runMode = RunMode::kJogTest;

  if (!loadCellCalibrationIsSaved('A') || !loadCellCalibrationIsSaved('B')) {
    Serial.println(F("jog_rejected:1\treason:saved signed gf calibration required"));
    return;
  }
  if (!latestSampleA.valid || !latestSampleB.valid) {
    Serial.println(F("jog_rejected:1\treason:both load cells must be valid"));
    return;
  }

  forceA.limitForce = constrain(absFloat(limitA), 1.0f, kMaxAllowedForce);
  forceB.limitForce = constrain(absFloat(limitB), 1.0f, kMaxAllowedForce);
  const float measuredA = pullForceA(latestSampleA);
  const float measuredB = pullForceB(latestSampleB);
  if (measuredA >= forceA.limitForce || measuredB >= forceB.limitForce) {
    Serial.print(F("jog_rejected:1\treason:force already at cutoff\tpull_A:"));
    Serial.print(measuredA, 3);
    Serial.print(F("\tpull_B:"));
    Serial.print(measuredB, 3);
    Serial.print(F("\tlimit_A:"));
    Serial.print(forceA.limitForce, 3);
    Serial.print(F("\tlimit_B:"));
    Serial.println(forceB.limitForce, 3);
    return;
  }

  jogAxis = axis;
  jogDirection = direction < 0 ? -1 : 1;
  const int boundedPwm = constrain(abs(pwm), 1, kMaxJogPwm);
  jogDurationMs = constrain(durationMs, kMinimumJogDurationMs, kMaximumJogDurationMs);
  if (jogAxis == JogAxis::kCommon) {
    jogCommandPwmA = jogDirection * boundedPwm;
    jogCommandPwmB = jogDirection * boundedPwm;
  } else {
    jogCommandPwmA = jogDirection * boundedPwm;
    jogCommandPwmB = -jogDirection * boundedPwm;
  }
  forceA.commandPullPwm = jogCommandPwmA;
  forceB.commandPullPwm = jogCommandPwmB;

  const uint32_t nowMs = millis();
  jogStartedMs = nowMs;
  jogEndsMs = nowMs + jogDurationMs;
  jogActive = true;
  outputEnabled = true;
  forceA.lastFreshUpdateMs = nowMs;
  forceB.lastFreshUpdateMs = nowMs;
  lastHeartbeatMs = nowMs;
  applyMotorOutputs(kMotorAPullOutputSign * jogCommandPwmA,
                    kMotorBPullOutputSign * jogCommandPwmB);

  Serial.print(F("jog_started:1\taxis:"));
  Serial.print(jogAxisName());
  Serial.print(F("\tdirection:"));
  Serial.print(jogDirection);
  Serial.print(F("\tpwm:"));
  Serial.print(boundedPwm);
  Serial.print(F("\tduration_ms:"));
  Serial.print(jogDurationMs);
  Serial.print(F("\tlimit_A:"));
  Serial.print(forceA.limitForce, 3);
  Serial.print(F("\tlimit_B:"));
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

void startJogFromCommand(char* values) {
  char* axisText = strtok(values, " \t");
  char* directionText = strtok(nullptr, " \t");
  char* pwmText = strtok(nullptr, " \t");
  char* durationText = strtok(nullptr, " \t");
  char* limitAText = strtok(nullptr, " \t");
  char* limitBText = strtok(nullptr, " \t");
  if (!axisText || !directionText || !pwmText || !durationText ||
      !limitAText || !limitBText) {
    Serial.println(F("Could not parse jog. Use: jog common|differential +|- PWM MS MAX_A MAX_B"));
    return;
  }

  JogAxis axis;
  if (strcmp(axisText, "common") == 0 || strcmp(axisText, "c") == 0) {
    axis = JogAxis::kCommon;
  } else if (strcmp(axisText, "differential") == 0 || strcmp(axisText, "diff") == 0 ||
             strcmp(axisText, "d") == 0) {
    axis = JogAxis::kDifferential;
  } else {
    Serial.println(F("Unknown jog axis. Use common or differential."));
    return;
  }

  int direction = 0;
  if (strcmp(directionText, "+") == 0 || strcmp(directionText, "positive") == 0 ||
      strcmp(directionText, "pull") == 0) {
    direction = 1;
  } else if (strcmp(directionText, "-") == 0 || strcmp(directionText, "negative") == 0 ||
             strcmp(directionText, "release") == 0) {
    direction = -1;
  } else {
    Serial.println(F("Unknown jog direction. Use + or -."));
    return;
  }

  startJogTest(axis,
               direction,
               atoi(pwmText),
               static_cast<uint32_t>(strtoul(durationText, nullptr, 10)),
               strtof(limitAText, nullptr),
               strtof(limitBText, nullptr));
}

void setControllerFromCommand(char* values) {
  char* tokens[12] = {};
  for (uint8_t index = 0; index < 12; ++index) {
    tokens[index] = strtok(index == 0 ? values : nullptr, " \t");
    if (!tokens[index]) {
      Serial.println(F("Could not parse controller settings."));
      return;
    }
  }

  ForceControllerType nextType;
  if (strcmp(tokens[0], "coupled") == 0) {
    nextType = ForceControllerType::kCoupledPid;
  } else if (strcmp(tokens[0], "independent") == 0 || strcmp(tokens[0], "pid") == 0) {
    nextType = ForceControllerType::kIndependentPid;
  } else if (strcmp(tokens[0], "bangbang") == 0 || strcmp(tokens[0], "bang") == 0) {
    nextType = ForceControllerType::kBangBang;
  } else if (strcmp(tokens[0], "tension") == 0 || strcmp(tokens[0], "tensionpi") == 0) {
    nextType = ForceControllerType::kTensionPi;
  } else {
    Serial.println(F("Unknown controller. Use coupled, independent, bangbang, or tension."));
    return;
  }

  ControllerTuning next;
  next.kp1 = constrain(strtof(tokens[1], nullptr), 0.0f, 100.0f);
  next.ki1 = constrain(strtof(tokens[2], nullptr), 0.0f, 100.0f);
  next.kd1 = constrain(strtof(tokens[3], nullptr), 0.0f, 100.0f);
  next.kp2 = constrain(strtof(tokens[4], nullptr), 0.0f, 100.0f);
  next.ki2 = constrain(strtof(tokens[5], nullptr), 0.0f, 100.0f);
  next.kd2 = constrain(strtof(tokens[6], nullptr), 0.0f, 100.0f);
  next.deadbandGf = constrain(strtof(tokens[7], nullptr), 0.0f, 1000.0f);
  next.maxPwm1 = constrain(atoi(tokens[8]), 1, kMaxTunableForcePwm);
  next.maxPwm2 = constrain(atoi(tokens[9]), 1, kMaxTunableForcePwm);
  next.bangPullPwm = constrain(atoi(tokens[10]), 1, kMaxTunableForcePwm);
  next.bangReleasePwm = constrain(atoi(tokens[11]), 1, kMaxTunableForcePwm);

  if (outputEnabled) {
    stopOutputs(F("controller settings changed"));
  } else {
    resetForceControllers();
  }
  forceControllerType = nextType;
  controllerTuning = next;

  Serial.print(F("controller_status:1\ttype:"));
  Serial.print(forceControllerTelemetryId());
  Serial.print(F("\tkp1:"));
  Serial.print(controllerTuning.kp1, 4);
  Serial.print(F("\tki1:"));
  Serial.print(controllerTuning.ki1, 4);
  Serial.print(F("\tkd1:"));
  Serial.print(controllerTuning.kd1, 4);
  Serial.print(F("\tkp2:"));
  Serial.print(controllerTuning.kp2, 4);
  Serial.print(F("\tki2:"));
  Serial.print(controllerTuning.ki2, 4);
  Serial.print(F("\tkd2:"));
  Serial.print(controllerTuning.kd2, 4);
  Serial.print(F("\tband:"));
  Serial.print(controllerTuning.deadbandGf, 3);
  Serial.print(F("\tmax1:"));
  Serial.print(controllerTuning.maxPwm1);
  Serial.print(F("\tmax2:"));
  Serial.print(controllerTuning.maxPwm2);
  Serial.print(F("\tpull:"));
  Serial.print(controllerTuning.bangPullPwm);
  Serial.print(F("\trelease:"));
  Serial.println(controllerTuning.bangReleasePwm);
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

  if (strncmp(command, "jog", 3) == 0) {
    startJogFromCommand(command + 3);
    return;
  }

  if (strncmp(command, "control", 7) == 0) {
    setControllerFromCommand(command + 7);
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

void updateLimitRelease(ForceController& controller, float measuredForce) {
  if (controller.limitReleaseActive) {
    controller.limitReleaseActive =
        measuredForce > controller.limitForce - kForceLimitReleaseHysteresisGf;
  } else {
    controller.limitReleaseActive = measuredForce >= controller.limitForce;
  }
}

int slewPwm(int currentPwm, int targetPwm) {
  return currentPwm + constrain(targetPwm - currentPwm,
                                -kMaxPwmStepPerControl,
                                kMaxPwmStepPerControl);
}

float signedMagnitude(float directionValue, float magnitude) {
  return directionValue > 0.0f ? magnitude : directionValue < 0.0f ? -magnitude : 0.0f;
}

void setTensionState(TensionCableController& tension,
                     ForceController& controller,
                     TensionState nextState,
                     uint32_t nowMs) {
  if (tension.state == nextState) {
    return;
  }

  const TensionState previousState = tension.state;
  tension.state = nextState;
  tension.stateSinceMs = nowMs;
  tension.stuckEvidenceSinceMs = 0;
  tension.breakawayBoostPwm = 0.0f;
  tension.frictionPwm = 0.0f;

  if (nextState == TensionState::kSlack) {
    controller.integralPwm = 0.0f;
  } else if (previousState == TensionState::kStuck &&
             nextState == TensionState::kSlipping) {
    // Static friction has just broken. Remove boost immediately and shed
    // stored integral so the cable does not jump through the target.
    controller.integralPwm *= 0.5f;
  }
}

int updateTensionPiController(ForceController& controller,
                              TensionCableController& tension,
                              float measuredForce,
                              float error,
                              float forceRate,
                              float kp,
                              float ki,
                              int maxPwm,
                              int breakawayPwm,
                              bool targetsRamping,
                              float dtS,
                              uint32_t nowMs) {
  const float slackThreshold = min(minimumTautForce,
                                   desiredControlTargetForce(controller));
  if (slackThreshold > 0.0f && measuredForce < slackThreshold) {
    setTensionState(tension, controller, TensionState::kSlack, nowMs);
  } else if (tension.state == TensionState::kSlack) {
    if (measuredForce >= slackThreshold + kTensionSlackExitHysteresisGf) {
      setTensionState(tension, controller, TensionState::kNormal, nowMs);
    }
  } else {
    const bool moving = absFloat(forceRate) >= kTensionMovingRateGfPerSecond;
    const bool stuckEvidence =
        absFloat(error) >= max(controllerTuning.deadbandGf, kTensionStuckErrorGf) &&
        abs(controller.commandPullPwm) >= kTensionStuckCommandPwm &&
        absFloat(forceRate) <= kTensionStationaryRateGfPerSecond;

    if (tension.state == TensionState::kStuck && moving) {
      setTensionState(tension, controller, TensionState::kSlipping, nowMs);
    } else if (tension.state == TensionState::kSlipping &&
               nowMs - tension.stateSinceMs >= kTensionSlippingDwellMs) {
      setTensionState(tension, controller, TensionState::kNormal, nowMs);
    } else if (tension.state != TensionState::kStuck) {
      if (stuckEvidence) {
        if (tension.stuckEvidenceSinceMs == 0) {
          tension.stuckEvidenceSinceMs = nowMs;
        } else if (nowMs - tension.stuckEvidenceSinceMs >= kTensionStuckDwellMs) {
          setTensionState(tension, controller, TensionState::kStuck, nowMs);
        }
      } else {
        tension.stuckEvidenceSinceMs = 0;
      }
    }
  }

  if (tension.state == TensionState::kSlack) {
    controller.integralPwm = 0.0f;
    const bool tensionResponding =
        forceRate >= kTensionMovingRateGfPerSecond;
    const float proportionalPwm = kp * max(error, 0.0f);
    float minimumEffortPwm = static_cast<float>(kTensionSlackRecoveryPwm);
    if (tensionResponding) {
      // Once the cable begins taking up, drop the static-friction boost and
      // retain only the smaller running-friction compensation.
      tension.breakawayBoostPwm = 0.0f;
      minimumEffortPwm = static_cast<float>(kTensionRunningFrictionPwm);
    } else if (dtS > 0.0f) {
      tension.breakawayBoostPwm = max(
          static_cast<float>(kTensionSlackRecoveryPwm),
          min(tension.breakawayBoostPwm + kTensionBreakawayRampPwmPerSecond * dtS,
              static_cast<float>(breakawayPwm)));
      minimumEffortPwm = tension.breakawayBoostPwm;
    }

    const float recoveryPwm = max(proportionalPwm, minimumEffortPwm);
    tension.frictionPwm = max(0.0f, recoveryPwm - proportionalPwm);
    return static_cast<int>(roundf(constrain(
        recoveryPwm,
        0.0f,
        static_cast<float>(maxPwm))));
  }

  if (tension.state == TensionState::kStuck && dtS > 0.0f) {
    tension.breakawayBoostPwm = min(
        max(tension.breakawayBoostPwm,
            static_cast<float>(abs(controller.commandPullPwm))) +
            kTensionBreakawayRampPwmPerSecond * dtS,
        static_cast<float>(breakawayPwm));
  } else if (tension.state == TensionState::kSlipping) {
    tension.breakawayBoostPwm = 0.0f;
  } else {
    tension.breakawayBoostPwm = 0.0f;
  }

  const float basePwm = kp * error + controller.integralPwm;
  const float minimumEffortPwm = tension.state == TensionState::kStuck
                                     ? tension.breakawayBoostPwm
                                 : tension.state == TensionState::kSlipping
                                     ? static_cast<float>(kTensionRunningFrictionPwm)
                                     : 0.0f;
  tension.frictionPwm = signedMagnitude(
      error,
      max(0.0f, minimumEffortPwm - absFloat(basePwm)));

  const float integralLimit = maxPwm * kTensionIntegralLimitFraction;
  if (!targetsRamping && tension.state != TensionState::kStuck && dtS > 0.0f) {
    const float candidateIntegral = constrain(
        controller.integralPwm + error * ki * dtS,
        -integralLimit,
        integralLimit);
    const float candidateOutput = kp * error + candidateIntegral + tension.frictionPwm;
    const bool insideOutputLimit = absFloat(candidateOutput) <= maxPwm;
    const bool unwindsPositiveSaturation = candidateOutput > maxPwm && error < 0.0f;
    const bool unwindsNegativeSaturation = candidateOutput < -maxPwm && error > 0.0f;
    if (insideOutputLimit || unwindsPositiveSaturation || unwindsNegativeSaturation) {
      controller.integralPwm = candidateIntegral;
    }
  }

  const float finalBasePwm = kp * error + controller.integralPwm;
  tension.frictionPwm = signedMagnitude(
      error,
      max(0.0f, minimumEffortPwm - absFloat(finalBasePwm)));
  const float output = constrain(
      finalBasePwm + tension.frictionPwm,
      -static_cast<float>(maxPwm),
      static_cast<float>(maxPwm));
  return static_cast<int>(roundf(output));
}

void updateCoupledForceController(float measuredForceA,
                                  float measuredForceB,
                                  float dtS,
                                  uint32_t nowMs) {
  const float desiredTargetA = desiredControlTargetForce(forceA);
  const float desiredTargetB = desiredControlTargetForce(forceB);

  if (!forceA.targetInitialized || !forceB.targetInitialized) {
    forceA.rampedTargetForce = constrain(measuredForceA, kZeroForce, forceA.limitForce);
    forceB.rampedTargetForce = constrain(measuredForceB, kZeroForce, forceB.limitForce);
    forceA.targetInitialized = true;
    forceB.targetInitialized = true;
  } else if (dtS > 0.0f) {
    const float maxTargetStep = targetRampGfPerSecond * dtS;
    forceA.rampedTargetForce += constrain(desiredTargetA - forceA.rampedTargetForce,
                                          -maxTargetStep,
                                          maxTargetStep);
    forceB.rampedTargetForce += constrain(desiredTargetB - forceB.rampedTargetForce,
                                          -maxTargetStep,
                                          maxTargetStep);
  }

  coupledForce.commonForce = 0.5f * (measuredForceA + measuredForceB);
  coupledForce.differentialForce = 0.5f * (measuredForceA - measuredForceB);
  coupledForce.commonTargetForce =
      0.5f * (forceA.rampedTargetForce + forceB.rampedTargetForce);
  coupledForce.differentialTargetForce =
      0.5f * (forceA.rampedTargetForce - forceB.rampedTargetForce);

  if (!coupledForce.measurementInitialized) {
    coupledForce.previousCommonForce = coupledForce.commonForce;
    coupledForce.previousDifferentialForce = coupledForce.differentialForce;
    coupledForce.measurementInitialized = true;
  } else if (dtS > 0.0f) {
    const float rawCommonRate =
        (coupledForce.commonForce - coupledForce.previousCommonForce) / dtS;
    const float rawDifferentialRate =
        (coupledForce.differentialForce - coupledForce.previousDifferentialForce) / dtS;
    coupledForce.filteredCommonForceRate +=
        (rawCommonRate - coupledForce.filteredCommonForceRate) * kForceRateFilterAlpha;
    coupledForce.filteredDifferentialForceRate +=
        (rawDifferentialRate - coupledForce.filteredDifferentialForceRate) * kForceRateFilterAlpha;
    coupledForce.previousCommonForce = coupledForce.commonForce;
    coupledForce.previousDifferentialForce = coupledForce.differentialForce;
  }

  coupledForce.commonErrorForce = coupledForce.commonTargetForce - coupledForce.commonForce;
  coupledForce.differentialErrorForce =
      coupledForce.differentialTargetForce - coupledForce.differentialForce;
  const float rawErrorA = forceA.rampedTargetForce - measuredForceA;
  const float rawErrorB = forceB.rampedTargetForce - measuredForceB;
  const float band = controllerTuning.deadbandGf;
  const float commonError = absFloat(coupledForce.commonErrorForce) <= band
                                ? 0.0f
                                : coupledForce.commonErrorForce;
  const float differentialError = absFloat(coupledForce.differentialErrorForce) <= band
                                      ? 0.0f
                                      : coupledForce.differentialErrorForce;
  const float errorA = absFloat(rawErrorA) <= band ? 0.0f : rawErrorA;
  const float errorB = absFloat(rawErrorB) <= band ? 0.0f : rawErrorB;
  coupledForce.commonErrorForce = commonError;
  coupledForce.differentialErrorForce = differentialError;

  const float forceRateA =
      coupledForce.filteredCommonForceRate + coupledForce.filteredDifferentialForceRate;
  const float forceRateB =
      coupledForce.filteredCommonForceRate - coupledForce.filteredDifferentialForceRate;
  const bool targetsRamping = absFloat(desiredTargetA - forceA.rampedTargetForce) > band ||
                              absFloat(desiredTargetB - forceB.rampedTargetForce) > band;
  int targetPwmA = 0;
  int targetPwmB = 0;

  if (forceControllerType == ForceControllerType::kCoupledPid) {
    coupledForce.commonDampingPwm = constrain(
        -controllerTuning.kd1 * coupledForce.filteredCommonForceRate,
        -static_cast<float>(controllerTuning.maxPwm1),
        static_cast<float>(controllerTuning.maxPwm1));
    coupledForce.differentialDampingPwm = constrain(
        -controllerTuning.kd2 * coupledForce.filteredDifferentialForceRate,
        -static_cast<float>(controllerTuning.maxPwm2),
        static_cast<float>(controllerTuning.maxPwm2));
    if (!targetsRamping && dtS > 0.0f) {
      coupledForce.commonIntegralPwm = constrain(
          coupledForce.commonIntegralPwm + commonError * controllerTuning.ki1 * dtS,
          -static_cast<float>(controllerTuning.maxPwm1),
          static_cast<float>(controllerTuning.maxPwm1));
      coupledForce.differentialIntegralPwm = constrain(
          coupledForce.differentialIntegralPwm + differentialError * controllerTuning.ki2 * dtS,
          -static_cast<float>(controllerTuning.maxPwm2),
          static_cast<float>(controllerTuning.maxPwm2));
    }
    const float commonPwm = constrain(
        commonError * controllerTuning.kp1 + coupledForce.commonIntegralPwm +
            coupledForce.commonDampingPwm,
        -static_cast<float>(controllerTuning.maxPwm1),
        static_cast<float>(controllerTuning.maxPwm1));
    const float differentialPwm = constrain(
        differentialError * controllerTuning.kp2 + coupledForce.differentialIntegralPwm +
            coupledForce.differentialDampingPwm,
        -static_cast<float>(controllerTuning.maxPwm2),
        static_cast<float>(controllerTuning.maxPwm2));
    targetPwmA = constrain(static_cast<int>(roundf(commonPwm + differentialPwm)),
                           -kMaxTunableForcePwm,
                           kMaxTunableForcePwm);
    targetPwmB = constrain(static_cast<int>(roundf(commonPwm - differentialPwm)),
                           -kMaxTunableForcePwm,
                           kMaxTunableForcePwm);
    forceA.integralPwm = coupledForce.commonIntegralPwm + coupledForce.differentialIntegralPwm;
    forceB.integralPwm = coupledForce.commonIntegralPwm - coupledForce.differentialIntegralPwm;
    forceA.dampingPwm = coupledForce.commonDampingPwm + coupledForce.differentialDampingPwm;
    forceB.dampingPwm = coupledForce.commonDampingPwm - coupledForce.differentialDampingPwm;
  } else if (forceControllerType == ForceControllerType::kIndependentPid) {
    forceA.dampingPwm = constrain(-controllerTuning.kd1 * forceRateA,
                                  -static_cast<float>(controllerTuning.maxPwm1),
                                  static_cast<float>(controllerTuning.maxPwm1));
    forceB.dampingPwm = constrain(-controllerTuning.kd2 * forceRateB,
                                  -static_cast<float>(controllerTuning.maxPwm2),
                                  static_cast<float>(controllerTuning.maxPwm2));
    if (!targetsRamping && dtS > 0.0f) {
      forceA.integralPwm = constrain(
          forceA.integralPwm + errorA * controllerTuning.ki1 * dtS,
          -static_cast<float>(controllerTuning.maxPwm1),
          static_cast<float>(controllerTuning.maxPwm1));
      forceB.integralPwm = constrain(
          forceB.integralPwm + errorB * controllerTuning.ki2 * dtS,
          -static_cast<float>(controllerTuning.maxPwm2),
          static_cast<float>(controllerTuning.maxPwm2));
    }
    targetPwmA = constrain(static_cast<int>(roundf(
                               errorA * controllerTuning.kp1 + forceA.integralPwm + forceA.dampingPwm)),
                           -controllerTuning.maxPwm1,
                           controllerTuning.maxPwm1);
    targetPwmB = constrain(static_cast<int>(roundf(
                               errorB * controllerTuning.kp2 + forceB.integralPwm + forceB.dampingPwm)),
                           -controllerTuning.maxPwm2,
                           controllerTuning.maxPwm2);
    coupledForce.commonIntegralPwm = 0.5f * (forceA.integralPwm + forceB.integralPwm);
    coupledForce.differentialIntegralPwm = 0.5f * (forceA.integralPwm - forceB.integralPwm);
    coupledForce.commonDampingPwm = 0.5f * (forceA.dampingPwm + forceB.dampingPwm);
    coupledForce.differentialDampingPwm = 0.5f * (forceA.dampingPwm - forceB.dampingPwm);
  } else if (forceControllerType == ForceControllerType::kTensionPi) {
    forceA.dampingPwm = 0.0f;
    forceB.dampingPwm = 0.0f;
    coupledForce.commonIntegralPwm = 0.0f;
    coupledForce.differentialIntegralPwm = 0.0f;
    coupledForce.commonDampingPwm = 0.0f;
    coupledForce.differentialDampingPwm = 0.0f;
    targetPwmA = updateTensionPiController(forceA,
                                           tensionA,
                                           measuredForceA,
                                           errorA,
                                           forceRateA,
                                           controllerTuning.kp1,
                                           controllerTuning.ki1,
                                           controllerTuning.maxPwm1,
                                           controllerTuning.bangPullPwm,
                                           targetsRamping,
                                           dtS,
                                           nowMs);
    targetPwmB = updateTensionPiController(forceB,
                                           tensionB,
                                           measuredForceB,
                                           errorB,
                                           forceRateB,
                                           controllerTuning.kp2,
                                           controllerTuning.ki2,
                                           controllerTuning.maxPwm2,
                                           controllerTuning.bangReleasePwm,
                                           targetsRamping,
                                           dtS,
                                           nowMs);
    forceA.dampingPwm = tensionA.frictionPwm;
    forceB.dampingPwm = tensionB.frictionPwm;
    coupledForce.commonIntegralPwm = 0.5f * (forceA.integralPwm + forceB.integralPwm);
    coupledForce.differentialIntegralPwm = 0.5f * (forceA.integralPwm - forceB.integralPwm);
    coupledForce.commonDampingPwm = 0.5f * (tensionA.frictionPwm + tensionB.frictionPwm);
    coupledForce.differentialDampingPwm = 0.5f * (tensionA.frictionPwm - tensionB.frictionPwm);
  } else {
    forceA.integralPwm = 0.0f;
    forceB.integralPwm = 0.0f;
    forceA.dampingPwm = 0.0f;
    forceB.dampingPwm = 0.0f;
    coupledForce.commonIntegralPwm = 0.0f;
    coupledForce.differentialIntegralPwm = 0.0f;
    coupledForce.commonDampingPwm = 0.0f;
    coupledForce.differentialDampingPwm = 0.0f;
    targetPwmA = errorA > 0.0f ? controllerTuning.bangPullPwm
               : errorA < 0.0f ? -controllerTuning.bangReleasePwm
                               : 0;
    targetPwmB = errorB > 0.0f ? controllerTuning.bangPullPwm
               : errorB < 0.0f ? -controllerTuning.bangReleasePwm
                               : 0;
  }

  updateLimitRelease(forceA, measuredForceA);
  updateLimitRelease(forceB, measuredForceB);
  if (forceA.limitReleaseActive) {
    targetPwmA = -kMaxForceReleasePwm;
    forceA.integralPwm = 0.0f;
    forceB.integralPwm = 0.0f;
    coupledForce.commonIntegralPwm = 0.0f;
    coupledForce.differentialIntegralPwm = 0.0f;
    resetTensionControllers();
  }
  if (forceB.limitReleaseActive) {
    targetPwmB = -kMaxForceReleasePwm;
    forceA.integralPwm = 0.0f;
    forceB.integralPwm = 0.0f;
    coupledForce.commonIntegralPwm = 0.0f;
    coupledForce.differentialIntegralPwm = 0.0f;
    resetTensionControllers();
  }

  const bool directBangBang = forceControllerType == ForceControllerType::kBangBang;
  forceA.commandPullPwm = forceA.limitReleaseActive
                              ? -kMaxForceReleasePwm
                              : directBangBang ? targetPwmA
                                               : slewPwm(forceA.commandPullPwm, targetPwmA);
  forceB.commandPullPwm = forceB.limitReleaseActive
                              ? -kMaxForceReleasePwm
                              : directBangBang ? targetPwmB
                                               : slewPwm(forceB.commandPullPwm, targetPwmB);
  forceA.filteredForceRateGfPerSecond = forceRateA;
  forceB.filteredForceRateGfPerSecond = forceRateB;
  forceA.lastErrorForce = forceA.rampedTargetForce - measuredForceA;
  forceB.lastErrorForce = forceB.rampedTargetForce - measuredForceB;
  forceA.lastDtS = dtS;
  forceB.lastDtS = dtS;
  coupledForce.commonCommandPwm = 0.5f * (forceA.commandPullPwm + forceB.commandPullPwm);
  coupledForce.differentialCommandPwm = 0.5f * (forceA.commandPullPwm - forceB.commandPullPwm);
}

void updateMotorOutputs(const LoadCellSample& sampleA,
                        const LoadCellSample& sampleB,
                        uint32_t nowMs) {
  if (!outputEnabled) {
    resetForceControllers();
    stopMotorDrivers();
    return;
  }

  if (runMode == RunMode::kJogTest) {
    if (!jogActive) {
      stopOutputs(F("jog inactive"));
      return;
    }
    if (!sampleA.valid || !sampleB.valid) {
      stopOutputs(F("jog load cell invalid"));
      return;
    }
    if (sampleA.fresh) {
      forceA.lastFreshUpdateMs = nowMs;
    }
    if (sampleB.fresh) {
      forceB.lastFreshUpdateMs = nowMs;
    }
    if (nowMs - forceA.lastFreshUpdateMs > kForceSampleTimeoutMs ||
        nowMs - forceB.lastFreshUpdateMs > kForceSampleTimeoutMs) {
      stopOutputs(F("jog load cell sample timeout"));
      return;
    }
    if (pullForceA(sampleA) >= forceA.limitForce ||
        pullForceB(sampleB) >= forceB.limitForce) {
      stopOutputs(F("jog force cutoff"));
      return;
    }
    if (static_cast<int32_t>(nowMs - jogEndsMs) >= 0) {
      stopOutputs(F("jog complete"));
      return;
    }
    applyMotorOutputs(kMotorAPullOutputSign * jogCommandPwmA,
                      kMotorBPullOutputSign * jogCommandPwmB);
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

  if (sampleA.fresh) {
    forceA.lastFreshUpdateMs = nowMs;
  }
  if (sampleB.fresh) {
    forceB.lastFreshUpdateMs = nowMs;
  }

  if (nowMs - forceA.lastFreshUpdateMs > kForceSampleTimeoutMs) {
    stopOutputs(F("load cell A sample timeout"));
    return;
  }

  if (nowMs - forceB.lastFreshUpdateMs > kForceSampleTimeoutMs) {
    stopOutputs(F("load cell B sample timeout"));
    return;
  }

  // Only update the coupled controller after receiving one new sample from
  // each cell. This prevents an asynchronous A or B read from looking like a
  // real differential-force impulse.
  const bool haveNewPair =
      sampleA.sampleCount != coupledForce.consumedSampleCountA &&
      sampleB.sampleCount != coupledForce.consumedSampleCountB;
  if (haveNewPair) {
    float dtS = 0.0f;
    if (coupledForce.lastUpdateMs != 0) {
      dtS = min((nowMs - coupledForce.lastUpdateMs) / kMillisPerSecond,
                kMaxFreshSampleDtS);
    }
    coupledForce.lastUpdateMs = nowMs;
    coupledForce.consumedSampleCountA = sampleA.sampleCount;
    coupledForce.consumedSampleCountB = sampleB.sampleCount;
    updateCoupledForceController(pullForceA(sampleA), pullForceB(sampleB), dtS, nowMs);
  }

  applyMotorOutputs(kMotorAPullOutputSign * forceA.commandPullPwm,
                    kMotorBPullOutputSign * forceB.commandPullPwm);
}

bool forceAActive() {
  return runMode == RunMode::kForceControl ||
         (runMode == RunMode::kJogTest && jogActive && jogCommandPwmA != 0);
}

bool forceBActive() {
  return runMode == RunMode::kForceControl ||
         (runMode == RunMode::kJogTest && jogActive && jogCommandPwmB != 0);
}

void printDashboardTelemetry(const LoadCellSample& sampleA, const LoadCellSample& sampleB) {
  const float measuredForceA = pullForceA(sampleA);
  const float measuredForceB = pullForceB(sampleB);

  Serial.print(F("mode_id:3"));

  Serial.print(F("\trun_mode:"));
  Serial.print(runModeTelemetryId());

  Serial.print(F("\tcontroller_type:"));
  Serial.print(forceControllerTelemetryId());

  Serial.print(F("\ttension_state_A:"));
  Serial.print(tensionStateTelemetryId(tensionA.state));

  Serial.print(F("\ttension_state_B:"));
  Serial.print(tensionStateTelemetryId(tensionB.state));

  Serial.print(F("\tfriction_pwm_A:"));
  Serial.print(tensionA.frictionPwm, 3);

  Serial.print(F("\tfriction_pwm_B:"));
  Serial.print(tensionB.frictionPwm, 3);

  Serial.print(F("\tbreakaway_pwm_A:"));
  Serial.print(tensionA.breakawayBoostPwm, 3);

  Serial.print(F("\tbreakaway_pwm_B:"));
  Serial.print(tensionB.breakawayBoostPwm, 3);

  Serial.print(F("\tenabled:"));
  Serial.print(outputEnabled ? 1 : 0);

  Serial.print(F("\tselected_A:"));
  Serial.print(runMode == RunMode::kManualPwm ? (selectionIncludesA() ? 1 : 0) : (forceAActive() ? 1 : 0));

  Serial.print(F("\tselected_B:"));
  Serial.print(runMode == RunMode::kManualPwm ? (selectionIncludesB() ? 1 : 0) : (forceBActive() ? 1 : 0));

  Serial.print(F("\tjog_active:"));
  Serial.print(jogActive ? 1 : 0);
  Serial.print(F("\tjog_axis:"));
  Serial.print(jogAxis == JogAxis::kDifferential ? 1 : 0);
  Serial.print(F("\tjog_direction:"));
  Serial.print(jogDirection);
  Serial.print(F("\tjog_duration_ms:"));
  Serial.print(jogDurationMs);
  Serial.print(F("\tjog_remaining_ms:"));
  const uint32_t nowMs = millis();
  Serial.print(jogActive && static_cast<int32_t>(jogEndsMs - nowMs) > 0
                   ? jogEndsMs - nowMs
                   : 0);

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

  Serial.print(F("\tcommon_force:"));
  Serial.print(coupledForce.commonForce, 3);

  Serial.print(F("\tcommon_target:"));
  Serial.print(coupledForce.commonTargetForce, 3);

  Serial.print(F("\tdifferential_force:"));
  Serial.print(coupledForce.differentialForce, 3);

  Serial.print(F("\tdifferential_target:"));
  Serial.print(coupledForce.differentialTargetForce, 3);

  Serial.print(F("\tcommon_error:"));
  Serial.print(coupledForce.commonErrorForce, 3);

  Serial.print(F("\tdifferential_error:"));
  Serial.print(coupledForce.differentialErrorForce, 3);

  Serial.print(F("\tcommon_control_pwm:"));
  Serial.print(coupledForce.commonCommandPwm, 3);

  Serial.print(F("\tdifferential_control_pwm:"));
  Serial.print(coupledForce.differentialCommandPwm, 3);

  Serial.print(F("\tcommon_damping_pwm:"));
  Serial.print(coupledForce.commonDampingPwm, 3);

  Serial.print(F("\tdifferential_damping_pwm:"));
  Serial.print(coupledForce.differentialDampingPwm, 3);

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
