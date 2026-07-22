#include "modes/CurrentPlotterTestMode.h"

#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "LoadCellCalibration.h"
#include "LoadCellSensor.h"
#include "MotorDriver.h"
#include "NetworkConsole.h"
#include "QuadratureEncoder.h"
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
constexpr float kSecondsPerMillisecond = 0.001f;
constexpr float kGramForceToNewton = 0.00980665f;
constexpr float kTwoPi = 6.28318530718f;

constexpr int kDefaultTestPwm = 25;
constexpr int kMaxTestPwm = 80;
constexpr int kMaxControlPwm = static_cast<int>(kMaxDuty);
// Controller tuning may use the motor driver's complete 8-bit duty range.
// Force limits, sample freshness, and the heartbeat remain separate stops.
constexpr int kMaxTunableForcePwm = kMaxControlPwm;
constexpr int kMaxForceReleasePwm = 20;
constexpr int kMaxCommonControlPwm = 25;
constexpr int kMaxDifferentialControlPwm = 25;
constexpr int kMaxJogPwm = 25;
constexpr int kStoppedPwm = 0;
constexpr int kMaxPwmStepPerControl = 1;
constexpr float kEncoderPwmSlewPerSecond = 200.0f;
constexpr float kMaxFreshSampleDtS = 0.100f;
constexpr uint32_t kDefaultJogDurationMs = 150;
constexpr uint32_t kMinimumJogDurationMs = 50;
constexpr uint32_t kMaximumJogDurationMs = 500;

constexpr float kDefaultEncoderCommonKpPwmPerTurn = 2000.0f;
constexpr float kDefaultEncoderCommonKdPwmPerTurnPerSecond = 2.0f;
constexpr float kDefaultEncoderDifferentialKpPwmPerTurn = 2000.0f;
constexpr float kDefaultEncoderDifferentialKdPwmPerTurnPerSecond = 2.0f;
constexpr float kDefaultEncoderDeadbandTurns = 0.001f;
constexpr int kDefaultEncoderMaxPwm = 35;
constexpr int kMaxTunableEncoderPwm = kMaxControlPwm;
constexpr float kDefaultDifferentialTargetRateTurnsPerSecond = 0.10f;
constexpr float kDefaultMaximumDifferentialOffsetTurns = 0.25f;
constexpr float kDefaultOuterKpTurnsPerGf = 0.0005f;
constexpr float kDefaultOuterKiTurnsPerGfSecond = 0.0001f;
constexpr float kDefaultOuterOffsetRateTurnsPerSecond = 0.02f;
constexpr float kDefaultEncoderForceLimitGf = 300.0f;
constexpr float kEncoderVelocityFilterAlpha = 0.20f;
constexpr float kEncoderRunawayErrorTurns = 0.50f;
constexpr float kEncoderStallErrorTurns = 0.01f;
constexpr int kEncoderStallMinimumPwm = 8;
constexpr uint32_t kEncoderStallTimeoutMs = 500;

constexpr int kMotorAPullOutputSign = -1;
constexpr int kMotorBPullOutputSign = 1;
constexpr float kLoadCellAPullSenseSign = 1.0f;
constexpr float kLoadCellBPullSenseSign = 1.0f;

constexpr float kZeroForce = 0.0f;
constexpr float kDefaultRequestedForce = kZeroForce;
constexpr float kDefaultForceLimit = 250.0f;
constexpr float kMaxJogForceCutoffGf = 1000.0f;
constexpr float kDefaultMinimumTautForce = 20.0f;
constexpr float kDefaultTargetRampGfPerSecond = 25.0f;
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

// State-space mode deliberately has no guessed plant or gain defaults. The
// dashboard must send a complete model and both gain rows before Start can
// arm the controller. This keeps an incomplete experimental LQI setup from
// becoming a motor command.
constexpr float kDefaultStateObserverBandwidthPerSecond = 10.0f;
constexpr float kDefaultStateSlackForceGf = 5.0f;
constexpr float kDefaultStateRecoverForceGf = 15.0f;
constexpr float kDefaultStateRetensionGainPerGf = 0.02f;
constexpr float kDefaultStateIntegralLimitNewtonSeconds = 1.0f;
constexpr float kDefaultStateForceRateFilterAlpha = 0.15f;
constexpr float kDefaultStateEncoderVelocityFilterAlpha = 0.20f;
constexpr float kDefaultStatePwmSlewPerSecond = 80.0f;
constexpr int kDefaultStateMaximumPwm = 25;
// State-space tuning may use the full 8-bit motor-driver range. Do not reuse
// the conservative 40-PWM ceiling from the legacy force-controller tests.
constexpr int kMaximumStatePwm = kMaxControlPwm;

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
  kEncoderInner,
  kEncoderForceCascade,
  kStateSpaceForce,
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
  kSaturatedProportional,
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

struct EncoderControllerTuning {
  float countsPerTurnA = kEncoderCountsPerTurnA;
  float countsPerTurnB = kEncoderCountsPerTurnB;
  int countSignA = kEncoderAPullCountSign;
  int countSignB = kEncoderBPullCountSign;
  float commonKp = kDefaultEncoderCommonKpPwmPerTurn;
  float commonKd = kDefaultEncoderCommonKdPwmPerTurnPerSecond;
  float differentialKp = kDefaultEncoderDifferentialKpPwmPerTurn;
  float differentialKd = kDefaultEncoderDifferentialKdPwmPerTurnPerSecond;
  float deadbandTurns = kDefaultEncoderDeadbandTurns;
  int maxPwm = kDefaultEncoderMaxPwm;
  float differentialTargetRate = kDefaultDifferentialTargetRateTurnsPerSecond;
  float maximumDifferentialOffset = kDefaultMaximumDifferentialOffsetTurns;
  float outerKp = kDefaultOuterKpTurnsPerGf;
  float outerKi = kDefaultOuterKiTurnsPerGfSecond;
  float outerOffsetRate = kDefaultOuterOffsetRateTurnsPerSecond;
  int outerDirection = 1;
};

struct EncoderControllerState {
  int32_t countA = 0;
  int32_t countB = 0;
  float turnsA = 0.0f;
  float turnsB = 0.0f;
  float commonTurns = 0.0f;
  float differentialTurns = 0.0f;
  float velocityA = 0.0f;
  float velocityB = 0.0f;
  float commonVelocity = 0.0f;
  float differentialVelocity = 0.0f;
  float commonTarget = 0.0f;
  float baseDifferentialTarget = 0.0f;
  float commandedDifferentialOffset = 0.0f;
  float desiredOuterDifferentialOffset = 0.0f;
  float outerDifferentialOffset = 0.0f;
  float differentialTarget = 0.0f;
  float commonError = 0.0f;
  float differentialError = 0.0f;
  float commonControlPwm = 0.0f;
  float differentialControlPwm = 0.0f;
  float forceDifference = 0.0f;
  float forceError = 0.0f;
  float forceIntegral = 0.0f;
  int commandPullPwmA = 0;
  int commandPullPwmB = 0;
  uint32_t consumedForceSampleA = 0;
  uint32_t consumedForceSampleB = 0;
  uint32_t lastOuterUpdateMs = 0;
  uint32_t lastUpdateMs = 0;
  uint32_t lastMotionMsA = 0;
  uint32_t lastMotionMsB = 0;
  bool initialized = false;
};

struct StateSpaceControllerConfig {
  // Plant parameters use SI units: N/m, m, kg*m^2, N*m per normalized
  // command, N*m*s/rad, kg, and N*s/m respectively.
  float springStiffness[2] = {0.0f, 0.0f};
  float winchRadius = 0.0f;
  float motorInertia[2] = {0.0f, 0.0f};
  float motorTorquePerCommand[2] = {0.0f, 0.0f};
  float motorDamping[2] = {0.0f, 0.0f};
  float bodyMass = 0.0f;
  float bodyDamping = 0.0f;
  float observerBandwidth = kDefaultStateObserverBandwidthPerSecond;
  float stateGain[2][5] = {};
  float integralGain[2][2] = {};
  float slackForceGf = kDefaultStateSlackForceGf;
  float recoverForceGf = kDefaultStateRecoverForceGf;
  float retensionGainPerGf = kDefaultStateRetensionGainPerGf;
  float integralLimitNewtonSeconds = kDefaultStateIntegralLimitNewtonSeconds;
  float forceRateFilterAlpha = kDefaultStateForceRateFilterAlpha;
  float encoderVelocityFilterAlpha = kDefaultStateEncoderVelocityFilterAlpha;
  float pwmSlewPerSecond = kDefaultStatePwmSlewPerSecond;
  int maximumPwm = kDefaultStateMaximumPwm;
  bool modelConfigured = false;
  bool gainRowConfigured[2] = {false, false};
  bool integralGainConfigured = false;
};

struct StateSpaceControllerState {
  float omegaRadPerSecond[2] = {0.0f, 0.0f};
  float previousTurns[2] = {0.0f, 0.0f};
  float previousForceNewton[2] = {0.0f, 0.0f};
  float filteredForceRateNewtonPerSecond[2] = {0.0f, 0.0f};
  float estimatedBodyVelocity = 0.0f;
  float integralErrorNewtonSeconds[2] = {0.0f, 0.0f};
  float feedforwardCommand[2] = {0.0f, 0.0f};
  float feedbackCommand[2] = {0.0f, 0.0f};
  float integralCommand[2] = {0.0f, 0.0f};
  float normalizedCommand[2] = {0.0f, 0.0f};
  float slewedPullPwm[2] = {0.0f, 0.0f};
  int commandPullPwm[2] = {0, 0};
  uint32_t consumedSampleCountA = 0;
  uint32_t consumedSampleCountB = 0;
  uint32_t lastUpdateMs = 0;
  bool slack[2] = {false, false};
  bool initialized = false;
};

MotorDriver motorA(kMotorAPwmPin, kMotorADirPin, kMotorAPwmChannel);
MotorDriver motorB(kMotorBPwmPin, kMotorBDirPin, kMotorBPwmChannel);
TwoWire loadCellWireB(1);
LoadCellSensor loadCellA(Wire, kLoadCellASdaPin, kLoadCellASclPin);
LoadCellSensor loadCellB(loadCellWireB, kLoadCellBSdaPin, kLoadCellBSclPin);
QuadratureEncoder encoderA(kEncoderAChannelAPin, kEncoderAChannelBPin);
QuadratureEncoder encoderB(kEncoderBChannelAPin, kEncoderBChannelBPin);

MotorSelection selection = MotorSelection::kMotorA;
RunMode runMode = RunMode::kManualPwm;
ForceController forceA;
ForceController forceB;
CoupledForceController coupledForce;
TensionCableController tensionA;
TensionCableController tensionB;
ForceControllerType forceControllerType = ForceControllerType::kCoupledPid;
ControllerTuning controllerTuning;
EncoderControllerTuning encoderTuning;
EncoderControllerState encoderControl;
StateSpaceControllerConfig stateSpaceConfig;
StateSpaceControllerState stateSpaceControl;
float requestedDifferentialOffsetTurns = 0.0f;
float requestedForceDifferenceGf = 0.0f;
float encoderForceLimitGf = kDefaultEncoderForceLimitGf;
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
    case RunMode::kStateSpaceForce:
      return "state";
    case RunMode::kEncoderForceCascade:
      return "encoder_force";
    case RunMode::kEncoderInner:
      return "encoder_inner";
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
  if (runMode == RunMode::kStateSpaceForce) {
    return 5;
  }
  if (runMode == RunMode::kEncoderForceCascade) {
    return 4;
  }
  if (runMode == RunMode::kEncoderInner) {
    return 3;
  }
  if (runMode == RunMode::kJogTest) {
    return 2;
  }
  return runMode == RunMode::kForceControl ? 1 : 0;
}

bool encoderControlMode() {
  return runMode == RunMode::kEncoderInner ||
         runMode == RunMode::kEncoderForceCascade;
}

bool encoderForceCascadeMode() {
  return runMode == RunMode::kEncoderForceCascade;
}

bool stateSpaceForceMode() {
  return runMode == RunMode::kStateSpaceForce;
}

bool forceFeedbackMode() {
  return runMode == RunMode::kForceControl || stateSpaceForceMode();
}

bool stateSpaceConfigurationValid() {
  return stateSpaceConfig.modelConfigured &&
         stateSpaceConfig.gainRowConfigured[0] &&
         stateSpaceConfig.gainRowConfigured[1] &&
         stateSpaceConfig.integralGainConfigured;
}

const char* jogAxisName() {
  return jogAxis == JogAxis::kDifferential ? "differential" : "common";
}

const char* forceControllerName() {
  switch (forceControllerType) {
    case ForceControllerType::kSaturatedProportional:
      return "saturated";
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
    case ForceControllerType::kSaturatedProportional:
      return 4;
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
  return max(controller.requestedForce, minimumTautForce);
}

void resetForceControllers() {
  resetForceController(forceA);
  resetForceController(forceB);
  resetCoupledForceController();
  resetTensionControllers();
}

void resetForceControllerDynamicsForLiveTuning() {
  // Keep requested/ramped targets, sample freshness, limit-release state, and
  // the current slewed motor commands. Only clear dynamic terms whose previous
  // gain/state would otherwise contaminate the newly applied tuning.
  forceA.integralPwm = 0.0f;
  forceB.integralPwm = 0.0f;
  forceA.filteredForceRateGfPerSecond = 0.0f;
  forceB.filteredForceRateGfPerSecond = 0.0f;
  forceA.dampingPwm = 0.0f;
  forceB.dampingPwm = 0.0f;
  forceA.previousMeasuredForce = 0.0f;
  forceB.previousMeasuredForce = 0.0f;
  forceA.lastErrorForce = 0.0f;
  forceB.lastErrorForce = 0.0f;
  forceA.lastDtS = 0.0f;
  forceB.lastDtS = 0.0f;
  forceA.measurementInitialized = false;
  forceB.measurementInitialized = false;
  resetCoupledForceController();
  resetTensionControllers();
}

void resetEncoderController() {
  encoderControl = EncoderControllerState{};
}

void resetStateSpaceController() {
  stateSpaceControl = StateSpaceControllerState{};
}

float encoderTurns(int32_t count, float countsPerTurn, int countSign) {
  return countsPerTurn > 0.0f
             ? static_cast<float>(countSign) * static_cast<float>(count) / countsPerTurn
             : 0.0f;
}

bool encoderConfigurationValid() {
  return encoderTuning.countsPerTurnA >= 1.0f &&
         encoderTuning.countsPerTurnB >= 1.0f;
}

void readEncoderCoordinates() {
  encoderControl.countA = encoderA.count();
  encoderControl.countB = encoderB.count();
  encoderControl.turnsA = encoderTurns(encoderControl.countA,
                                       encoderTuning.countsPerTurnA,
                                       encoderTuning.countSignA);
  encoderControl.turnsB = encoderTurns(encoderControl.countB,
                                       encoderTuning.countsPerTurnB,
                                       encoderTuning.countSignB);
  encoderControl.commonTurns = 0.5f * (encoderControl.turnsA + encoderControl.turnsB);
  encoderControl.differentialTurns = 0.5f * (encoderControl.turnsA - encoderControl.turnsB);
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
  Serial.println(F("ESP32 two-motor dashboard + force and encoder differential control"));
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

  Serial.print(F("Encoder A channels GPIO"));
  Serial.print(kEncoderAChannelAPin);
  Serial.print(F(" / GPIO"));
  Serial.println(kEncoderAChannelBPin);

  Serial.print(F("Encoder B channels GPIO"));
  Serial.print(kEncoderBChannelAPin);
  Serial.print(F(" / GPIO"));
  Serial.println(kEncoderBChannelBPin);
}

void printConfig() {
  Serial.print(F("config:mode_id:3"));
  Serial.print(F("\tmax_pwm:"));
  Serial.print(kMaxTestPwm);
  Serial.print(F("\tdefault_pwm:"));
  Serial.print(kDefaultTestPwm);
  Serial.print(F("\tforce_target_cap_enabled:0"));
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
  Serial.print(F("\tencoder_A_channel_A_pin:"));
  Serial.print(kEncoderAChannelAPin);
  Serial.print(F("\tencoder_A_channel_B_pin:"));
  Serial.print(kEncoderAChannelBPin);
  Serial.print(F("\tencoder_B_channel_A_pin:"));
  Serial.print(kEncoderBChannelAPin);
  Serial.print(F("\tencoder_B_channel_B_pin:"));
  Serial.print(kEncoderBChannelBPin);
  Serial.print(F("\tencoder_counts_per_turn_A:"));
  Serial.print(encoderTuning.countsPerTurnA, 1);
  Serial.print(F("\tencoder_counts_per_turn_B:"));
  Serial.print(encoderTuning.countsPerTurnB, 1);
  Serial.print(F("\tencoder_count_sign_A:"));
  Serial.print(encoderTuning.countSignA);
  Serial.print(F("\tencoder_count_sign_B:"));
  Serial.print(encoderTuning.countSignB);
  Serial.print(F("\tencoder_common_kp:"));
  Serial.print(encoderTuning.commonKp, kConfigPrecision);
  Serial.print(F("\tencoder_common_kd:"));
  Serial.print(encoderTuning.commonKd, kConfigPrecision);
  Serial.print(F("\tencoder_differential_kp:"));
  Serial.print(encoderTuning.differentialKp, kConfigPrecision);
  Serial.print(F("\tencoder_differential_kd:"));
  Serial.print(encoderTuning.differentialKd, kConfigPrecision);
  Serial.print(F("\tencoder_deadband_turns:"));
  Serial.print(encoderTuning.deadbandTurns, 5);
  Serial.print(F("\tencoder_max_pwm:"));
  Serial.print(encoderTuning.maxPwm);
  Serial.print(F("\tencoder_pwm_limit:"));
  Serial.print(kMaxTunableEncoderPwm);
  Serial.print(F("\tencoder_target_rate_turns_s:"));
  Serial.print(encoderTuning.differentialTargetRate, kConfigPrecision);
  Serial.print(F("\tencoder_maximum_offset_turns:"));
  Serial.print(encoderTuning.maximumDifferentialOffset, kConfigPrecision);
  Serial.print(F("\tencoder_outer_kp_turns_per_gf:"));
  Serial.print(encoderTuning.outerKp, 6);
  Serial.print(F("\tencoder_outer_ki_turns_per_gf_s:"));
  Serial.print(encoderTuning.outerKi, 6);
  Serial.print(F("\tencoder_outer_rate_turns_s:"));
  Serial.print(encoderTuning.outerOffsetRate, kConfigPrecision);
  Serial.print(F("\tencoder_outer_direction:"));
  Serial.print(encoderTuning.outerDirection);
  Serial.print(F("\tencoder_force_limit_gf:"));
  Serial.print(encoderForceLimitGf, kConfigPrecision);
  Serial.print(F("\tstate_model_configured:"));
  Serial.print(stateSpaceConfig.modelConfigured ? 1 : 0);
  Serial.print(F("\tstate_gains_configured:"));
  Serial.print(stateSpaceConfigurationValid() ? 1 : 0);
  Serial.print(F("\tstate_k1_n_m:"));
  Serial.print(stateSpaceConfig.springStiffness[0], 6);
  Serial.print(F("\tstate_k2_n_m:"));
  Serial.print(stateSpaceConfig.springStiffness[1], 6);
  Serial.print(F("\tstate_radius_m:"));
  Serial.print(stateSpaceConfig.winchRadius, 6);
  Serial.print(F("\tstate_j1_kg_m2:"));
  Serial.print(stateSpaceConfig.motorInertia[0], 8);
  Serial.print(F("\tstate_j2_kg_m2:"));
  Serial.print(stateSpaceConfig.motorInertia[1], 8);
  Serial.print(F("\tstate_kt1_nm_cmd:"));
  Serial.print(stateSpaceConfig.motorTorquePerCommand[0], 6);
  Serial.print(F("\tstate_kt2_nm_cmd:"));
  Serial.print(stateSpaceConfig.motorTorquePerCommand[1], 6);
  Serial.print(F("\tstate_b1_nms_rad:"));
  Serial.print(stateSpaceConfig.motorDamping[0], 8);
  Serial.print(F("\tstate_b2_nms_rad:"));
  Serial.print(stateSpaceConfig.motorDamping[1], 8);
  Serial.print(F("\tstate_mass_kg:"));
  Serial.print(stateSpaceConfig.bodyMass, 6);
  Serial.print(F("\tstate_bx_ns_m:"));
  Serial.print(stateSpaceConfig.bodyDamping, 6);
  Serial.print(F("\tstate_observer_bandwidth_s:"));
  Serial.print(stateSpaceConfig.observerBandwidth, 6);
  for (uint8_t motor = 0; motor < 2; ++motor) {
    for (uint8_t stateIndex = 0; stateIndex < 5; ++stateIndex) {
      Serial.print(F("\tstate_kx"));
      Serial.print(motor + 1);
      Serial.print(stateIndex + 1);
      Serial.print(F(":"));
      Serial.print(stateSpaceConfig.stateGain[motor][stateIndex], 8);
    }
  }
  for (uint8_t motor = 0; motor < 2; ++motor) {
    for (uint8_t integralIndex = 0; integralIndex < 2; ++integralIndex) {
      Serial.print(F("\tstate_ki"));
      Serial.print(motor + 1);
      Serial.print(integralIndex + 1);
      Serial.print(F(":"));
      Serial.print(stateSpaceConfig.integralGain[motor][integralIndex], 8);
    }
  }
  Serial.print(F("\tstate_slack_gf:"));
  Serial.print(stateSpaceConfig.slackForceGf, kConfigPrecision);
  Serial.print(F("\tstate_recover_gf:"));
  Serial.print(stateSpaceConfig.recoverForceGf, kConfigPrecision);
  Serial.print(F("\tstate_retension_gain_per_gf:"));
  Serial.print(stateSpaceConfig.retensionGainPerGf, 6);
  Serial.print(F("\tstate_integral_limit_ns:"));
  Serial.print(stateSpaceConfig.integralLimitNewtonSeconds, 6);
  Serial.print(F("\tstate_force_filter_alpha:"));
  Serial.print(stateSpaceConfig.forceRateFilterAlpha, 6);
  Serial.print(F("\tstate_velocity_filter_alpha:"));
  Serial.print(stateSpaceConfig.encoderVelocityFilterAlpha, 6);
  Serial.print(F("\tstate_pwm_slew_per_s:"));
  Serial.print(stateSpaceConfig.pwmSlewPerSecond, 3);
  Serial.print(F("\tstate_max_pwm:"));
  Serial.print(stateSpaceConfig.maximumPwm);
  Serial.print(F("\tstate_pwm_limit:"));
  Serial.print(kMaximumStatePwm);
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
  Serial.println(F("  mode state     use model-based state-feedback LQI force mode"));
  Serial.println(F("  mode encoder   hold total length; manual differential offset"));
  Serial.println(F("  mode cascade   encoder inner loop + load-cell force-difference outer loop"));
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
  Serial.println(F("    TYPE saturated: A/B Kp; smooth outside BAND, capped at PULL/RELEASE"));
  Serial.println(F("    TYPE tension: A/B PI; PULL=A breakaway PWM, RELEASE=B breakaway PWM"));
  Serial.println(F("  encoder_config CPR_A CPR_B SIGN_A SIGN_B"));
  Serial.println(F("  encoder_inner KPC KDC KPD KDD BAND MAXPWM RATE MAXOFFSET"));
  Serial.println(F("  encoder_outer KP KI RATE DIRECTION"));
  Serial.println(F("  encoder_diff TURNS   differential offset from the captured start"));
  Serial.println(F("  encoder_force GF     target force difference F_A-F_B"));
  Serial.println(F("  encoder_limit GF     cascaded-mode cutoff for either load cell"));
  Serial.println(F("  state_model K1 K2 R J1 J2 KT1 KT2 B1 B2 M BX OBS_BW"));
  Serial.println(F("  state_kx ROW KF1 KF2 KW1 KW2 KV"));
  Serial.println(F("  state_ki KI11 KI12 KI21 KI22"));
  Serial.println(F("  state_slack FSLACK FRECOVER KRET INT_LIMIT MAXPWM"));
  Serial.println(F("  state_dynamics FORCE_ALPHA VELOCITY_ALPHA PWM_PER_SECOND"));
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
  resetEncoderController();
  resetStateSpaceController();
  stopMotorDrivers();

  Serial.print(F("Motors stopped: "));
  Serial.println(reason);
}

void startOutputs() {
  if ((forceFeedbackMode() || encoderForceCascadeMode()) &&
      (!loadCellCalibrationIsSaved('A') || !loadCellCalibrationIsSaved('B'))) {
    stopOutputs(F("saved signed gf calibration required for both load cells"));
    return;
  }

  if (encoderForceCascadeMode() && (!latestSampleA.valid || !latestSampleB.valid)) {
    stopOutputs(F("both load cells must be valid for cascaded encoder-force control"));
    return;
  }

  if (encoderControlMode() && !encoderConfigurationValid()) {
    stopOutputs(F("set x4 encoder counts-per-turn for A and B before starting"));
    return;
  }

  if (stateSpaceForceMode() && !stateSpaceConfigurationValid()) {
    stopOutputs(F("state-space model and Kx/Ki gains must be applied before starting"));
    return;
  }

  if (stateSpaceForceMode() && (!latestSampleA.valid || !latestSampleB.valid)) {
    stopOutputs(F("both load cells must be valid for state-space force control"));
    return;
  }

  if (stateSpaceForceMode() && !encoderConfigurationValid()) {
    stopOutputs(F("set x4 encoder counts-per-turn for A and B before state-space start"));
    return;
  }

  const uint32_t nowMs = millis();
  resetForceControllers();
  resetEncoderController();
  resetStateSpaceController();
  if (forceFeedbackMode() || encoderForceCascadeMode()) {
    forceA.lastFreshUpdateMs = nowMs;
    forceB.lastFreshUpdateMs = nowMs;
  }
  if (encoderControlMode()) {
    readEncoderCoordinates();
    encoderControl.commonTarget = encoderControl.commonTurns;
    encoderControl.baseDifferentialTarget = encoderControl.differentialTurns;
    encoderControl.differentialTarget = encoderControl.differentialTurns;
    encoderControl.lastUpdateMs = nowMs;
    encoderControl.lastMotionMsA = nowMs;
    encoderControl.lastMotionMsB = nowMs;
    encoderControl.initialized = true;
  }
  if (stateSpaceForceMode()) {
    readEncoderCoordinates();
    stateSpaceControl.previousTurns[0] = encoderControl.turnsA;
    stateSpaceControl.previousTurns[1] = encoderControl.turnsB;
    stateSpaceControl.previousForceNewton[0] = pullForceA(latestSampleA) * kGramForceToNewton;
    stateSpaceControl.previousForceNewton[1] = pullForceB(latestSampleB) * kGramForceToNewton;
    stateSpaceControl.consumedSampleCountA = latestSampleA.sampleCount;
    stateSpaceControl.consumedSampleCountB = latestSampleB.sampleCount;
    stateSpaceControl.lastUpdateMs = nowMs;
    stateSpaceControl.initialized = true;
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
  Serial.print(forceControllerName());
  if (encoderControlMode()) {
    Serial.print(F(" common_turns="));
    Serial.print(encoderControl.commonTarget, 5);
    Serial.print(F(" differential_turns="));
    Serial.print(encoderControl.baseDifferentialTarget, 5);
  }
  if (stateSpaceForceMode()) {
    Serial.print(F(" state_model=ready max_pwm="));
    Serial.print(stateSpaceConfig.maximumPwm);
  }
  Serial.println();
}

void setRunMode(RunMode nextMode) {
  if (runMode != nextMode) {
    outputEnabled = false;
    resetJogTest();
    resetForceControllers();
    resetEncoderController();
    resetStateSpaceController();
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

void setCommandPwm(int pwm) {
  setRunMode(RunMode::kManualPwm);
  commandPwm = clampManualPwm(pwm);

  Serial.print(F("Manual pull PWM command = "));
  Serial.println(commandPwm);
}

void setForceTargets(float targetA, float targetB) {
  forceA.requestedForce = targetA;
  forceB.requestedForce = targetB;

  Serial.print(F("Requested force A = "));
  Serial.print(forceA.requestedForce, 3);
  Serial.print(F(" B = "));
  Serial.println(forceB.requestedForce, 3);
}

void setMinimumTautForce(float force) {
  minimumTautForce = max(force, kZeroForce);

  Serial.print(F("Minimum taut force = "));
  Serial.println(minimumTautForce, 3);
}

void setTargetRamp(float gfPerSecond) {
  targetRampGfPerSecond = max(gfPerSecond, 0.0f);

  Serial.print(F("Force target ramp = "));
  Serial.print(targetRampGfPerSecond, 3);
  Serial.println(F(" gf/s"));
}

void setForceLimits(float limitA, float limitB) {
  forceA.limitForce = clampForceLimit(limitA);
  forceB.limitForce = clampForceLimit(limitB);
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

  forceA.limitForce = constrain(absFloat(limitA), 1.0f, kMaxJogForceCutoffGf);
  forceB.limitForce = constrain(absFloat(limitB), 1.0f, kMaxJogForceCutoffGf);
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

  return isfinite(first) && isfinite(second);
}

bool parseNonnegativeFiniteFloat(const char* text, float& value) {
  char* end = nullptr;
  value = strtof(text, &end);
  return end != text && *end == '\0' && isfinite(value) && value >= 0.0f;
}

bool parseNonnegativeInteger(const char* text, long& value) {
  char* end = nullptr;
  value = strtol(text, &end, 10);
  return end != text && *end == '\0' && value >= 0;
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

  if (strcmp(value, "state") == 0 || strcmp(value, "state_space") == 0 ||
      strcmp(value, "lqi") == 0) {
    setRunMode(RunMode::kStateSpaceForce);
    return;
  }

  if (strcmp(value, "encoder") == 0 || strcmp(value, "encoder_inner") == 0 ||
      strcmp(value, "inner") == 0) {
    setRunMode(RunMode::kEncoderInner);
    return;
  }

  if (strcmp(value, "cascade") == 0 || strcmp(value, "encoder_force") == 0 ||
      strcmp(value, "full") == 0) {
    setRunMode(RunMode::kEncoderForceCascade);
    return;
  }

  Serial.println(F("Unknown mode. Use pwm, force, state, encoder, or cascade."));
}

bool parseFiniteFloatTokens(char* values, float* parsed, uint8_t count) {
  for (uint8_t index = 0; index < count; ++index) {
    char* token = strtok(index == 0 ? values : nullptr, " \t");
    if (!token) {
      return false;
    }
    char* end = nullptr;
    parsed[index] = strtof(token, &end);
    if (end == token || *end != '\0' || !isfinite(parsed[index])) {
      return false;
    }
  }
  return strtok(nullptr, " \t") == nullptr;
}

void stopForStateSettingsChange(const __FlashStringHelper* reason) {
  if (outputEnabled) {
    stopOutputs(reason);
  } else {
    resetStateSpaceController();
  }
}

void setStateModelFromCommand(char* values) {
  float parsed[12] = {};
  if (!parseFiniteFloatTokens(values, parsed, 12)) {
    Serial.println(F("Use: state_model K1 K2 R J1 J2 KT1 KT2 B1 B2 M BX OBS_BW"));
    return;
  }
  if (parsed[0] <= 0.0f || parsed[1] <= 0.0f || parsed[2] <= 0.0f ||
      parsed[3] <= 0.0f || parsed[4] <= 0.0f || parsed[5] <= 0.0f ||
      parsed[6] <= 0.0f || parsed[7] < 0.0f || parsed[8] < 0.0f ||
      parsed[9] <= 0.0f || parsed[10] < 0.0f || parsed[11] < 0.0f) {
    Serial.println(F("State model rejected: K, R, J, KT, and M must be positive; damping and observer bandwidth must be nonnegative."));
    return;
  }

  stopForStateSettingsChange(F("state-space model changed"));
  stateSpaceConfig.springStiffness[0] = parsed[0];
  stateSpaceConfig.springStiffness[1] = parsed[1];
  stateSpaceConfig.winchRadius = parsed[2];
  stateSpaceConfig.motorInertia[0] = parsed[3];
  stateSpaceConfig.motorInertia[1] = parsed[4];
  stateSpaceConfig.motorTorquePerCommand[0] = parsed[5];
  stateSpaceConfig.motorTorquePerCommand[1] = parsed[6];
  stateSpaceConfig.motorDamping[0] = parsed[7];
  stateSpaceConfig.motorDamping[1] = parsed[8];
  stateSpaceConfig.bodyMass = parsed[9];
  stateSpaceConfig.bodyDamping = parsed[10];
  stateSpaceConfig.observerBandwidth = parsed[11];
  stateSpaceConfig.modelConfigured = true;
  Serial.println(F("state_model_status:1"));
}

void setStateGainRowFromCommand(char* values) {
  float parsed[6] = {};
  if (!parseFiniteFloatTokens(values, parsed, 6)) {
    Serial.println(F("Use: state_kx ROW KF1 KF2 KW1 KW2 KV"));
    return;
  }
  const int row = static_cast<int>(roundf(parsed[0]));
  if ((row != 1 && row != 2) || absFloat(parsed[0] - row) > 0.001f) {
    Serial.println(F("State Kx rejected: ROW must be 1 or 2."));
    return;
  }

  stopForStateSettingsChange(F("state-space Kx changed"));
  for (uint8_t stateIndex = 0; stateIndex < 5; ++stateIndex) {
    stateSpaceConfig.stateGain[row - 1][stateIndex] = parsed[stateIndex + 1];
  }
  stateSpaceConfig.gainRowConfigured[row - 1] = true;
  Serial.print(F("state_kx_status:1\trow:"));
  Serial.println(row);
}

void setStateIntegralGainFromCommand(char* values) {
  float parsed[4] = {};
  if (!parseFiniteFloatTokens(values, parsed, 4)) {
    Serial.println(F("Use: state_ki KI11 KI12 KI21 KI22"));
    return;
  }

  stopForStateSettingsChange(F("state-space Ki changed"));
  stateSpaceConfig.integralGain[0][0] = parsed[0];
  stateSpaceConfig.integralGain[0][1] = parsed[1];
  stateSpaceConfig.integralGain[1][0] = parsed[2];
  stateSpaceConfig.integralGain[1][1] = parsed[3];
  stateSpaceConfig.integralGainConfigured = true;
  Serial.println(F("state_ki_status:1"));
}

void setStateSlackFromCommand(char* values) {
  float parsed[5] = {};
  if (!parseFiniteFloatTokens(values, parsed, 5)) {
    Serial.println(F("Use: state_slack FSLACK FRECOVER KRET INT_LIMIT MAXPWM"));
    return;
  }
  const int maximumPwm = static_cast<int>(roundf(parsed[4]));
  if (parsed[0] < 0.0f || parsed[1] <= parsed[0] || parsed[2] < 0.0f ||
      parsed[3] < 0.0f || maximumPwm < 1 || maximumPwm > kMaximumStatePwm ||
      absFloat(parsed[4] - maximumPwm) > 0.001f) {
    Serial.println(F("State slack settings rejected: require 0 <= slack < recover, nonnegative Kret/integral limit, and valid integer max PWM."));
    return;
  }

  stopForStateSettingsChange(F("state-space slack settings changed"));
  stateSpaceConfig.slackForceGf = parsed[0];
  stateSpaceConfig.recoverForceGf = parsed[1];
  stateSpaceConfig.retensionGainPerGf = parsed[2];
  stateSpaceConfig.integralLimitNewtonSeconds = parsed[3];
  stateSpaceConfig.maximumPwm = maximumPwm;
  Serial.println(F("state_slack_status:1"));
}

void setStateDynamicsFromCommand(char* values) {
  float parsed[3] = {};
  if (!parseFiniteFloatTokens(values, parsed, 3)) {
    Serial.println(F("Use: state_dynamics FORCE_ALPHA VELOCITY_ALPHA PWM_PER_SECOND"));
    return;
  }
  if (parsed[0] < 0.0f || parsed[0] > 1.0f ||
      parsed[1] < 0.0f || parsed[1] > 1.0f ||
      parsed[2] <= 0.0f || parsed[2] > 10000.0f) {
    Serial.println(F("State dynamics rejected: filter alphas must be in [0,1] and PWM slew must be in (0,10000]."));
    return;
  }

  stopForStateSettingsChange(F("state-space dynamic settings changed"));
  stateSpaceConfig.forceRateFilterAlpha = parsed[0];
  stateSpaceConfig.encoderVelocityFilterAlpha = parsed[1];
  stateSpaceConfig.pwmSlewPerSecond = parsed[2];
  Serial.println(F("state_dynamics_status:1"));
}

void stopForEncoderSettingsChange(const __FlashStringHelper* reason) {
  if (outputEnabled) {
    stopOutputs(reason);
  } else {
    resetEncoderController();
  }
}

void setEncoderConfigFromCommand(char* values) {
  char* tokens[4] = {};
  for (uint8_t index = 0; index < 4; ++index) {
    tokens[index] = strtok(index == 0 ? values : nullptr, " \t");
    if (!tokens[index]) {
      Serial.println(F("Use: encoder_config CPR_A CPR_B SIGN_A SIGN_B"));
      return;
    }
  }

  const float countsPerTurnA = strtof(tokens[0], nullptr);
  const float countsPerTurnB = strtof(tokens[1], nullptr);
  if (!isfinite(countsPerTurnA) || countsPerTurnA < 1.0f ||
      !isfinite(countsPerTurnB) || countsPerTurnB < 1.0f) {
    Serial.println(F("Encoder config rejected: x4 counts per winch turn must be at least 1."));
    return;
  }

  stopForEncoderSettingsChange(F("encoder configuration changed"));
  encoderTuning.countsPerTurnA = countsPerTurnA;
  encoderTuning.countsPerTurnB = countsPerTurnB;
  encoderTuning.countSignA = atoi(tokens[2]) < 0 ? -1 : 1;
  encoderTuning.countSignB = atoi(tokens[3]) < 0 ? -1 : 1;
  printConfig();
}

void setEncoderInnerFromCommand(char* values) {
  char* tokens[8] = {};
  for (uint8_t index = 0; index < 8; ++index) {
    tokens[index] = strtok(index == 0 ? values : nullptr, " \t");
    if (!tokens[index]) {
      Serial.println(F("Use: encoder_inner KPC KDC KPD KDD BAND MAXPWM RATE MAXOFFSET"));
      return;
    }
  }

  float commonKp = 0.0f;
  float commonKd = 0.0f;
  float differentialKp = 0.0f;
  float differentialKd = 0.0f;
  float deadbandTurns = 0.0f;
  float differentialTargetRate = 0.0f;
  float maximumDifferentialOffset = 0.0f;
  long maxPwm = 0;
  if (!parseNonnegativeFiniteFloat(tokens[0], commonKp) ||
      !parseNonnegativeFiniteFloat(tokens[1], commonKd) ||
      !parseNonnegativeFiniteFloat(tokens[2], differentialKp) ||
      !parseNonnegativeFiniteFloat(tokens[3], differentialKd) ||
      !parseNonnegativeFiniteFloat(tokens[4], deadbandTurns) ||
      !parseNonnegativeInteger(tokens[5], maxPwm) ||
      !parseNonnegativeFiniteFloat(tokens[6], differentialTargetRate) ||
      !parseNonnegativeFiniteFloat(tokens[7], maximumDifferentialOffset)) {
    Serial.println(F("Encoder tuning rejected: values must be finite and nonnegative."));
    return;
  }

  stopForEncoderSettingsChange(F("encoder inner-loop tuning changed"));
  encoderTuning.commonKp = commonKp;
  encoderTuning.commonKd = commonKd;
  encoderTuning.differentialKp = differentialKp;
  encoderTuning.differentialKd = differentialKd;
  encoderTuning.deadbandTurns = deadbandTurns;
  encoderTuning.maxPwm = static_cast<int>(min(maxPwm,
                                              static_cast<long>(kMaxTunableEncoderPwm)));
  encoderTuning.differentialTargetRate = differentialTargetRate;
  encoderTuning.maximumDifferentialOffset = maximumDifferentialOffset;
  requestedDifferentialOffsetTurns = constrain(requestedDifferentialOffsetTurns,
                                                -encoderTuning.maximumDifferentialOffset,
                                                encoderTuning.maximumDifferentialOffset);
  printConfig();
}

void setEncoderOuterFromCommand(char* values) {
  char* tokens[4] = {};
  for (uint8_t index = 0; index < 4; ++index) {
    tokens[index] = strtok(index == 0 ? values : nullptr, " \t");
    if (!tokens[index]) {
      Serial.println(F("Use: encoder_outer KP KI RATE DIRECTION"));
      return;
    }
  }

  float outerKp = 0.0f;
  float outerKi = 0.0f;
  float outerOffsetRate = 0.0f;
  if (!parseNonnegativeFiniteFloat(tokens[0], outerKp) ||
      !parseNonnegativeFiniteFloat(tokens[1], outerKi) ||
      !parseNonnegativeFiniteFloat(tokens[2], outerOffsetRate)) {
    Serial.println(F("Encoder outer tuning rejected: values must be finite and nonnegative."));
    return;
  }

  stopForEncoderSettingsChange(F("encoder outer-loop tuning changed"));
  encoderTuning.outerKp = outerKp;
  encoderTuning.outerKi = outerKi;
  encoderTuning.outerOffsetRate = outerOffsetRate;
  encoderTuning.outerDirection = atoi(tokens[3]) < 0 ? -1 : 1;
  printConfig();
}

void setRequestedDifferentialOffset(const char* value) {
  char* end = nullptr;
  const float parsed = strtof(value, &end);
  if (end == value || !isfinite(parsed)) {
    Serial.println(F("Could not parse encoder differential offset."));
    return;
  }
  requestedDifferentialOffsetTurns = constrain(parsed,
                                                -encoderTuning.maximumDifferentialOffset,
                                                encoderTuning.maximumDifferentialOffset);
  Serial.print(F("Encoder differential offset = "));
  Serial.println(requestedDifferentialOffsetTurns, 5);
}

void setRequestedForceDifference(const char* value) {
  char* end = nullptr;
  const float parsed = strtof(value, &end);
  if (end == value || !isfinite(parsed)) {
    Serial.println(F("Could not parse encoder force difference."));
    return;
  }
  requestedForceDifferenceGf = constrain(parsed, -encoderForceLimitGf, encoderForceLimitGf);
  Serial.print(F("Encoder outer target F_A-F_B = "));
  Serial.println(requestedForceDifferenceGf, 3);
}

void setEncoderForceLimit(const char* value) {
  char* end = nullptr;
  const float parsed = strtof(value, &end);
  if (end == value || !isfinite(parsed) || parsed < 0.0f) {
    Serial.println(F("Could not parse encoder force limit."));
    return;
  }
  encoderForceLimitGf = parsed;
  requestedForceDifferenceGf = constrain(requestedForceDifferenceGf,
                                         -encoderForceLimitGf,
                                         encoderForceLimitGf);
  Serial.print(F("Encoder cascaded force cutoff = "));
  Serial.println(encoderForceLimitGf, 3);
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
  } else if (strcmp(tokens[0], "saturated") == 0 || strcmp(tokens[0], "satp") == 0 ||
             strcmp(tokens[0], "proportional") == 0) {
    nextType = ForceControllerType::kSaturatedProportional;
  } else if (strcmp(tokens[0], "tension") == 0 || strcmp(tokens[0], "tensionpi") == 0) {
    nextType = ForceControllerType::kTensionPi;
  } else {
    Serial.println(F("Unknown controller. Use coupled, independent, bangbang, saturated, or tension."));
    return;
  }

  ControllerTuning next;
  float tuningValues[7] = {};
  for (uint8_t index = 0; index < 7; ++index) {
    if (!parseNonnegativeFiniteFloat(tokens[index + 1], tuningValues[index])) {
      Serial.println(F("Controller tuning rejected: gains and band must be finite and nonnegative."));
      return;
    }
  }

  long pwmValues[4] = {};
  for (uint8_t index = 0; index < 4; ++index) {
    if (!parseNonnegativeInteger(tokens[index + 8], pwmValues[index]) ||
        pwmValues[index] > kMaxTunableForcePwm) {
      Serial.print(F("Controller tuning rejected: PWM must be within the hardware range 0.."));
      Serial.println(kMaxTunableForcePwm);
      return;
    }
  }

  next.kp1 = tuningValues[0];
  next.ki1 = tuningValues[1];
  next.kd1 = tuningValues[2];
  next.kp2 = tuningValues[3];
  next.ki2 = tuningValues[4];
  next.kd2 = tuningValues[5];
  next.deadbandGf = tuningValues[6];
  next.maxPwm1 = static_cast<int>(pwmValues[0]);
  next.maxPwm2 = static_cast<int>(pwmValues[1]);
  next.bangPullPwm = static_cast<int>(pwmValues[2]);
  next.bangReleasePwm = static_cast<int>(pwmValues[3]);

  const bool appliedLive = outputEnabled && runMode == RunMode::kForceControl &&
                           nextType == forceControllerType;
  if (appliedLive) {
    resetForceControllerDynamicsForLiveTuning();
  } else if (outputEnabled) {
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
  Serial.print(controllerTuning.bangReleasePwm);
  Serial.print(F("\tlive:"));
  Serial.print(appliedLive ? 1 : 0);
  Serial.print(F("\tenabled:"));
  Serial.println(outputEnabled ? 1 : 0);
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

  if (strncmp(command, "state_model", 11) == 0) {
    setStateModelFromCommand(command + 11);
    return;
  }

  if (strncmp(command, "state_kx", 8) == 0) {
    setStateGainRowFromCommand(command + 8);
    return;
  }

  if (strncmp(command, "state_ki", 8) == 0) {
    setStateIntegralGainFromCommand(command + 8);
    return;
  }

  if (strncmp(command, "state_slack", 11) == 0) {
    setStateSlackFromCommand(command + 11);
    return;
  }

  if (strncmp(command, "state_dynamics", 14) == 0) {
    setStateDynamicsFromCommand(command + 14);
    return;
  }

  if (strncmp(command, "encoder_config", 14) == 0) {
    setEncoderConfigFromCommand(command + 14);
    return;
  }

  if (strncmp(command, "encoder_inner", 13) == 0) {
    setEncoderInnerFromCommand(command + 13);
    return;
  }

  if (strncmp(command, "encoder_outer", 13) == 0) {
    setEncoderOuterFromCommand(command + 13);
    return;
  }

  if (strncmp(command, "encoder_diff", 12) == 0) {
    setRequestedDifferentialOffset(command + 12);
    return;
  }

  if (strncmp(command, "encoder_force", 13) == 0) {
    setRequestedForceDifference(command + 13);
    return;
  }

  if (strncmp(command, "encoder_limit", 13) == 0) {
    setEncoderForceLimit(command + 13);
    return;
  }

  if (strncmp(command, "force", 5) == 0 || strncmp(command, "target", 6) == 0) {
    float targetA = 0.0f;
    float targetB = 0.0f;
    const char* values = command[0] == 'f' ? command + 5 : command + 6;
    if (parseFloatPair(values, targetA, targetB)) {
      if (!stateSpaceForceMode()) {
        setRunMode(RunMode::kForceControl);
      }
      setForceTargets(targetA, targetB);
    } else {
      Serial.println(F("Could not parse force targets."));
    }
    return;
  }

  if (strncmp(command, "taut", 4) == 0) {
    float force = 0.0f;
    if (parseNonnegativeFiniteFloat(command + 4, force)) {
      setMinimumTautForce(force);
    } else {
      Serial.println(F("Minimum taut force must be finite and nonnegative."));
    }
    return;
  }

  if (strncmp(command, "ramp", 4) == 0) {
    float gfPerSecond = 0.0f;
    if (parseNonnegativeFiniteFloat(command + 4, gfPerSecond)) {
      setTargetRamp(gfPerSecond);
    } else {
      Serial.println(F("Force target ramp must be finite and nonnegative."));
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
      // WebSocket clients send controller setup as a short ordered batch.
      // Drain every complete queued command in this loop so mode/start cannot
      // sit behind configuration lines and heartbeat traffic.
      continue;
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

int slewEncoderPwm(int currentPwm, int targetPwm, float dtS) {
  const int maximumStep = max(
      1,
      static_cast<int>(ceilf(kEncoderPwmSlewPerSecond * max(dtS, 0.0f))));
  return currentPwm + constrain(targetPwm - currentPwm, -maximumStep, maximumStep);
}

int slewTensionPwm(int currentPwm, int targetPwm) {
  // Build breakaway effort gradually, but shed it immediately once the cable
  // starts moving. If direction must reverse, remove drive now and let the
  // normal slew limiter build effort in the opposite direction next sample.
  if ((currentPwm > 0 && targetPwm <= 0) ||
      (currentPwm < 0 && targetPwm >= 0)) {
    return 0;
  }
  if ((currentPwm > 0 && targetPwm > 0 && targetPwm < currentPwm) ||
      (currentPwm < 0 && targetPwm < 0 && targetPwm > currentPwm)) {
    return targetPwm;
  }
  return slewPwm(currentPwm, targetPwm);
}

float moveTowards(float current, float target, float maximumStep) {
  if (target > current) {
    return min(target, current + maximumStep);
  }
  return max(target, current - maximumStep);
}

float errorOutsideDeadband(float error, float deadband) {
  return absFloat(error) <= deadband ? 0.0f : error;
}

int saturatedProportionalCommand(float error,
                                 float deadbandGf,
                                 float kpPwmPerGf,
                                 int pullLimitPwm,
                                 int releaseLimitPwm) {
  const float activeErrorMagnitude = max(0.0f, absFloat(error) - deadbandGf);
  if (activeErrorMagnitude <= 0.0f) {
    return 0;
  }

  const int outputLimitPwm = error > 0.0f ? pullLimitPwm : releaseLimitPwm;
  const int outputMagnitudePwm = static_cast<int>(roundf(constrain(
      kpPwmPerGf * activeErrorMagnitude,
      0.0f,
      static_cast<float>(outputLimitPwm))));
  return error > 0.0f ? outputMagnitudePwm : -outputMagnitudePwm;
}

void updateEncoderOuterLoop(const LoadCellSample& sampleA,
                            const LoadCellSample& sampleB,
                            float dtS,
                            uint32_t nowMs) {
  encoderControl.forceDifference = pullForceA(sampleA) - pullForceB(sampleB);
  encoderControl.forceError = requestedForceDifferenceGf - encoderControl.forceDifference;

  const bool haveNewPair =
      sampleA.sampleCount != encoderControl.consumedForceSampleA &&
      sampleB.sampleCount != encoderControl.consumedForceSampleB;
  if (haveNewPair && dtS > 0.0f) {
    encoderControl.consumedForceSampleA = sampleA.sampleCount;
    encoderControl.consumedForceSampleB = sampleB.sampleCount;
    const float forceDtS = encoderControl.lastOuterUpdateMs == 0
                               ? dtS
                               : constrain((nowMs - encoderControl.lastOuterUpdateMs) *
                                               kSecondsPerMillisecond,
                                           0.0001f,
                                           kMaxFreshSampleDtS);
    encoderControl.lastOuterUpdateMs = nowMs;
    const float activeError = errorOutsideDeadband(encoderControl.forceError, 1.0f);
    encoderControl.forceIntegral += activeError * forceDtS;
    if (encoderTuning.outerKi > 0.0f) {
      const float integralLimit = encoderTuning.maximumDifferentialOffset /
                                  encoderTuning.outerKi;
      encoderControl.forceIntegral = constrain(encoderControl.forceIntegral,
                                               -integralLimit,
                                               integralLimit);
    } else {
      encoderControl.forceIntegral = 0.0f;
    }
    const float unconstrainedOffset = static_cast<float>(encoderTuning.outerDirection) *
        (encoderTuning.outerKp * activeError +
         encoderTuning.outerKi * encoderControl.forceIntegral);
    encoderControl.desiredOuterDifferentialOffset = constrain(
        unconstrainedOffset,
        -encoderTuning.maximumDifferentialOffset,
        encoderTuning.maximumDifferentialOffset);
  }

  encoderControl.outerDifferentialOffset = moveTowards(
      encoderControl.outerDifferentialOffset,
      encoderControl.desiredOuterDifferentialOffset,
      encoderTuning.outerOffsetRate * dtS);
}

bool updateEncoderController(const LoadCellSample& sampleA,
                             const LoadCellSample& sampleB,
                             uint32_t nowMs) {
  if (!encoderControl.initialized) {
    stopOutputs(F("encoder controller not initialized"));
    return false;
  }

  const float dtS = constrain((nowMs - encoderControl.lastUpdateMs) *
                                  kSecondsPerMillisecond,
                              0.0001f,
                              kMaxFreshSampleDtS);
  encoderControl.lastUpdateMs = nowMs;
  const int32_t previousCountA = encoderControl.countA;
  const int32_t previousCountB = encoderControl.countB;
  const float previousTurnsA = encoderControl.turnsA;
  const float previousTurnsB = encoderControl.turnsB;
  readEncoderCoordinates();

  const float instantaneousVelocityA = (encoderControl.turnsA - previousTurnsA) / dtS;
  const float instantaneousVelocityB = (encoderControl.turnsB - previousTurnsB) / dtS;
  encoderControl.velocityA +=
      (instantaneousVelocityA - encoderControl.velocityA) * kEncoderVelocityFilterAlpha;
  encoderControl.velocityB +=
      (instantaneousVelocityB - encoderControl.velocityB) * kEncoderVelocityFilterAlpha;
  encoderControl.commonVelocity = 0.5f * (encoderControl.velocityA + encoderControl.velocityB);
  encoderControl.differentialVelocity = 0.5f * (encoderControl.velocityA - encoderControl.velocityB);

  if (encoderForceCascadeMode()) {
    updateEncoderOuterLoop(sampleA, sampleB, dtS, nowMs);
  } else {
    // Encoder-only operation deliberately has no load-cell dependency. The
    // main loop also pauses I2C sampling/reconnect work while this mode runs.
    encoderControl.forceDifference = 0.0f;
    encoderControl.forceError = 0.0f;
    encoderControl.forceIntegral = 0.0f;
    encoderControl.desiredOuterDifferentialOffset = 0.0f;
    encoderControl.outerDifferentialOffset = 0.0f;
  }

  const float desiredDifferentialOffset = constrain(
      requestedDifferentialOffsetTurns + encoderControl.outerDifferentialOffset,
      -encoderTuning.maximumDifferentialOffset,
      encoderTuning.maximumDifferentialOffset);
  encoderControl.commandedDifferentialOffset = moveTowards(
      encoderControl.commandedDifferentialOffset,
      desiredDifferentialOffset,
      encoderTuning.differentialTargetRate * dtS);
  encoderControl.differentialTarget = encoderControl.baseDifferentialTarget +
                                      encoderControl.commandedDifferentialOffset;
  encoderControl.commonError = encoderControl.commonTarget - encoderControl.commonTurns;
  encoderControl.differentialError = encoderControl.differentialTarget -
                                     encoderControl.differentialTurns;

  const float motorErrorA = encoderControl.commonError + encoderControl.differentialError;
  const float motorErrorB = encoderControl.commonError - encoderControl.differentialError;
  if (absFloat(motorErrorA) > kEncoderRunawayErrorTurns ||
      absFloat(motorErrorB) > kEncoderRunawayErrorTurns) {
    stopOutputs(F("encoder position error runaway"));
    return false;
  }

  const float commonError = errorOutsideDeadband(encoderControl.commonError,
                                                 encoderTuning.deadbandTurns);
  const float differentialError = errorOutsideDeadband(encoderControl.differentialError,
                                                       encoderTuning.deadbandTurns);
  encoderControl.commonControlPwm = constrain(
      encoderTuning.commonKp * commonError -
          encoderTuning.commonKd * encoderControl.commonVelocity,
      -static_cast<float>(encoderTuning.maxPwm),
      static_cast<float>(encoderTuning.maxPwm));
  encoderControl.differentialControlPwm = constrain(
      encoderTuning.differentialKp * differentialError -
          encoderTuning.differentialKd * encoderControl.differentialVelocity,
      -static_cast<float>(encoderTuning.maxPwm),
      static_cast<float>(encoderTuning.maxPwm));

  const int targetPwmA = constrain(
      static_cast<int>(lroundf(encoderControl.commonControlPwm +
                               encoderControl.differentialControlPwm)),
      -encoderTuning.maxPwm,
      encoderTuning.maxPwm);
  const int targetPwmB = constrain(
      static_cast<int>(lroundf(encoderControl.commonControlPwm -
                               encoderControl.differentialControlPwm)),
      -encoderTuning.maxPwm,
      encoderTuning.maxPwm);
  encoderControl.commandPullPwmA = slewEncoderPwm(
      encoderControl.commandPullPwmA, targetPwmA, dtS);
  encoderControl.commandPullPwmB = slewEncoderPwm(
      encoderControl.commandPullPwmB, targetPwmB, dtS);

  const bool stallEffortA = absFloat(motorErrorA) >= kEncoderStallErrorTurns &&
                            abs(encoderControl.commandPullPwmA) >= kEncoderStallMinimumPwm;
  const bool stallEffortB = absFloat(motorErrorB) >= kEncoderStallErrorTurns &&
                            abs(encoderControl.commandPullPwmB) >= kEncoderStallMinimumPwm;
  if (encoderControl.countA != previousCountA || !stallEffortA) {
    encoderControl.lastMotionMsA = nowMs;
  }
  if (encoderControl.countB != previousCountB || !stallEffortB) {
    encoderControl.lastMotionMsB = nowMs;
  }
  const bool stalledA = stallEffortA &&
                        nowMs - encoderControl.lastMotionMsA > kEncoderStallTimeoutMs;
  const bool stalledB = stallEffortB &&
                        nowMs - encoderControl.lastMotionMsB > kEncoderStallTimeoutMs;
  if (stalledA || stalledB) {
    stopOutputs(F("encoder stall or disconnected encoder"));
    return false;
  }

  applyMotorOutputs(kMotorAPullOutputSign * encoderControl.commandPullPwmA,
                    kMotorBPullOutputSign * encoderControl.commandPullPwmB);
  return true;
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
  } else if (forceControllerType == ForceControllerType::kSaturatedProportional) {
    forceA.integralPwm = 0.0f;
    forceB.integralPwm = 0.0f;
    forceA.dampingPwm = 0.0f;
    forceB.dampingPwm = 0.0f;
    coupledForce.commonIntegralPwm = 0.0f;
    coupledForce.differentialIntegralPwm = 0.0f;
    coupledForce.commonDampingPwm = 0.0f;
    coupledForce.differentialDampingPwm = 0.0f;
    targetPwmA = saturatedProportionalCommand(rawErrorA,
                                               band,
                                               controllerTuning.kp1,
                                               controllerTuning.bangPullPwm,
                                               controllerTuning.bangReleasePwm);
    targetPwmB = saturatedProportionalCommand(rawErrorB,
                                               band,
                                               controllerTuning.kp2,
                                               controllerTuning.bangPullPwm,
                                               controllerTuning.bangReleasePwm);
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
  const bool tensionPi = forceControllerType == ForceControllerType::kTensionPi;
  forceA.commandPullPwm = forceA.limitReleaseActive
                              ? -kMaxForceReleasePwm
                              : directBangBang ? targetPwmA
                              : tensionPi ? slewTensionPwm(forceA.commandPullPwm, targetPwmA)
                                          : slewPwm(forceA.commandPullPwm, targetPwmA);
  forceB.commandPullPwm = forceB.limitReleaseActive
                              ? -kMaxForceReleasePwm
                              : directBangBang ? targetPwmB
                              : tensionPi ? slewTensionPwm(forceB.commandPullPwm, targetPwmB)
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

void updateStateSpaceForceController(float measuredForceAGf,
                                     float measuredForceBGf,
                                     float dtS,
                                     uint32_t nowMs) {
  if (!stateSpaceControl.initialized || dtS <= 0.0f) {
    return;
  }

  const float desiredTargetAGf = desiredControlTargetForce(forceA);
  const float desiredTargetBGf = desiredControlTargetForce(forceB);
  if (!forceA.targetInitialized || !forceB.targetInitialized) {
    forceA.rampedTargetForce = constrain(measuredForceAGf, kZeroForce, forceA.limitForce);
    forceB.rampedTargetForce = constrain(measuredForceBGf, kZeroForce, forceB.limitForce);
    forceA.targetInitialized = true;
    forceB.targetInitialized = true;
  } else {
    const float maximumTargetStep = targetRampGfPerSecond * dtS;
    forceA.rampedTargetForce += constrain(desiredTargetAGf - forceA.rampedTargetForce,
                                          -maximumTargetStep,
                                          maximumTargetStep);
    forceB.rampedTargetForce += constrain(desiredTargetBGf - forceB.rampedTargetForce,
                                          -maximumTargetStep,
                                          maximumTargetStep);
  }

  readEncoderCoordinates();
  const float turns[2] = {encoderControl.turnsA, encoderControl.turnsB};
  for (uint8_t motor = 0; motor < 2; ++motor) {
    const float rawOmegaRadPerSecond =
        (turns[motor] - stateSpaceControl.previousTurns[motor]) * kTwoPi / dtS;
    stateSpaceControl.omegaRadPerSecond[motor] +=
        (rawOmegaRadPerSecond - stateSpaceControl.omegaRadPerSecond[motor]) *
        stateSpaceConfig.encoderVelocityFilterAlpha;
    stateSpaceControl.previousTurns[motor] = turns[motor];
  }

  const float forceNewton[2] = {
      measuredForceAGf * kGramForceToNewton,
      measuredForceBGf * kGramForceToNewton,
  };
  for (uint8_t motor = 0; motor < 2; ++motor) {
    const float rawForceRate =
        (forceNewton[motor] - stateSpaceControl.previousForceNewton[motor]) / dtS;
    stateSpaceControl.filteredForceRateNewtonPerSecond[motor] +=
        (rawForceRate - stateSpaceControl.filteredForceRateNewtonPerSecond[motor]) *
        stateSpaceConfig.forceRateFilterAlpha;
    stateSpaceControl.previousForceNewton[motor] = forceNewton[motor];
  }

  // Reduced-order observer: F1/F2 and omega1/omega2 are directly measured, so
  // only body velocity is hidden. The force kinematics provide two estimates
  // of v, while the body equation supplies the model prediction.
  const float velocityFromA =
      stateSpaceControl.filteredForceRateNewtonPerSecond[0] /
          stateSpaceConfig.springStiffness[0] -
      stateSpaceConfig.winchRadius * stateSpaceControl.omegaRadPerSecond[0];
  const float velocityFromB =
      stateSpaceConfig.winchRadius * stateSpaceControl.omegaRadPerSecond[1] -
      stateSpaceControl.filteredForceRateNewtonPerSecond[1] /
          stateSpaceConfig.springStiffness[1];
  const float measuredBodyVelocity = 0.5f * (velocityFromA + velocityFromB);
  const float bodyAcceleration =
      (forceNewton[1] - forceNewton[0] -
       stateSpaceConfig.bodyDamping * stateSpaceControl.estimatedBodyVelocity) /
          stateSpaceConfig.bodyMass +
      stateSpaceConfig.observerBandwidth *
          (measuredBodyVelocity - stateSpaceControl.estimatedBodyVelocity);
  stateSpaceControl.estimatedBodyVelocity += bodyAcceleration * dtS;
  if (!isfinite(measuredBodyVelocity) || !isfinite(bodyAcceleration) ||
      !isfinite(stateSpaceControl.estimatedBodyVelocity)) {
    stopOutputs(F("state-space observer became non-finite"));
    return;
  }

  const float targetNewton[2] = {
      forceA.rampedTargetForce * kGramForceToNewton,
      forceB.rampedTargetForce * kGramForceToNewton,
  };
  const float forceErrorNewton[2] = {
      targetNewton[0] - forceNewton[0],
      targetNewton[1] - forceNewton[1],
  };
  const float estimatedState[5] = {
      forceNewton[0],
      forceNewton[1],
      stateSpaceControl.omegaRadPerSecond[0],
      stateSpaceControl.omegaRadPerSecond[1],
      stateSpaceControl.estimatedBodyVelocity,
  };

  for (uint8_t motor = 0; motor < 2; ++motor) {
    if (stateSpaceControl.slack[motor]) {
      stateSpaceControl.slack[motor] =
          (motor == 0 ? measuredForceAGf : measuredForceBGf) <
          stateSpaceConfig.recoverForceGf;
    } else {
      stateSpaceControl.slack[motor] =
          (motor == 0 ? measuredForceAGf : measuredForceBGf) <=
          stateSpaceConfig.slackForceGf;
    }
    if (stateSpaceControl.slack[motor]) {
      stateSpaceControl.integralErrorNewtonSeconds[motor] = 0.0f;
    }
  }

  float candidateIntegral[2] = {
      stateSpaceControl.integralErrorNewtonSeconds[0],
      stateSpaceControl.integralErrorNewtonSeconds[1],
  };
  for (uint8_t integralIndex = 0; integralIndex < 2; ++integralIndex) {
    if (!stateSpaceControl.slack[integralIndex]) {
      candidateIntegral[integralIndex] = constrain(
          candidateIntegral[integralIndex] + forceErrorNewton[integralIndex] * dtS,
          -stateSpaceConfig.integralLimitNewtonSeconds,
          stateSpaceConfig.integralLimitNewtonSeconds);
    }
  }

  float rawCommand[2] = {};
  bool normalControllerSaturated = false;
  for (uint8_t motor = 0; motor < 2; ++motor) {
    stateSpaceControl.feedforwardCommand[motor] =
        stateSpaceConfig.winchRadius * targetNewton[motor] /
        stateSpaceConfig.motorTorquePerCommand[motor];
    stateSpaceControl.feedbackCommand[motor] = 0.0f;
    for (uint8_t stateIndex = 0; stateIndex < 5; ++stateIndex) {
      stateSpaceControl.feedbackCommand[motor] -=
          stateSpaceConfig.stateGain[motor][stateIndex] * estimatedState[stateIndex];
    }
    float candidateIntegralCommand = 0.0f;
    for (uint8_t integralIndex = 0; integralIndex < 2; ++integralIndex) {
      candidateIntegralCommand +=
          stateSpaceConfig.integralGain[motor][integralIndex] *
          candidateIntegral[integralIndex];
    }
    rawCommand[motor] = stateSpaceControl.feedforwardCommand[motor] +
                        stateSpaceControl.feedbackCommand[motor] +
                        candidateIntegralCommand;
    if (!isfinite(stateSpaceControl.feedforwardCommand[motor]) ||
        !isfinite(stateSpaceControl.feedbackCommand[motor]) ||
        !isfinite(candidateIntegralCommand) || !isfinite(rawCommand[motor])) {
      stopOutputs(F("state-space controller became non-finite"));
      return;
    }
    if (!stateSpaceControl.slack[motor] && absFloat(rawCommand[motor]) > 1.0f) {
      normalControllerSaturated = true;
    }
  }

  if (!normalControllerSaturated) {
    stateSpaceControl.integralErrorNewtonSeconds[0] = candidateIntegral[0];
    stateSpaceControl.integralErrorNewtonSeconds[1] = candidateIntegral[1];
  }

  for (uint8_t motor = 0; motor < 2; ++motor) {
    stateSpaceControl.integralCommand[motor] = 0.0f;
    for (uint8_t integralIndex = 0; integralIndex < 2; ++integralIndex) {
      stateSpaceControl.integralCommand[motor] +=
          stateSpaceConfig.integralGain[motor][integralIndex] *
          stateSpaceControl.integralErrorNewtonSeconds[integralIndex];
    }
    rawCommand[motor] = stateSpaceControl.feedforwardCommand[motor] +
                        stateSpaceControl.feedbackCommand[motor] +
                        stateSpaceControl.integralCommand[motor];
    if (stateSpaceControl.slack[motor]) {
      const float forceGf = motor == 0 ? measuredForceAGf : measuredForceBGf;
      rawCommand[motor] = constrain(
          stateSpaceConfig.retensionGainPerGf *
              (stateSpaceConfig.recoverForceGf - forceGf),
          0.0f,
          1.0f);
    }
    if (!isfinite(rawCommand[motor])) {
      stopOutputs(F("state-space command became non-finite"));
      return;
    }
    stateSpaceControl.normalizedCommand[motor] = constrain(rawCommand[motor], -1.0f, 1.0f);
  }

  updateLimitRelease(forceA, measuredForceAGf);
  updateLimitRelease(forceB, measuredForceBGf);
  const bool limitRelease[2] = {forceA.limitReleaseActive, forceB.limitReleaseActive};
  for (uint8_t motor = 0; motor < 2; ++motor) {
    const int targetPwm = limitRelease[motor]
                              ? -min(kMaxForceReleasePwm, stateSpaceConfig.maximumPwm)
                              : static_cast<int>(roundf(
                                    stateSpaceControl.normalizedCommand[motor] *
                                    stateSpaceConfig.maximumPwm));
    if (limitRelease[motor]) {
      stateSpaceControl.slewedPullPwm[motor] = targetPwm;
    } else {
      stateSpaceControl.slewedPullPwm[motor] = moveTowards(
          stateSpaceControl.slewedPullPwm[motor],
          static_cast<float>(targetPwm),
          stateSpaceConfig.pwmSlewPerSecond * dtS);
    }
    stateSpaceControl.commandPullPwm[motor] =
        static_cast<int>(roundf(stateSpaceControl.slewedPullPwm[motor]));
  }

  forceA.commandPullPwm = stateSpaceControl.commandPullPwm[0];
  forceB.commandPullPwm = stateSpaceControl.commandPullPwm[1];
  forceA.integralPwm =
      stateSpaceControl.integralCommand[0] * stateSpaceConfig.maximumPwm;
  forceB.integralPwm =
      stateSpaceControl.integralCommand[1] * stateSpaceConfig.maximumPwm;
  forceA.dampingPwm =
      stateSpaceControl.feedbackCommand[0] * stateSpaceConfig.maximumPwm;
  forceB.dampingPwm =
      stateSpaceControl.feedbackCommand[1] * stateSpaceConfig.maximumPwm;
  forceA.lastErrorForce = forceA.rampedTargetForce - measuredForceAGf;
  forceB.lastErrorForce = forceB.rampedTargetForce - measuredForceBGf;
  forceA.filteredForceRateGfPerSecond =
      stateSpaceControl.filteredForceRateNewtonPerSecond[0] / kGramForceToNewton;
  forceB.filteredForceRateGfPerSecond =
      stateSpaceControl.filteredForceRateNewtonPerSecond[1] / kGramForceToNewton;
  forceA.lastDtS = dtS;
  forceB.lastDtS = dtS;

  coupledForce.commonForce = 0.5f * (measuredForceAGf + measuredForceBGf);
  coupledForce.differentialForce = 0.5f * (measuredForceAGf - measuredForceBGf);
  coupledForce.commonTargetForce =
      0.5f * (forceA.rampedTargetForce + forceB.rampedTargetForce);
  coupledForce.differentialTargetForce =
      0.5f * (forceA.rampedTargetForce - forceB.rampedTargetForce);
  coupledForce.commonErrorForce =
      0.5f * (forceA.lastErrorForce + forceB.lastErrorForce);
  coupledForce.differentialErrorForce =
      0.5f * (forceA.lastErrorForce - forceB.lastErrorForce);
  coupledForce.commonCommandPwm =
      0.5f * (forceA.commandPullPwm + forceB.commandPullPwm);
  coupledForce.differentialCommandPwm =
      0.5f * (forceA.commandPullPwm - forceB.commandPullPwm);
  stateSpaceControl.lastUpdateMs = nowMs;
}

void updateMotorOutputs(const LoadCellSample& sampleA,
                        const LoadCellSample& sampleB,
                        uint32_t nowMs) {
  if (!outputEnabled) {
    resetForceControllers();
    resetStateSpaceController();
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

  if (encoderControlMode()) {
    // Load-cell force is never an encoder-loop feedback term. When valid
    // samples are available, retain an independent hard safety cutoff for
    // both inner-only and cascaded operation.
    if (sampleA.valid && sampleB.valid &&
        (pullForceA(sampleA) >= encoderForceLimitGf ||
         pullForceB(sampleB) >= encoderForceLimitGf)) {
      stopOutputs(F("encoder safety force cutoff"));
      return;
    }
    if (encoderForceCascadeMode()) {
      if (!sampleA.valid || !sampleB.valid) {
        stopOutputs(F("cascaded encoder-force load cell invalid"));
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
        stopOutputs(F("cascaded encoder-force load cell sample timeout"));
        return;
      }
    }
    updateEncoderController(sampleA, sampleB, nowMs);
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

  if (stateSpaceForceMode()) {
    const bool haveNewStatePair =
        sampleA.sampleCount != stateSpaceControl.consumedSampleCountA &&
        sampleB.sampleCount != stateSpaceControl.consumedSampleCountB;
    if (haveNewStatePair) {
      const float dtS = min(
          (nowMs - stateSpaceControl.lastUpdateMs) / kMillisPerSecond,
          kMaxFreshSampleDtS);
      stateSpaceControl.consumedSampleCountA = sampleA.sampleCount;
      stateSpaceControl.consumedSampleCountB = sampleB.sampleCount;
      updateStateSpaceForceController(
          pullForceA(sampleA), pullForceB(sampleB), dtS, nowMs);
    }
    applyMotorOutputs(kMotorAPullOutputSign * forceA.commandPullPwm,
                      kMotorBPullOutputSign * forceB.commandPullPwm);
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
  return forceFeedbackMode() || encoderControlMode() ||
         (runMode == RunMode::kJogTest && jogActive && jogCommandPwmA != 0);
}

bool forceBActive() {
  return forceFeedbackMode() || encoderControlMode() ||
         (runMode == RunMode::kJogTest && jogActive && jogCommandPwmB != 0);
}

void printDashboardTelemetry(const LoadCellSample& sampleA, const LoadCellSample& sampleB) {
  if (!outputEnabled || !encoderControlMode()) {
    readEncoderCoordinates();
  }
  const float measuredForceA = pullForceA(sampleA);
  const float measuredForceB = pullForceB(sampleB);

  Serial.print(F("mode_id:3"));

  Serial.print(F("\trun_mode:"));
  Serial.print(runModeTelemetryId());

  Serial.print(F("\tencoder_count_A:"));
  Serial.print(encoderControl.countA);
  Serial.print(F("\tencoder_count_B:"));
  Serial.print(encoderControl.countB);
  Serial.print(F("\tencoder_invalid_A:"));
  Serial.print(encoderA.invalidTransitions());
  Serial.print(F("\tencoder_invalid_B:"));
  Serial.print(encoderB.invalidTransitions());
  Serial.print(F("\tencoder_turns_A:"));
  Serial.print(encoderControl.turnsA, 6);
  Serial.print(F("\tencoder_turns_B:"));
  Serial.print(encoderControl.turnsB, 6);
  Serial.print(F("\tencoder_common_turns:"));
  Serial.print(encoderControl.commonTurns, 6);
  Serial.print(F("\tencoder_common_target:"));
  Serial.print(encoderControl.commonTarget, 6);
  Serial.print(F("\tencoder_differential_turns:"));
  Serial.print(encoderControl.differentialTurns, 6);
  Serial.print(F("\tencoder_differential_target:"));
  Serial.print(encoderControl.differentialTarget, 6);
  Serial.print(F("\tencoder_requested_offset:"));
  Serial.print(requestedDifferentialOffsetTurns, 6);
  Serial.print(F("\tencoder_commanded_offset:"));
  Serial.print(encoderControl.commandedDifferentialOffset, 6);
  Serial.print(F("\tencoder_outer_offset:"));
  Serial.print(encoderControl.outerDifferentialOffset, 6);
  Serial.print(F("\tencoder_common_error:"));
  Serial.print(encoderControl.commonError, 6);
  Serial.print(F("\tencoder_differential_error:"));
  Serial.print(encoderControl.differentialError, 6);
  Serial.print(F("\tencoder_common_pwm:"));
  Serial.print(encoderControl.commonControlPwm, 3);
  Serial.print(F("\tencoder_differential_pwm:"));
  Serial.print(encoderControl.differentialControlPwm, 3);
  Serial.print(F("\tencoder_force_difference:"));
  Serial.print(encoderControl.forceDifference, 3);
  Serial.print(F("\tencoder_force_target:"));
  Serial.print(requestedForceDifferenceGf, 3);
  Serial.print(F("\tencoder_force_error:"));
  Serial.print(encoderControl.forceError, 3);

  Serial.print(F("\tstate_ready:"));
  Serial.print(stateSpaceConfigurationValid() ? 1 : 0);
  Serial.print(F("\tstate_omega_A:"));
  Serial.print(stateSpaceControl.omegaRadPerSecond[0], 5);
  Serial.print(F("\tstate_omega_B:"));
  Serial.print(stateSpaceControl.omegaRadPerSecond[1], 5);
  Serial.print(F("\tstate_v_hat:"));
  Serial.print(stateSpaceControl.estimatedBodyVelocity, 6);
  Serial.print(F("\tstate_z_A:"));
  Serial.print(stateSpaceControl.integralErrorNewtonSeconds[0], 6);
  Serial.print(F("\tstate_z_B:"));
  Serial.print(stateSpaceControl.integralErrorNewtonSeconds[1], 6);
  Serial.print(F("\tstate_uff_A:"));
  Serial.print(stateSpaceControl.feedforwardCommand[0], 6);
  Serial.print(F("\tstate_uff_B:"));
  Serial.print(stateSpaceControl.feedforwardCommand[1], 6);
  Serial.print(F("\tstate_ufb_A:"));
  Serial.print(stateSpaceControl.feedbackCommand[0], 6);
  Serial.print(F("\tstate_ufb_B:"));
  Serial.print(stateSpaceControl.feedbackCommand[1], 6);
  Serial.print(F("\tstate_ui_A:"));
  Serial.print(stateSpaceControl.integralCommand[0], 6);
  Serial.print(F("\tstate_ui_B:"));
  Serial.print(stateSpaceControl.integralCommand[1], 6);
  Serial.print(F("\tstate_u_A:"));
  Serial.print(stateSpaceControl.normalizedCommand[0], 6);
  Serial.print(F("\tstate_u_B:"));
  Serial.print(stateSpaceControl.normalizedCommand[1], 6);
  Serial.print(F("\tstate_slack_A:"));
  Serial.print(stateSpaceControl.slack[0] ? 1 : 0);
  Serial.print(F("\tstate_slack_B:"));
  Serial.print(stateSpaceControl.slack[1] ? 1 : 0);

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
  Serial.print(encoderControlMode() ? encoderControl.commandPullPwmA
                                    : forceA.commandPullPwm);

  Serial.print(F("\tcontrol_pwm_B:"));
  Serial.print(encoderControlMode() ? encoderControl.commandPullPwmB
                                    : forceB.commandPullPwm);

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
  encoderA.begin();
  encoderB.begin();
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
  const bool encoderOnlyRunning = outputEnabled && runMode == RunMode::kEncoderInner;
  if (!encoderOnlyRunning) {
    reconnectMissingLoadCells(now);
  }

  if (now - lastControlMs >= kControlPeriodMs) {
    lastControlMs = now;
    // Inner-only position control remains independent of these readings, but
    // sampling keeps telemetry and the separate safety cutoff current.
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
