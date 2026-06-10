#pragma once

#include <Arduino.h>

namespace spirobs::force_control_config {

constexpr float kZeroCurrentA = 0.0f;
constexpr float kDefaultTargetCurrentA = kZeroCurrentA;
constexpr float kDefaultForceLimitA = 0.6f;
constexpr float kMinimumActiveTargetA = 0.005f;
constexpr float kTargetStepA = 0.01f;
constexpr float kMaxAllowedTargetCurrentA = 3.00f;
constexpr float kPositiveErrorA = 0.0f;
constexpr float kNegativeErrorA = 0.0f;

constexpr int kMaxControlPwm = 60;
constexpr int kStoppedPwm = 0;
constexpr int kMaxPwmStepPerControl = 1;
constexpr int kMotorOutputSign = -1;

constexpr uint32_t kSerialBaud = 115200;
constexpr uint32_t kControlPeriodMs = 10;
constexpr uint32_t kTelemetryPeriodMs = 20;
constexpr uint32_t kHeartbeatTimeoutMs = 600;
constexpr uint32_t kStartupDelayMs = 1000;
constexpr uint32_t kPreCalibrationDelayMs = 500;
constexpr float kMillisPerSecond = 1000.0f;

constexpr uint8_t kCommandBufferSize = 32;
constexpr uint8_t kLimitCommandPrefixLength = 5;
constexpr uint8_t kConfigPrecision = 3;

constexpr float kKpPwmPerA = 12.0f;
constexpr float kKiPwmPerAS = 18.0f;

}  // namespace spirobs::force_control_config
