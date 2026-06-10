#pragma once

#include <Arduino.h>

namespace spirobs {

constexpr uint32_t kPwmFrequency = 20000;
constexpr uint8_t kPwmResolutionBits = 8;
constexpr uint8_t kMaxDuty = (1 << kPwmResolutionBits) - 1;

constexpr uint8_t kLeftPwmPin = 25;
constexpr uint8_t kLeftDirPin = 26;
constexpr uint8_t kLeftPwmChannel = 0;

constexpr uint8_t kCurrentSensePin = 34;       // D34 / GPIO34 / ADC1_CH6
constexpr float kCurrentSensitivity = 0.045f;  // 45 mV/A for ACS711 +/-31A
constexpr float kCurrentFilterAlpha = 0.20f;   // lower = smoother, higher = faster

}  // namespace spirobs
