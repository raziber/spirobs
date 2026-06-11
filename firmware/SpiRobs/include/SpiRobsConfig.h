#pragma once

#include <Arduino.h>

namespace spirobs {

constexpr uint32_t kPwmFrequency = 20000;
constexpr uint8_t kPwmResolutionBits = 8;
constexpr uint8_t kMaxDuty = (1 << kPwmResolutionBits) - 1;

constexpr uint8_t kMotorAPwmPin = 25;
constexpr uint8_t kMotorADirPin = 26;
constexpr uint8_t kMotorAPwmChannel = 0;

constexpr uint8_t kMotorBPwmPin = 12;  // D12 / GPIO12
constexpr uint8_t kMotorBDirPin = 14;  // D14 / GPIO14
constexpr uint8_t kMotorBPwmChannel = 1;

constexpr uint8_t kLeftPwmPin = kMotorAPwmPin;
constexpr uint8_t kLeftDirPin = kMotorADirPin;
constexpr uint8_t kLeftPwmChannel = kMotorAPwmChannel;

constexpr uint8_t kCurrentSenseAPin = 34;      // D34 / GPIO34 / ADC1_CH6
constexpr uint8_t kCurrentSenseBPin = 27;      // D27 / GPIO27 / ADC2_CH7
constexpr uint8_t kCurrentSensePin = kCurrentSenseAPin;
constexpr float kCurrentSensitivity = 0.045f;  // 45 mV/A for ACS711 +/-31A
constexpr float kCurrentFilterAlpha = 0.35f;   // lower = smoother, higher = faster

}  // namespace spirobs
