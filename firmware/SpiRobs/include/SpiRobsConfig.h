#pragma once

#include <Arduino.h>

namespace spirobs {

constexpr uint32_t kPwmFrequency = 20000;
constexpr uint8_t kPwmResolutionBits = 8;
constexpr uint8_t kMaxDuty = (1 << kPwmResolutionBits) - 1;

constexpr uint8_t kMotorAPwmPin = 32;
constexpr uint8_t kMotorADirPin = 22;
constexpr uint8_t kMotorAPwmChannel = 0;

constexpr uint8_t kMotorBPwmPin = 21;
constexpr uint8_t kMotorBDirPin = 19;
constexpr uint8_t kMotorBPwmChannel = 1;

// Quadrature encoder inputs. GPIO34 and GPIO35 are input-only and do not have
// internal pull-ups; the encoder must actively drive them or provide external
// pull-ups. Encoder counts-per-turn means the decoded x4 count for one output-
// shaft/winch turn on this mechanism.
constexpr uint8_t kEncoderAChannelAPin = 34;
constexpr uint8_t kEncoderAChannelBPin = 35;
constexpr uint8_t kEncoderBChannelAPin = 27;
constexpr uint8_t kEncoderBChannelBPin = 33;
// Datasheet value, independently confirmed at about 385 counts/turn on both
// installed motors.
constexpr float kEncoderCountsPerTurnA = 383.6f;
constexpr float kEncoderCountsPerTurnB = 383.6f;
constexpr int8_t kEncoderAPullCountSign = -1;
constexpr int8_t kEncoderBPullCountSign = 1;

constexpr uint8_t kLoadCellASdaPin = 25;
constexpr uint8_t kLoadCellASclPin = 26;
constexpr uint8_t kLoadCellBSdaPin = 17;
constexpr uint8_t kLoadCellBSclPin = 18;
constexpr uint32_t kLoadCellI2cClockHz = 100000;
constexpr uint8_t kLoadCellI2cAddress = 0x2A;

// Measured calibration fallbacks in ADC counts per gram-force (counts/gf).
// NVS values saved from the calibration dashboard take precedence.
constexpr float kLoadCellCountsPerGramForceA = 19.272f;
constexpr float kLoadCellCountsPerGramForceB = 19.151f;
constexpr int32_t kLoadCellZeroCountsA = 613371;
constexpr int32_t kLoadCellZeroCountsB = 2805;

constexpr uint8_t kLeftPwmPin = kMotorAPwmPin;
constexpr uint8_t kLeftDirPin = kMotorADirPin;
constexpr uint8_t kLeftPwmChannel = kMotorAPwmChannel;

constexpr uint8_t kCurrentSenseAPin = 34;      // D34 / GPIO34 / ADC1_CH6
constexpr uint8_t kCurrentSenseBPin = 27;      // D27 / GPIO27 / ADC2_CH7
constexpr uint8_t kCurrentSensePin = kCurrentSenseAPin;
constexpr float kCurrentSensitivity = 0.045f;  // 45 mV/A for ACS711 +/-31A
constexpr float kCurrentFilterAlpha = 0.35f;   // lower = smoother, higher = faster

}  // namespace spirobs
