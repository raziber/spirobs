#include "modes/EncoderPlotterMode.h"

#include <Arduino.h>

#include <cstring>

#include "NetworkConsole.h"
#include "QuadratureEncoder.h"
#include "SpiRobsConfig.h"

#define Serial spirobs::networkConsole()

namespace spirobs::encoder_plotter_mode {
namespace {

constexpr uint32_t kSerialBaud = 230400;
constexpr uint16_t kTelemetryIntervalMs = 20;

QuadratureEncoder encoder1(kEncoderAChannelAPin, kEncoderAChannelBPin);
QuadratureEncoder encoder2(kEncoderBChannelAPin, kEncoderBChannelBPin);
int32_t zero1 = 0;
int32_t zero2 = 0;
uint32_t lastTelemetryMs = 0;
char commandBuffer[24] = {};
uint8_t commandLength = 0;

void disableMotors() {
  pinMode(kMotorAPwmPin, OUTPUT);
  pinMode(kMotorADirPin, OUTPUT);
  pinMode(kMotorBPwmPin, OUTPUT);
  pinMode(kMotorBDirPin, OUTPUT);
  digitalWrite(kMotorAPwmPin, LOW);
  digitalWrite(kMotorADirPin, LOW);
  digitalWrite(kMotorBPwmPin, LOW);
  digitalWrite(kMotorBDirPin, LOW);
}

void zeroPositions() {
  zero1 = encoder1.count();
  zero2 = encoder2.count();
  Serial.println(F("Encoder positions zeroed."));
}

void handleCommand(const char* command) {
  if (strcmp(command, "zero") == 0 || strcmp(command, "reset") == 0) {
    zeroPositions();
  }
}

void readCommands() {
  while (Serial.available() > 0) {
    const char value = static_cast<char>(Serial.read());
    if (value == '\r') {
      continue;
    }
    if (value == '\n') {
      commandBuffer[commandLength] = '\0';
      handleCommand(commandBuffer);
      commandLength = 0;
      continue;
    }
    if (commandLength + 1 < sizeof(commandBuffer)) {
      commandBuffer[commandLength++] = value;
    } else {
      commandLength = 0;
    }
  }
}

void printTelemetry(uint32_t nowMs) {
  const int32_t position1 = (encoder1.count() - zero1) * kEncoderAPullCountSign;
  const int32_t position2 = (encoder2.count() - zero2) * kEncoderBPullCountSign;
  Serial.print(F("mode_id:5\tt_ms:"));
  Serial.print(nowMs);
  Serial.print(F("\tencoder_position_1:"));
  Serial.print(position1);
  Serial.print(F("\tencoder_position_2:"));
  Serial.print(position2);
  Serial.print(F("\tencoder_invalid_1:"));
  Serial.print(encoder1.invalidTransitions());
  Serial.print(F("\tencoder_invalid_2:"));
  Serial.print(encoder2.invalidTransitions());
  Serial.println(F("\tmotors_enabled:0"));
}

}  // namespace

void setup() {
  ::Serial.begin(kSerialBaud);
  disableMotors();
  encoder1.begin();
  encoder2.begin();
  zeroPositions();
  Serial.println(F("Encoder plotter ready. Motors are disabled."));
  Serial.println(F("Motor A / Encoder 1: CH1 GPIO34, CH2 GPIO35, pull is negative raw count"));
  Serial.println(F("Motor B / Encoder 2: CH1 GPIO27, CH2 GPIO33, pull is positive raw count"));
}

void loop() {
  disableMotors();
  readCommands();
  const uint32_t nowMs = millis();
  if (nowMs - lastTelemetryMs >= kTelemetryIntervalMs) {
    lastTelemetryMs = nowMs;
    printTelemetry(nowMs);
  }
}

}  // namespace spirobs::encoder_plotter_mode
