#include <Arduino.h>

namespace {

constexpr uint32_t kPwmFrequency = 20000;
constexpr uint8_t kPwmResolutionBits = 8;
constexpr uint8_t kMaxDuty = (1 << kPwmResolutionBits) - 1;
constexpr uint8_t kLeftPwmPin = 25;
constexpr uint8_t kLeftDirPin = 26;
constexpr uint8_t kLeftPwmChannel = 0;

void setLeftMotor(int speed) {
  int clamped = constrain(speed, -static_cast<int>(kMaxDuty), static_cast<int>(kMaxDuty));
  digitalWrite(kLeftDirPin, clamped >= 0 ? HIGH : LOW);
  ledcWrite(kLeftPwmChannel, abs(clamped));
}

void runPhase(const char* label, int speed, uint32_t durationMs) {
  Serial.print(F("Phase: "));
  Serial.print(label);
  Serial.print(F(" speed="));
  Serial.println(speed);

  setLeftMotor(speed);
  delay(durationMs);
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println(F("ESP32 Pololu G2 single left motor test"));
  Serial.print(F("PWM pin: "));
  Serial.print(kLeftPwmPin);
  Serial.print(F(" DIR pin: "));
  Serial.println(kLeftDirPin);

  pinMode(kLeftDirPin, OUTPUT);
  digitalWrite(kLeftDirPin, LOW);

  ledcSetup(kLeftPwmChannel, kPwmFrequency, kPwmResolutionBits);
  ledcAttachPin(kLeftPwmPin, kLeftPwmChannel);
  ledcWrite(kLeftPwmChannel, 0);

  delay(500);
}

void loop() {
  runPhase("stop", 0, 1000);
  runPhase("forward slow", 90, 2000);
  runPhase("stop", 0, 1000);
  runPhase("reverse slow", -90, 2000);
}
