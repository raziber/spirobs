#include "MotorDriver.h"

namespace spirobs {

MotorDriver::MotorDriver(uint8_t pwmPin, uint8_t dirPin, uint8_t pwmChannel)
    : pwmPin_(pwmPin), dirPin_(dirPin), pwmChannel_(pwmChannel) {}

void MotorDriver::begin() {
  pinMode(dirPin_, OUTPUT);
  digitalWrite(dirPin_, LOW);

  ledcSetup(pwmChannel_, kPwmFrequency, kPwmResolutionBits);
  ledcAttachPin(pwmPin_, pwmChannel_);
  ledcWrite(pwmChannel_, 0);
}

void MotorDriver::setSpeed(int speed) {
  int clamped = constrain(speed, -static_cast<int>(kMaxDuty), static_cast<int>(kMaxDuty));
  digitalWrite(dirPin_, clamped >= 0 ? HIGH : LOW);
  ledcWrite(pwmChannel_, abs(clamped));
}

void MotorDriver::stop() {
  setSpeed(0);
}

}  // namespace spirobs
