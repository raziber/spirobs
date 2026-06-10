#include "MotorDriver.h"

#include "SpiRobsConfig.h"

namespace spirobs {

void MotorDriver::begin() {
  pinMode(kLeftDirPin, OUTPUT);
  digitalWrite(kLeftDirPin, LOW);

  ledcSetup(kLeftPwmChannel, kPwmFrequency, kPwmResolutionBits);
  ledcAttachPin(kLeftPwmPin, kLeftPwmChannel);
  ledcWrite(kLeftPwmChannel, 0);
}

void MotorDriver::setSpeed(int speed) {
  int clamped = constrain(speed, -static_cast<int>(kMaxDuty), static_cast<int>(kMaxDuty));
  digitalWrite(kLeftDirPin, clamped >= 0 ? HIGH : LOW);
  ledcWrite(kLeftPwmChannel, abs(clamped));
}

void MotorDriver::stop() {
  setSpeed(0);
}

}  // namespace spirobs
