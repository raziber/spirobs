#pragma once

#include <Arduino.h>

#include "SpiRobsConfig.h"

namespace spirobs {

class MotorDriver {
 public:
  MotorDriver(uint8_t pwmPin = kMotorAPwmPin,
              uint8_t dirPin = kMotorADirPin,
              uint8_t pwmChannel = kMotorAPwmChannel);

  void begin();
  void setSpeed(int speed);
  void stop();

 private:
  uint8_t pwmPin_;
  uint8_t dirPin_;
  uint8_t pwmChannel_;
};

}  // namespace spirobs
