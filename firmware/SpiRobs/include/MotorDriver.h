#pragma once

#include <Arduino.h>

namespace spirobs {

class MotorDriver {
 public:
  void begin();
  void setSpeed(int speed);
  void stop();
};

}  // namespace spirobs
