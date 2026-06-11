#pragma once

#include <Arduino.h>

#include "SpiRobsConfig.h"

namespace spirobs {

struct CurrentSample {
  float rawA = 0.0f;
  float filteredA = 0.0f;
  float absA = 0.0f;
};

class CurrentSensor {
 public:
  explicit CurrentSensor(uint8_t sensePin = kCurrentSenseAPin);

  void begin();
  float calibrateZero(uint16_t samples = 1000, uint16_t sampleDelayMs = 2);
  float readVoltage();
  float readRawA();
  CurrentSample readSample();
  float zeroVoltage() const;

 private:
  float updateFilter(float rawCurrent);

  float zeroVoltage_ = 1.65f;
  float filteredCurrent_ = 0.0f;
  uint8_t sensePin_;
};

}  // namespace spirobs
