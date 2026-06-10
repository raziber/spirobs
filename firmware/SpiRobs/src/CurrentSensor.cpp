#include "CurrentSensor.h"

#include "SpiRobsConfig.h"

namespace spirobs {

void CurrentSensor::begin() {
  analogReadResolution(12);
  analogSetPinAttenuation(kCurrentSensePin, ADC_11db);
}

float CurrentSensor::calibrateZero(uint16_t samples, uint16_t sampleDelayMs) {
  float sum = 0.0f;

  for (uint16_t i = 0; i < samples; i++) {
    sum += readVoltage();
    delay(sampleDelayMs);
  }

  zeroVoltage_ = sum / samples;
  filteredCurrent_ = 0.0f;
  return zeroVoltage_;
}

float CurrentSensor::readVoltage() {
  int mv = analogReadMilliVolts(kCurrentSensePin);
  return mv / 1000.0f;
}

float CurrentSensor::readRawA() {
  float voltage = readVoltage();
  return (voltage - zeroVoltage_) / kCurrentSensitivity;
}

CurrentSample CurrentSensor::readSample() {
  CurrentSample sample;
  sample.rawA = readRawA();
  sample.filteredA = updateFilter(sample.rawA);
  sample.absA = abs(sample.filteredA);
  return sample;
}

float CurrentSensor::zeroVoltage() const {
  return zeroVoltage_;
}

float CurrentSensor::updateFilter(float rawCurrent) {
  filteredCurrent_ = kCurrentFilterAlpha * rawCurrent + (1.0f - kCurrentFilterAlpha) * filteredCurrent_;
  return filteredCurrent_;
}

}  // namespace spirobs
