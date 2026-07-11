#pragma once

#include <Arduino.h>
#include <Wire.h>

#include "SpiRobsConfig.h"

namespace spirobs {

struct LoadCellSample {
  bool connected = false;
  bool valid = false;
  bool fresh = false;
  int32_t rawCounts = 0;
  int32_t zeroCounts = 0;
  int32_t deltaCounts = 0;
  float filteredCounts = 0.0f;
  uint32_t sampleCount = 0;
  uint32_t missedSamples = 0;
  uint32_t reconnectCount = 0;
  uint8_t consecutiveReadFailures = 0;
};

class LoadCellSensor {
 public:
  LoadCellSensor(TwoWire& wire, uint8_t sdaPin, uint8_t sclPin);

  void begin(uint32_t clockHz = kLoadCellI2cClockHz);
  bool reconnect();
  bool connected() const;
  bool valid() const;
  void setZeroCounts(int32_t zeroCounts);
  bool tare(uint8_t samples = 16, uint16_t timeoutMs = 1000);
  bool averageRaw(uint8_t samples, uint16_t timeoutMs, int32_t& average);
  LoadCellSample readSample();
  LoadCellSample lastSample() const;

  uint8_t sdaPin() const;
  uint8_t sclPin() const;

 private:
  bool writeRegister(uint8_t reg, uint8_t value);
  bool readRegister(uint8_t reg, uint8_t& value);
  bool setBit(uint8_t reg, uint8_t bit);
  bool clearBit(uint8_t reg, uint8_t bit);
  bool getBit(uint8_t reg, uint8_t bit, bool& isSet);
  bool deviceResponds();
  bool resetDevice();
  bool powerUp();
  bool setLdo(uint8_t ldoValue);
  bool setGain(uint8_t gainValue);
  bool setSampleRate(uint8_t sampleRate);
  bool calibrate();
  bool beginDevice();
  bool checkReadingAvailable(bool& ready);
  bool readRawReading(int32_t& reading);
  bool averageReading(uint8_t samples, uint16_t timeoutMs, int32_t& average);
  void resetReadState();
  void markReadFailure();
  void markSample(int32_t rawReading);

  TwoWire& wire_;
  uint8_t sdaPin_;
  uint8_t sclPin_;
  bool connected_ = false;
  bool haveZero_ = false;
  bool haveFiltered_ = false;
  LoadCellSample sample_;
};

}  // namespace spirobs
