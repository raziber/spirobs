#include "LoadCellSensor.h"

namespace spirobs {
namespace {

constexpr float kFilterAlpha = 0.22f;
constexpr uint8_t kMaxConsecutiveReadFailures = 12;

constexpr uint8_t kRegPuCtrl = 0x00;
constexpr uint8_t kRegCtrl1 = 0x01;
constexpr uint8_t kRegCtrl2 = 0x02;
constexpr uint8_t kRegAdcoB2 = 0x12;
constexpr uint8_t kRegAdc = 0x15;
constexpr uint8_t kRegPga = 0x1B;
constexpr uint8_t kRegPgaPwr = 0x1C;

constexpr uint8_t kPuCtrlRr = 0;
constexpr uint8_t kPuCtrlPud = 1;
constexpr uint8_t kPuCtrlPua = 2;
constexpr uint8_t kPuCtrlPur = 3;
constexpr uint8_t kPuCtrlCs = 4;
constexpr uint8_t kPuCtrlCr = 5;
constexpr uint8_t kPuCtrlAvdds = 7;

constexpr uint8_t kCtrl2Cals = 2;
constexpr uint8_t kCtrl2CalError = 3;

constexpr uint8_t kPgaLdoMode = 6;
constexpr uint8_t kPgaPwrPgaCapEn = 7;

constexpr uint8_t kLdo3v3 = 0b100;
constexpr uint8_t kGain128 = 0b111;
constexpr uint8_t kSps80 = 0b011;

}  // namespace

LoadCellSensor::LoadCellSensor(TwoWire& wire, uint8_t sdaPin, uint8_t sclPin)
    : wire_(wire), sdaPin_(sdaPin), sclPin_(sclPin) {}

void LoadCellSensor::begin(uint32_t clockHz) {
  wire_.begin(sdaPin_, sclPin_);
  wire_.setClock(clockHz);
  wire_.setTimeOut(20);
  reconnect();
}

bool LoadCellSensor::reconnect() {
  connected_ = beginDevice();
  resetReadState();

  if (!connected_) {
    sample_.connected = false;
    return false;
  }

  if (!haveZero_) {
    int32_t average = 0;
    if (averageReading(8, 1000, average)) {
      sample_.zeroCounts = average;
      haveZero_ = true;
    }
  }

  sample_.connected = true;
  return true;
}

bool LoadCellSensor::connected() const {
  return connected_;
}

bool LoadCellSensor::valid() const {
  return sample_.valid;
}

void LoadCellSensor::setZeroCounts(int32_t zeroCounts) {
  sample_.zeroCounts = zeroCounts;
  sample_.deltaCounts = 0;
  sample_.filteredCounts = 0.0f;
  sample_.valid = false;
  haveZero_ = true;
  haveFiltered_ = false;
}

bool LoadCellSensor::tare(uint8_t samples, uint16_t timeoutMs) {
  if (!connected_) {
    return false;
  }

  int32_t average = 0;
  if (!averageReading(samples, timeoutMs, average)) {
    return false;
  }

  sample_.zeroCounts = average;
  haveZero_ = true;
  sample_.deltaCounts = 0;
  sample_.filteredCounts = 0.0f;
  sample_.valid = false;
  haveFiltered_ = false;
  return true;
}

bool LoadCellSensor::averageRaw(uint8_t samples, uint16_t timeoutMs, int32_t& average) {
  return connected_ && averageReading(samples, timeoutMs, average);
}

LoadCellSample LoadCellSensor::readSample() {
  sample_.connected = connected_;
  sample_.fresh = false;

  if (!connected_) {
    sample_.valid = false;
    return sample_;
  }

  bool ready = false;
  if (!checkReadingAvailable(ready)) {
    markReadFailure();
    return sample_;
  }

  if (!ready) {
    ++sample_.missedSamples;
    return sample_;
  }

  int32_t rawReading = 0;
  if (!readRawReading(rawReading)) {
    markReadFailure();
    return sample_;
  }

  markSample(rawReading);
  return sample_;
}

LoadCellSample LoadCellSensor::lastSample() const {
  return sample_;
}

uint8_t LoadCellSensor::sdaPin() const {
  return sdaPin_;
}

uint8_t LoadCellSensor::sclPin() const {
  return sclPin_;
}

bool LoadCellSensor::writeRegister(uint8_t reg, uint8_t value) {
  wire_.beginTransmission(kLoadCellI2cAddress);
  wire_.write(reg);
  wire_.write(value);
  return wire_.endTransmission() == 0;
}

bool LoadCellSensor::readRegister(uint8_t reg, uint8_t& value) {
  wire_.beginTransmission(kLoadCellI2cAddress);
  wire_.write(reg);
  if (wire_.endTransmission(false) != 0) {
    return false;
  }

  if (wire_.requestFrom(kLoadCellI2cAddress, static_cast<uint8_t>(1)) != 1) {
    return false;
  }

  value = wire_.read();
  return true;
}

bool LoadCellSensor::setBit(uint8_t reg, uint8_t bit) {
  uint8_t value = 0;
  if (!readRegister(reg, value)) {
    return false;
  }
  value |= (1U << bit);
  return writeRegister(reg, value);
}

bool LoadCellSensor::clearBit(uint8_t reg, uint8_t bit) {
  uint8_t value = 0;
  if (!readRegister(reg, value)) {
    return false;
  }
  value &= ~(1U << bit);
  return writeRegister(reg, value);
}

bool LoadCellSensor::getBit(uint8_t reg, uint8_t bit, bool& isSet) {
  uint8_t value = 0;
  if (!readRegister(reg, value)) {
    return false;
  }
  isSet = (value & (1U << bit)) != 0;
  return true;
}

bool LoadCellSensor::deviceResponds() {
  wire_.beginTransmission(kLoadCellI2cAddress);
  return wire_.endTransmission() == 0;
}

bool LoadCellSensor::resetDevice() {
  if (!setBit(kRegPuCtrl, kPuCtrlRr)) {
    return false;
  }
  delay(1);
  return clearBit(kRegPuCtrl, kPuCtrlRr);
}

bool LoadCellSensor::powerUp() {
  if (!setBit(kRegPuCtrl, kPuCtrlPud) || !setBit(kRegPuCtrl, kPuCtrlPua)) {
    return false;
  }

  for (uint8_t attempt = 0; attempt < 100; ++attempt) {
    bool powered = false;
    if (getBit(kRegPuCtrl, kPuCtrlPur, powered) && powered) {
      return setBit(kRegPuCtrl, kPuCtrlCs);
    }
    delay(1);
  }

  return false;
}

bool LoadCellSensor::setLdo(uint8_t ldoValue) {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl1, value)) {
    return false;
  }
  value &= 0b11000111;
  value |= (ldoValue & 0b111) << 3;
  return writeRegister(kRegCtrl1, value) && setBit(kRegPuCtrl, kPuCtrlAvdds);
}

bool LoadCellSensor::setGain(uint8_t gainValue) {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl1, value)) {
    return false;
  }
  value &= 0b11111000;
  value |= gainValue & 0b111;
  return writeRegister(kRegCtrl1, value);
}

bool LoadCellSensor::setSampleRate(uint8_t sampleRate) {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl2, value)) {
    return false;
  }
  value &= 0b10001111;
  value |= (sampleRate & 0b111) << 4;
  return writeRegister(kRegCtrl2, value);
}

bool LoadCellSensor::calibrate() {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl2, value)) {
    return false;
  }
  value &= 0b11111100;
  if (!writeRegister(kRegCtrl2, value) || !setBit(kRegCtrl2, kCtrl2Cals)) {
    return false;
  }

  const uint32_t startMs = millis();
  while (millis() - startMs < 1000) {
    bool calibrationRunning = false;
    if (!getBit(kRegCtrl2, kCtrl2Cals, calibrationRunning)) {
      return false;
    }
    if (!calibrationRunning) {
      bool calibrationError = false;
      return getBit(kRegCtrl2, kCtrl2CalError, calibrationError) && !calibrationError;
    }
    delay(1);
  }

  return false;
}

bool LoadCellSensor::beginDevice() {
  if (!deviceResponds()) {
    return false;
  }

  bool ok = resetDevice();
  ok = ok && powerUp();
  ok = ok && setLdo(kLdo3v3);
  ok = ok && setGain(kGain128);
  ok = ok && setSampleRate(kSps80);

  uint8_t adcValue = 0;
  ok = ok && readRegister(kRegAdc, adcValue);
  adcValue |= 0x30;
  ok = ok && writeRegister(kRegAdc, adcValue);
  ok = ok && setBit(kRegPgaPwr, kPgaPwrPgaCapEn);
  ok = ok && clearBit(kRegPga, kPgaLdoMode);

  delay(250);
  ok = ok && calibrate();
  return ok;
}

bool LoadCellSensor::checkReadingAvailable(bool& ready) {
  ready = false;
  return getBit(kRegPuCtrl, kPuCtrlCr, ready);
}

bool LoadCellSensor::readRawReading(int32_t& reading) {
  wire_.beginTransmission(kLoadCellI2cAddress);
  wire_.write(kRegAdcoB2);
  if (wire_.endTransmission(false) != 0) {
    return false;
  }

  if (wire_.requestFrom(kLoadCellI2cAddress, static_cast<uint8_t>(3)) != 3) {
    return false;
  }

  uint32_t value = static_cast<uint32_t>(wire_.read()) << 16;
  value |= static_cast<uint32_t>(wire_.read()) << 8;
  value |= static_cast<uint32_t>(wire_.read());
  if ((value & 0x800000) != 0) {
    value |= 0xFF000000;
  }
  reading = static_cast<int32_t>(value);
  return true;
}

bool LoadCellSensor::averageReading(uint8_t samples, uint16_t timeoutMs, int32_t& average) {
  int64_t total = 0;
  uint8_t sampleCount = 0;
  const uint32_t startMs = millis();

  while (sampleCount < samples && millis() - startMs < timeoutMs) {
    bool ready = false;
    if (!checkReadingAvailable(ready)) {
      return false;
    }
    if (!ready) {
      delay(1);
      continue;
    }

    int32_t reading = 0;
    if (!readRawReading(reading)) {
      return false;
    }
    total += reading;
    ++sampleCount;
  }

  if (sampleCount == 0) {
    return false;
  }

  average = static_cast<int32_t>(total / sampleCount);
  return true;
}

void LoadCellSensor::resetReadState() {
  sample_.connected = connected_;
  sample_.valid = false;
  sample_.fresh = false;
  sample_.rawCounts = 0;
  sample_.deltaCounts = 0;
  sample_.filteredCounts = 0.0f;
  sample_.sampleCount = 0;
  sample_.missedSamples = 0;
  sample_.consecutiveReadFailures = 0;
  haveFiltered_ = false;
}

void LoadCellSensor::markReadFailure() {
  if (sample_.consecutiveReadFailures < UINT8_MAX) {
    ++sample_.consecutiveReadFailures;
  }
  ++sample_.missedSamples;

  if (sample_.consecutiveReadFailures >= kMaxConsecutiveReadFailures) {
    connected_ = false;
    sample_.connected = false;
    sample_.valid = false;
    ++sample_.reconnectCount;
    sample_.consecutiveReadFailures = 0;
    haveFiltered_ = false;
  }
}

void LoadCellSensor::markSample(int32_t rawReading) {
  sample_.rawCounts = rawReading;
  sample_.deltaCounts = rawReading - sample_.zeroCounts;
  if (!haveFiltered_) {
    sample_.filteredCounts = static_cast<float>(sample_.deltaCounts);
    haveFiltered_ = true;
  } else {
    sample_.filteredCounts +=
        (static_cast<float>(sample_.deltaCounts) - sample_.filteredCounts) * kFilterAlpha;
  }
  sample_.connected = true;
  sample_.valid = true;
  sample_.fresh = true;
  sample_.consecutiveReadFailures = 0;
  ++sample_.sampleCount;
}

}  // namespace spirobs
