#include "modes/LoadCellPlotterMode.h"

#include <Arduino.h>
#include <Wire.h>

#include <cstdlib>
#include <cstring>
#include <math.h>

#include "LoadCellCalibration.h"
#include "LoadCellSensor.h"
#include "NetworkConsole.h"
#include "SpiRobsConfig.h"

#define Serial spirobs::networkConsole()

namespace spirobs::load_cell_plotter_mode {
namespace {

constexpr uint32_t kSerialBaud = 230400;
constexpr uint8_t kLoadCellSdaPin = kLoadCellASdaPin;
constexpr uint8_t kLoadCellSclPin = kLoadCellASclPin;
constexpr uint32_t kI2cClockHz = kLoadCellI2cClockHz;
constexpr uint8_t kNau7802Address = kLoadCellI2cAddress;
constexpr uint16_t kTelemetryIntervalMs = 20;
constexpr uint16_t kReconnectIntervalMs = 1000;
constexpr uint16_t kGapStatusIntervalMs = 250;
constexpr uint16_t kHealthIntervalMs = 1000;
constexpr uint8_t kMaxConsecutiveReadFailures = 12;
constexpr float kFilterAlpha = 0.22f;
constexpr int32_t kDefaultTouchThresholdCounts = 600;
constexpr int32_t kMinTouchThresholdCounts = 50;
constexpr int32_t kMaxTouchThresholdCounts = 2000000;
constexpr uint16_t kTouchHoldMs = 260;
constexpr uint16_t kTouchCooldownMs = 700;
constexpr uint16_t kTouchReleaseQuietMs = 160;
constexpr float kTouchReleaseFraction = 0.45f;
constexpr float kTouchNoiseMultiplier = 5.0f;
constexpr float kSpikeNoiseAlpha = 0.04f;
constexpr int32_t kMinimumCalibrationSpanCounts = 100;

constexpr uint8_t kRegPuCtrl = 0x00;
constexpr uint8_t kRegCtrl1 = 0x01;
constexpr uint8_t kRegCtrl2 = 0x02;
constexpr uint8_t kRegAdcoB2 = 0x12;
constexpr uint8_t kRegAdc = 0x15;
constexpr uint8_t kRegPga = 0x1B;
constexpr uint8_t kRegPgaPwr = 0x1C;
constexpr uint8_t kRegDeviceRev = 0x1F;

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

TwoWire loadCellWireB(1);
LoadCellSensor loadCellB(loadCellWireB, kLoadCellBSdaPin, kLoadCellBSclPin);
LoadCellSample latestSampleB;

bool loadCellReady = false;
bool haveZeroOffset = false;
bool haveFiltered = false;
bool havePreviousDelta = false;
int32_t zeroOffset = 0;
int32_t previousDelta = 0;
int32_t touchThresholdCounts = kDefaultTouchThresholdCounts;
float filteredDelta = 0.0f;
float spikeNoiseCounts = kDefaultTouchThresholdCounts / kTouchNoiseMultiplier;
uint32_t lastTelemetryMs = 0;
uint32_t lastReconnectMs = 0;
uint32_t lastReconnectBMs = 0;
uint32_t lastGapStatusMs = 0;
uint32_t lastHealthMs = 0;
uint32_t lastSampleMs = 0;
uint32_t touchUntilMs = 0;
uint32_t touchBlockedUntilMs = 0;
uint32_t touchQuietSinceMs = 0;
uint32_t touchCount = 0;
uint32_t missedSampleCount = 0;
uint32_t reconnectCount = 0;
uint32_t sampleCount = 0;
uint8_t consecutiveReadFailures = 0;
bool touchArmed = true;
char commandBuffer[32] = {};
uint8_t commandLength = 0;

bool writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(kNau7802Address);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool readRegister(uint8_t reg, uint8_t& value) {
  Wire.beginTransmission(kNau7802Address);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  if (Wire.requestFrom(kNau7802Address, static_cast<uint8_t>(1)) != 1) {
    return false;
  }

  value = Wire.read();
  return true;
}

bool setBit(uint8_t reg, uint8_t bit) {
  uint8_t value = 0;
  if (!readRegister(reg, value)) {
    return false;
  }
  value |= (1U << bit);
  return writeRegister(reg, value);
}

bool clearBit(uint8_t reg, uint8_t bit) {
  uint8_t value = 0;
  if (!readRegister(reg, value)) {
    return false;
  }
  value &= ~(1U << bit);
  return writeRegister(reg, value);
}

bool getBit(uint8_t reg, uint8_t bit, bool& isSet) {
  uint8_t value = 0;
  if (!readRegister(reg, value)) {
    return false;
  }
  isSet = (value & (1U << bit)) != 0;
  return true;
}

bool i2cDeviceResponds(TwoWire& wire, uint8_t address) {
  wire.beginTransmission(address);
  return wire.endTransmission() == 0;
}

bool i2cDeviceResponds(uint8_t address) {
  return i2cDeviceResponds(Wire, address);
}

int32_t absoluteCounts(int32_t value) {
  return value < 0 ? -value : value;
}

int32_t clampTouchThreshold(long thresholdCounts) {
  if (thresholdCounts < kMinTouchThresholdCounts) {
    return kMinTouchThresholdCounts;
  }
  if (thresholdCounts > kMaxTouchThresholdCounts) {
    return kMaxTouchThresholdCounts;
  }
  return static_cast<int32_t>(thresholdCounts);
}

bool touchHoldActive(uint32_t nowMs) {
  return touchUntilMs != 0 && static_cast<int32_t>(touchUntilMs - nowMs) > 0;
}

bool timeReached(uint32_t nowMs, uint32_t targetMs) {
  return targetMs == 0 || static_cast<int32_t>(nowMs - targetMs) >= 0;
}

void resetTouchDetector(bool resetCount) {
  havePreviousDelta = false;
  previousDelta = 0;
  spikeNoiseCounts = touchThresholdCounts / kTouchNoiseMultiplier;
  touchUntilMs = 0;
  touchBlockedUntilMs = 0;
  touchQuietSinceMs = 0;
  touchArmed = true;
  if (resetCount) {
    touchCount = 0;
  }
}

void resetReadHealth() {
  consecutiveReadFailures = 0;
  missedSampleCount = 0;
  lastGapStatusMs = 0;
  lastHealthMs = 0;
}

void markSampleOk(uint32_t nowMs) {
  consecutiveReadFailures = 0;
  lastSampleMs = nowMs;
  ++sampleCount;
}

bool markReadFailure(const __FlashStringHelper* reason) {
  if (consecutiveReadFailures < UINT8_MAX) {
    ++consecutiveReadFailures;
  }
  ++missedSampleCount;

  if (consecutiveReadFailures < kMaxConsecutiveReadFailures) {
    return false;
  }

  loadCellReady = false;
  ++reconnectCount;
  Serial.print(F("load_cell_status:0\tload_cell_A_status:0\treason:"));
  Serial.print(reason);
  Serial.print(F("\tread_failures:"));
  Serial.print(consecutiveReadFailures);
  Serial.print(F("\tmissed_samples:"));
  Serial.print(missedSampleCount);
  Serial.print(F("\treconnect_count:"));
  Serial.println(reconnectCount);
  resetReadHealth();
  return true;
}

void holdMotorPinsDisabled() {
  pinMode(kMotorAPwmPin, OUTPUT);
  digitalWrite(kMotorAPwmPin, LOW);
  pinMode(kMotorADirPin, OUTPUT);
  digitalWrite(kMotorADirPin, LOW);

  pinMode(kMotorBPwmPin, OUTPUT);
  digitalWrite(kMotorBPwmPin, LOW);
  pinMode(kMotorBDirPin, OUTPUT);
  digitalWrite(kMotorBDirPin, LOW);
}

void printI2cScanFor(char sensorId, TwoWire& wire) {
  uint8_t foundCount = 0;
  uint8_t found[8] = {};

  for (uint8_t address = 1; address < 127; ++address) {
    if (!i2cDeviceResponds(wire, address)) {
      continue;
    }

    if (foundCount < sizeof(found)) {
      found[foundCount] = address;
    }
    ++foundCount;
  }

  Serial.print(F("i2c_scan_"));
  Serial.print(sensorId);
  Serial.print(F("_count:"));
  Serial.print(foundCount);
  const uint8_t printedCount = foundCount < sizeof(found) ? foundCount : sizeof(found);
  for (uint8_t index = 0; index < printedCount; ++index) {
    Serial.print(F("\ti2c_"));
    Serial.print(sensorId);
    Serial.print(F("_addr_"));
    Serial.print(index);
    Serial.print(F(":"));
    Serial.print(found[index]);
  }
  Serial.println();
}

void printI2cScan() {
  printI2cScanFor('A', Wire);
  printI2cScanFor('B', loadCellWireB);
}

bool resetNau7802() {
  if (!setBit(kRegPuCtrl, kPuCtrlRr)) {
    return false;
  }
  delay(1);
  return clearBit(kRegPuCtrl, kPuCtrlRr);
}

bool powerUpNau7802() {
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

bool setLdo(uint8_t ldoValue) {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl1, value)) {
    return false;
  }
  value &= 0b11000111;
  value |= (ldoValue & 0b111) << 3;
  return writeRegister(kRegCtrl1, value) && setBit(kRegPuCtrl, kPuCtrlAvdds);
}

bool setGain(uint8_t gainValue) {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl1, value)) {
    return false;
  }
  value &= 0b11111000;
  value |= gainValue & 0b111;
  return writeRegister(kRegCtrl1, value);
}

bool setSampleRate(uint8_t sampleRate) {
  uint8_t value = 0;
  if (!readRegister(kRegCtrl2, value)) {
    return false;
  }
  value &= 0b10001111;
  value |= (sampleRate & 0b111) << 4;
  return writeRegister(kRegCtrl2, value);
}

bool calibrateNau7802() {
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

bool beginNau7802() {
  if (!i2cDeviceResponds(kNau7802Address)) {
    return false;
  }

  bool ok = resetNau7802();
  ok = ok && powerUpNau7802();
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
  ok = ok && calibrateNau7802();
  return ok;
}

bool checkReadingAvailable(bool& ready) {
  ready = false;
  return getBit(kRegPuCtrl, kPuCtrlCr, ready);
}

bool readRawReading(int32_t& reading) {
  Wire.beginTransmission(kNau7802Address);
  Wire.write(kRegAdcoB2);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  if (Wire.requestFrom(kNau7802Address, static_cast<uint8_t>(3)) != 3) {
    return false;
  }

  uint32_t value = static_cast<uint32_t>(Wire.read()) << 16;
  value |= static_cast<uint32_t>(Wire.read()) << 8;
  value |= static_cast<uint32_t>(Wire.read());
  if ((value & 0x800000) != 0) {
    value |= 0xFF000000;
  }
  reading = static_cast<int32_t>(value);
  return true;
}

bool averageReading(uint8_t sampleCount, uint16_t timeoutMs, int32_t& average) {
  int64_t total = 0;
  uint8_t samples = 0;
  const uint32_t startMs = millis();

  while (samples < sampleCount && millis() - startMs < timeoutMs) {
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
    ++samples;
  }

  if (samples == 0) {
    return false;
  }

  average = static_cast<int32_t>(total / samples);
  return true;
}

void updateTouchDetection(int32_t delta,
                          float filtered,
                          uint32_t nowMs,
                          int32_t& sampleDiff,
                          int32_t& spikeCounts,
                          int32_t& impulseCounts,
                          int32_t& touchSignalCounts,
                          int32_t& dynamicThreshold,
                          bool& touchActive,
                          bool& touchEvent) {
  const int32_t adaptiveThreshold =
      static_cast<int32_t>(spikeNoiseCounts * kTouchNoiseMultiplier);
  dynamicThreshold =
      adaptiveThreshold > touchThresholdCounts ? adaptiveThreshold : touchThresholdCounts;

  sampleDiff = 0;
  spikeCounts = 0;
  impulseCounts = absoluteCounts(static_cast<int32_t>(static_cast<float>(delta) - filtered));
  touchSignalCounts = impulseCounts;
  touchEvent = false;

  if (!havePreviousDelta) {
    havePreviousDelta = true;
    previousDelta = delta;
    touchActive = touchHoldActive(nowMs);
    return;
  }

  sampleDiff = delta - previousDelta;
  spikeCounts = absoluteCounts(sampleDiff);
  touchSignalCounts = spikeCounts > impulseCounts ? spikeCounts : impulseCounts;
  const bool signalOverThreshold = touchSignalCounts >= dynamicThreshold;
  const int32_t releaseThreshold = static_cast<int32_t>(dynamicThreshold * kTouchReleaseFraction);
  const bool signalQuiet = touchSignalCounts < releaseThreshold;

  if (signalQuiet) {
    if (touchQuietSinceMs == 0) {
      touchQuietSinceMs = nowMs;
    }
    if (!touchArmed && timeReached(nowMs, touchBlockedUntilMs) &&
        static_cast<int32_t>(nowMs - touchQuietSinceMs) >= kTouchReleaseQuietMs) {
      touchArmed = true;
    }
  } else {
    touchQuietSinceMs = 0;
  }

  touchEvent = signalOverThreshold && touchArmed && timeReached(nowMs, touchBlockedUntilMs);

  if (touchEvent) {
    touchUntilMs = nowMs + kTouchHoldMs;
    touchBlockedUntilMs = nowMs + kTouchCooldownMs;
    touchQuietSinceMs = 0;
    touchArmed = false;
    ++touchCount;
  } else if (signalOverThreshold) {
    touchUntilMs = nowMs + kTouchHoldMs;
  }

  touchActive = touchHoldActive(nowMs);
  if (!touchEvent && !touchActive) {
    spikeNoiseCounts += (static_cast<float>(touchSignalCounts) - spikeNoiseCounts) * kSpikeNoiseAlpha;
  }

  previousDelta = delta;
}

void printConfig() {
  uint8_t revision = 0;
  readRegister(kRegDeviceRev, revision);
  uint8_t ctrl2 = 0;
  readRegister(kRegCtrl2, ctrl2);

  Serial.print(F("config:mode_id:4"));
  Serial.print(F("\tbaud:"));
  Serial.print(kSerialBaud);
  Serial.print(F("\tsda_pin:"));
  Serial.print(kLoadCellSdaPin);
  Serial.print(F("\tscl_pin:"));
  Serial.print(kLoadCellSclPin);
  Serial.print(F("\tsensor_A_sda_pin:"));
  Serial.print(kLoadCellASdaPin);
  Serial.print(F("\tsensor_A_scl_pin:"));
  Serial.print(kLoadCellASclPin);
  Serial.print(F("\tsensor_B_sda_pin:"));
  Serial.print(kLoadCellBSdaPin);
  Serial.print(F("\tsensor_B_scl_pin:"));
  Serial.print(kLoadCellBSclPin);
  Serial.print(F("\ti2c_clock:"));
  Serial.print(kI2cClockHz);
  Serial.print(F("\ti2c_addr:"));
  Serial.print(kNau7802Address);
  Serial.print(F("\tsample_hz:80"));
  Serial.print(F("\ttelemetry_ms:"));
  Serial.print(kTelemetryIntervalMs);
  Serial.print(F("\tadc_bits:24"));
  Serial.print(F("\ttouch_threshold:"));
  Serial.print(touchThresholdCounts);
  Serial.print(F("\ttouch_threshold_gf:"));
  Serial.print(touchThresholdCounts / fabsf(loadCellScaleA()), 2);
  Serial.print(F("\tforce_unit_gf:1"));
  Serial.print(F("\tcalibration_saved_A:"));
  Serial.print(loadCellCalibrationIsSaved('A') ? 1 : 0);
  Serial.print(F("\tcalibration_saved_B:"));
  Serial.print(loadCellCalibrationIsSaved('B') ? 1 : 0);
  Serial.print(F("\tscale_saved_A:"));
  Serial.print(loadCellScaleIsSaved('A') ? 1 : 0);
  Serial.print(F("\tscale_saved_B:"));
  Serial.print(loadCellScaleIsSaved('B') ? 1 : 0);
  Serial.print(F("\tzero_saved_A:"));
  Serial.print(loadCellZeroIsSaved('A') ? 1 : 0);
  Serial.print(F("\tzero_saved_B:"));
  Serial.print(loadCellZeroIsSaved('B') ? 1 : 0);
  Serial.print(F("\ttouch_hold_ms:"));
  Serial.print(kTouchHoldMs);
  Serial.print(F("\ttouch_cooldown_ms:"));
  Serial.print(kTouchCooldownMs);
  Serial.print(F("\tmax_read_failures:"));
  Serial.print(kMaxConsecutiveReadFailures);
  Serial.print(F("\tctrl2:"));
  Serial.print(ctrl2);
  Serial.print(F("\tdevice_rev:"));
  Serial.print(revision & 0x0F);
  Serial.print(F("\tcounts_per_force_A:"));
  Serial.print(loadCellScaleA(), 3);
  Serial.print(F("\tcounts_per_force_B:"));
  Serial.println(loadCellScaleB(), 3);
}

void printHelp() {
  Serial.println(F("SpiRobs load-cell plotter mode"));
  Serial.println(F("Motor outputs are disabled in this firmware mode."));
  Serial.print(F("Load cell A SDA GPIO"));
  Serial.print(kLoadCellASdaPin);
  Serial.print(F(" SCL GPIO"));
  Serial.println(kLoadCellASclPin);
  Serial.print(F("Load cell B SDA GPIO"));
  Serial.print(kLoadCellBSdaPin);
  Serial.print(F(" SCL GPIO"));
  Serial.println(kLoadCellBSclPin);
  Serial.println(F("Commands:"));
  Serial.println(F("  tare  set both current load-cell readings as zero"));
  Serial.println(F("  calibrate A 100  calibrate A with a known 100 gf force"));
  Serial.println(F("  calibrate B 100  calibrate B independently in gf"));
  Serial.println(F("  threshold 50  set the touch spike threshold to 50 gf"));
  Serial.println(F("  scan  print detected I2C addresses on both buses"));
  Serial.println(F("  ?     print config and help"));
}

void printLoadCellStatus(char sensorId, const LoadCellSensor& sensor) {
  const LoadCellSample sample = sensor.lastSample();
  Serial.print(F("load_cell_"));
  Serial.print(sensorId);
  Serial.print(F("_status:"));
  Serial.print(sensor.connected() ? 1 : 0);
  Serial.print(F("\tsda_pin:"));
  Serial.print(sensor.sdaPin());
  Serial.print(F("\tscl_pin:"));
  Serial.print(sensor.sclPin());
  Serial.print(F("\tzero_raw:"));
  Serial.print(sample.zeroCounts);
  Serial.print(F("\tmissed_samples:"));
  Serial.print(sample.missedSamples);
  Serial.print(F("\treconnect_count:"));
  Serial.println(sample.reconnectCount);
}

void printSampleFields(char sensorId, const LoadCellSample& sample) {
  Serial.print(F("\tload_ready_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.connected ? 1 : 0);
  Serial.print(F("\tload_valid_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.valid ? 1 : 0);
  Serial.print(F("\tload_raw_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.rawCounts);
  Serial.print(F("\tload_delta_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.deltaCounts);
  Serial.print(F("\tload_filtered_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.filteredCounts, 1);
  Serial.print(F("\tzero_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.zeroCounts);
  Serial.print(F("\tmissed_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.missedSamples);
  Serial.print(F("\treconnect_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.reconnectCount);
}

void printNotReadyLine(uint32_t nowMs, const LoadCellSample& sampleB) {
  Serial.print(F("mode_id:4"));
  Serial.print(F("\tt_ms:"));
  Serial.print(nowMs);
  Serial.print(F("\tready:0"));
  Serial.print(F("\ti2c_addr:"));
  Serial.print(kNau7802Address);
  Serial.print(F("\tload_raw:0\tload_delta:0\tload_filtered:0"));
  Serial.print(F("\tload_ready_A:0\tload_valid_A:0\tload_raw_A:0\tload_delta_A:0\tload_filtered_A:0.0"));
  Serial.print(F("\tzero_A:"));
  Serial.print(zeroOffset);
  printSampleFields('B', sampleB);
  Serial.print(F("\tload_spike:0\ttouch:0\ttouch_event:0\ttouch_threshold:"));
  Serial.print(touchThresholdCounts);
  Serial.print(F("\treconnect_count:"));
  Serial.println(reconnectCount);
}

void printTelemetryLine(int32_t rawReading, uint32_t nowMs, const LoadCellSample& sampleB) {
  const uint32_t sampleDtMs = lastSampleMs == 0 ? 0 : nowMs - lastSampleMs;
  const int32_t delta = rawReading - zeroOffset;
  if (!haveFiltered) {
    filteredDelta = static_cast<float>(delta);
    haveFiltered = true;
  } else {
    filteredDelta += (static_cast<float>(delta) - filteredDelta) * kFilterAlpha;
  }

  int32_t sampleDiff = 0;
  int32_t spikeCounts = 0;
  int32_t impulseCounts = 0;
  int32_t touchSignalCounts = 0;
  int32_t dynamicThreshold = touchThresholdCounts;
  bool touchActive = false;
  bool touchEvent = false;
  updateTouchDetection(delta,
                       filteredDelta,
                       nowMs,
                       sampleDiff,
                       spikeCounts,
                       impulseCounts,
                       touchSignalCounts,
                       dynamicThreshold,
                       touchActive,
                       touchEvent);

  Serial.print(F("mode_id:4"));
  Serial.print(F("\tt_ms:"));
  Serial.print(nowMs);
  Serial.print(F("\tdt_ms:"));
  Serial.print(sampleDtMs);
  Serial.print(F("\tload_raw:"));
  Serial.print(rawReading);
  Serial.print(F("\tload_delta:"));
  Serial.print(delta);
  Serial.print(F("\tload_filtered:"));
  Serial.print(filteredDelta, 1);
  Serial.print(F("\tload_ready_A:1"));
  Serial.print(F("\tload_valid_A:1"));
  Serial.print(F("\tload_raw_A:"));
  Serial.print(rawReading);
  Serial.print(F("\tload_delta_A:"));
  Serial.print(delta);
  Serial.print(F("\tload_filtered_A:"));
  Serial.print(filteredDelta, 1);
  Serial.print(F("\tforce_A:"));
  Serial.print(filteredDelta / loadCellScaleA(), 4);
  Serial.print(F("\tunfiltered_force_A:"));
  Serial.print(static_cast<float>(delta) / loadCellScaleA(), 4);
  Serial.print(F("\tzero_A:"));
  Serial.print(zeroOffset);
  printSampleFields('B', sampleB);
  Serial.print(F("\tforce_B:"));
  Serial.print(sampleB.filteredCounts / loadCellScaleB(), 4);
  Serial.print(F("\tunfiltered_force_B:"));
  Serial.print(static_cast<float>(sampleB.deltaCounts) / loadCellScaleB(), 4);
  Serial.print(F("\tcounts_per_force_A:"));
  Serial.print(loadCellScaleA(), 3);
  Serial.print(F("\tcounts_per_force_B:"));
  Serial.print(loadCellScaleB(), 3);
  Serial.print(F("\ttouch_signal:"));
  Serial.print(touchSignalCounts);
  Serial.print(F("\ttouch_threshold:"));
  Serial.print(dynamicThreshold);
  Serial.print(F("\ttouch_signal_gf:"));
  Serial.print(static_cast<float>(touchSignalCounts) / fabsf(loadCellScaleA()), 2);
  Serial.print(F("\ttouch_threshold_gf:"));
  Serial.print(static_cast<float>(dynamicThreshold) / fabsf(loadCellScaleA()), 2);
  Serial.print(F("\ttouch_armed:"));
  Serial.print(touchArmed ? 1 : 0);
  Serial.print(F("\ttouch:"));
  Serial.print(touchActive ? 1 : 0);
  Serial.print(F("\ttouch_event:"));
  Serial.print(touchEvent ? 1 : 0);
  Serial.print(F("\ttouch_count:"));
  Serial.print(touchCount);
  Serial.print(F("\tmissed_samples:"));
  Serial.print(missedSampleCount);
  Serial.print(F("\treconnect_count:"));
  Serial.print(reconnectCount);
  Serial.print(F("\tsample_count:"));
  Serial.println(sampleCount + 1);
}

void printHealth(uint32_t nowMs) {
  if (nowMs - lastHealthMs < kHealthIntervalMs) {
    return;
  }
  lastHealthMs = nowMs;

  Serial.print(F("health:1"));
  Serial.print(F("\tt_ms:"));
  Serial.print(nowMs);
  Serial.print(F("\tzero_raw:"));
  Serial.print(zeroOffset);
  Serial.print(F("\tread_failures:"));
  Serial.print(consecutiveReadFailures);
  Serial.print(F("\tmissed_samples:"));
  Serial.print(missedSampleCount);
  Serial.print(F("\treconnect_count:"));
  Serial.print(reconnectCount);
  printSampleFields('B', latestSampleB);
  Serial.println();
}

void printGapStatus(uint32_t nowMs, const __FlashStringHelper* reason) {
  if (nowMs - lastGapStatusMs < kGapStatusIntervalMs) {
    return;
  }

  lastGapStatusMs = nowMs;
  Serial.print(F("sample_gap:1\treason:"));
  Serial.print(reason);
  Serial.print(F("\tread_failures:"));
  Serial.print(consecutiveReadFailures);
  Serial.print(F("\tmissed_samples:"));
  Serial.print(missedSampleCount);
  Serial.print(F("\treconnect_count:"));
  Serial.println(reconnectCount);
}

void tareLoadCell() {
  bool tareA = false;
  int32_t average = 0;
  if (loadCellReady && averageReading(16, 1000, average)) {
    zeroOffset = average;
    haveZeroOffset = true;
    haveFiltered = false;
    filteredDelta = 0.0f;
    resetTouchDetector(true);
    tareA = true;
  }

  const bool tareB = loadCellB.tare();
  latestSampleB = loadCellB.lastSample();
  const bool savedA = tareA && saveLoadCellZero('A', zeroOffset);
  const bool savedB = tareB && saveLoadCellZero('B', latestSampleB.zeroCounts);

  Serial.print(F("tare_status:"));
  Serial.print(tareA && tareB && savedA && savedB ? 1 : 0);
  Serial.print(F("\tA:"));
  Serial.print(tareA ? 1 : 0);
  Serial.print(F("\tB:"));
  Serial.print(tareB ? 1 : 0);
  Serial.print(F("\tzero_raw:"));
  Serial.print(zeroOffset);
  Serial.print(F("\tzero_A:"));
  Serial.print(zeroOffset);
  Serial.print(F("\tzero_B:"));
  Serial.print(latestSampleB.zeroCounts);
  Serial.print(F("\tzero_saved_A:"));
  Serial.print(savedA ? 1 : 0);
  Serial.print(F("\tzero_saved_B:"));
  Serial.print(savedB ? 1 : 0);
  Serial.print(F("\tcalibration_saved_A:"));
  Serial.print(loadCellCalibrationIsSaved('A') ? 1 : 0);
  Serial.print(F("\tcalibration_saved_B:"));
  Serial.println(loadCellCalibrationIsSaved('B') ? 1 : 0);
}

void calibrateLoadCell(char sensorId, float referenceForce) {
  if (!isfinite(referenceForce) || referenceForce <= 0.0f) {
    Serial.println(F("calibration_status:0\treason:invalid_reference"));
    return;
  }

  int32_t average = 0;
  int32_t zero = 0;
  bool measured = false;
  if (sensorId == 'A' || sensorId == 'a') {
    measured = loadCellReady && averageReading(24, 1500, average);
    zero = zeroOffset;
    sensorId = 'A';
  } else if (sensorId == 'B' || sensorId == 'b') {
    measured = loadCellB.averageRaw(24, 1500, average);
    zero = loadCellB.lastSample().zeroCounts;
    sensorId = 'B';
  } else {
    Serial.println(F("calibration_status:0\treason:invalid_sensor"));
    return;
  }

  if (!measured) {
    Serial.print(F("calibration_status:0\tsensor:"));
    Serial.print(sensorId);
    Serial.println(F("\treason:read_failed"));
    return;
  }

  const float signedSpanCounts = static_cast<float>(average) - static_cast<float>(zero);
  if (fabsf(signedSpanCounts) < kMinimumCalibrationSpanCounts) {
    Serial.print(F("calibration_status:0\tsensor:"));
    Serial.print(sensorId);
    Serial.print(F("\treason:span_too_small\tspan_counts:"));
    Serial.println(signedSpanCounts, 1);
    return;
  }

  const float scale = signedSpanCounts / referenceForce;
  if (!saveLoadCellScale(sensorId, scale)) {
    Serial.print(F("calibration_status:0\tsensor:"));
    Serial.print(sensorId);
    Serial.println(F("\treason:save_failed"));
    return;
  }

  Serial.print(F("calibration_status:1\tsensor:"));
  Serial.print(sensorId);
  Serial.print(F("\treference_force_gf:"));
  Serial.print(referenceForce, 4);
  Serial.print(F("\tspan_counts:"));
  Serial.print(signedSpanCounts, 1);
  Serial.print(F("\tcounts_per_force_A:"));
  Serial.print(loadCellScaleA(), 3);
  Serial.print(F("\tcounts_per_force_B:"));
  Serial.print(loadCellScaleB(), 3);
  Serial.print(F("\tcalibration_saved_A:"));
  Serial.print(loadCellCalibrationIsSaved('A') ? 1 : 0);
  Serial.print(F("\tcalibration_saved_B:"));
  Serial.println(loadCellCalibrationIsSaved('B') ? 1 : 0);
}

bool processCalibrationCommand(char* command) {
  char* args = nullptr;
  if (strncmp(command, "calibrate", 9) == 0) {
    args = command + 9;
  } else if (strncmp(command, "cal", 3) == 0) {
    args = command + 3;
  } else {
    return false;
  }

  while (*args == ' ' || *args == '\t') {
    ++args;
  }
  const char sensorId = *args;
  if (*args != '\0') {
    ++args;
  }
  while (*args == ' ' || *args == '\t') {
    ++args;
  }

  char* end = nullptr;
  const float referenceForce = strtof(args, &end);
  if (end == args) {
    Serial.println(F("calibration_status:0\treason:invalid_reference"));
    return true;
  }

  calibrateLoadCell(sensorId, referenceForce);
  return true;
}

bool processThresholdCommand(char* command) {
  char* valueText = nullptr;
  if (strncmp(command, "threshold", 9) == 0) {
    valueText = command + 9;
  } else if (strncmp(command, "th", 2) == 0) {
    valueText = command + 2;
  }

  if (valueText == nullptr) {
    return false;
  }

  while (*valueText == ' ' || *valueText == '\t') {
    ++valueText;
  }

  char* end = nullptr;
  const float requestedThresholdGf = strtof(valueText, &end);
  if (end == valueText) {
    Serial.println(F("touch_threshold_status:0"));
    return true;
  }

  const long requestedThresholdCounts = lroundf(requestedThresholdGf * fabsf(loadCellScaleA()));
  touchThresholdCounts = clampTouchThreshold(requestedThresholdCounts);
  resetTouchDetector(false);
  Serial.print(F("touch_threshold_status:1\ttouch_threshold:"));
  Serial.print(touchThresholdCounts);
  Serial.print(F("\ttouch_threshold_gf:"));
  Serial.println(touchThresholdCounts / fabsf(loadCellScaleA()), 2);
  return true;
}

void processCommand(char* command) {
  while (*command == ' ' || *command == '\t') {
    ++command;
  }

  if (*command == '\0') {
    return;
  }

  if (strcmp(command, "?") == 0 || strcmp(command, "help") == 0) {
    printHelp();
    printConfig();
    return;
  }

  if (strcmp(command, "scan") == 0) {
    printI2cScan();
    return;
  }

  if (strcmp(command, "tare") == 0 || strcmp(command, "zero") == 0) {
    tareLoadCell();
    return;
  }

  if (processCalibrationCommand(command)) {
    return;
  }

  if (processThresholdCommand(command)) {
    return;
  }

  Serial.println(F("unknown_command:1"));
}

void pollSerialCommands() {
  while (Serial.available() > 0) {
    const char ch = static_cast<char>(Serial.read());
    if (ch == '\r') {
      continue;
    }

    if (ch == '\n') {
      commandBuffer[commandLength] = '\0';
      processCommand(commandBuffer);
      commandLength = 0;
      continue;
    }

    if (commandLength < sizeof(commandBuffer) - 1) {
      commandBuffer[commandLength++] = ch;
    }
  }
}

void tryConnectLoadCell() {
  const bool addressResponds = i2cDeviceResponds(kNau7802Address);
  loadCellReady = addressResponds && beginNau7802();
  haveFiltered = false;
  resetTouchDetector(false);
  resetReadHealth();

  if (loadCellReady) {
    int32_t average = 0;
    if (!haveZeroOffset && averageReading(8, 1000, average)) {
      zeroOffset = average;
      haveZeroOffset = true;
    }
    Serial.print(F("load_cell_status:1\tload_cell_A_status:1\tzero_raw:"));
    Serial.println(zeroOffset);
    consecutiveReadFailures = 0;
    lastSampleMs = millis();
    printConfig();
  } else {
    Serial.print(F("load_cell_status:0\tload_cell_A_status:0\treason:"));
    Serial.println(addressResponds ? F("init_failed") : F("no_ack"));
    printI2cScan();
  }
}

void reconnectLoadCellB(uint32_t nowMs) {
  if (loadCellB.connected() || nowMs - lastReconnectBMs < kReconnectIntervalMs) {
    return;
  }

  lastReconnectBMs = nowMs;
  loadCellB.reconnect();
  latestSampleB = loadCellB.lastSample();
  printLoadCellStatus('B', loadCellB);
}

}  // namespace

void setup() {
  Serial.begin(kSerialBaud);
  delay(200);

  beginLoadCellCalibration();
  zeroOffset = loadCellZeroA();
  haveZeroOffset = true;
  loadCellB.setZeroCounts(loadCellZeroB());

  holdMotorPinsDisabled();
  Wire.begin(kLoadCellSdaPin, kLoadCellSclPin);
  Wire.setClock(kI2cClockHz);
  Wire.setTimeOut(20);
  loadCellB.begin();
  latestSampleB = loadCellB.lastSample();

  printHelp();
  tryConnectLoadCell();
  printLoadCellStatus('B', loadCellB);
  lastReconnectBMs = millis();
}

void loop() {
  holdMotorPinsDisabled();
  pollSerialCommands();

  const uint32_t nowMs = millis();
  reconnectLoadCellB(nowMs);
  printHealth(nowMs);

  if (nowMs - lastTelemetryMs < kTelemetryIntervalMs) {
    return;
  }
  lastTelemetryMs = nowMs;
  latestSampleB = loadCellB.readSample();

  if (!loadCellReady) {
    if (nowMs - lastReconnectMs >= kReconnectIntervalMs) {
      lastReconnectMs = nowMs;
      tryConnectLoadCell();
    }

    if (!loadCellReady) {
      printNotReadyLine(nowMs, latestSampleB);
    }
    return;
  }

  bool ready = false;
  if (!checkReadingAvailable(ready)) {
    markReadFailure(F("ready_read"));
    return;
  }
  if (!ready) {
    ++missedSampleCount;
    printGapStatus(nowMs, F("not_ready"));
    return;
  }
  int32_t rawReading = 0;
  if (!readRawReading(rawReading)) {
    markReadFailure(F("adc_read"));
    return;
  }

  printTelemetryLine(rawReading, nowMs, latestSampleB);
  markSampleOk(nowMs);
}

}  // namespace spirobs::load_cell_plotter_mode
