#include "LoadCellCalibration.h"

#include <Preferences.h>
#include <math.h>

#include "SpiRobsConfig.h"

namespace spirobs {
namespace {

constexpr char kPreferencesNamespace[] = "spirobs_load";
constexpr char kScaleAKey[] = "scaleA";
constexpr char kScaleBKey[] = "scaleB";
constexpr char kScaleVersionAKey[] = "scaleVerA";
constexpr char kScaleVersionBKey[] = "scaleVerB";
constexpr char kZeroAKey[] = "zeroA";
constexpr char kZeroBKey[] = "zeroB";
constexpr uint8_t kSignedGramForceScaleVersion = 2;
constexpr float kMinimumScale = 1.0f;
constexpr float kMaximumScale = 100000000.0f;
constexpr int32_t kMinimumRawCount = -8388608;
constexpr int32_t kMaximumRawCount = 8388607;

Preferences preferences;
float scaleA = kLoadCellCountsPerGramForceA;
float scaleB = kLoadCellCountsPerGramForceB;
int32_t zeroA = kLoadCellZeroCountsA;
int32_t zeroB = kLoadCellZeroCountsB;
bool preferencesReady = false;
bool scaleASaved = false;
bool scaleBSaved = false;
bool zeroASaved = false;
bool zeroBSaved = false;

bool validScale(float value) {
  const float magnitude = fabsf(value);
  return isfinite(value) && magnitude >= kMinimumScale && magnitude <= kMaximumScale;
}

bool validZero(int32_t value) {
  return value >= kMinimumRawCount && value <= kMaximumRawCount;
}

}  // namespace

void beginLoadCellCalibration() {
  preferencesReady = preferences.begin(kPreferencesNamespace, false);
  if (!preferencesReady) {
    return;
  }

  scaleASaved = preferences.isKey(kScaleAKey) &&
                preferences.getUChar(kScaleVersionAKey, 0) == kSignedGramForceScaleVersion;
  scaleBSaved = preferences.isKey(kScaleBKey) &&
                preferences.getUChar(kScaleVersionBKey, 0) == kSignedGramForceScaleVersion;
  zeroASaved = preferences.isKey(kZeroAKey);
  zeroBSaved = preferences.isKey(kZeroBKey);

  const float storedA = preferences.getFloat(kScaleAKey, kLoadCellCountsPerGramForceA);
  const float storedB = preferences.getFloat(kScaleBKey, kLoadCellCountsPerGramForceB);
  scaleASaved = scaleASaved && validScale(storedA);
  scaleBSaved = scaleBSaved && validScale(storedB);
  scaleA = scaleASaved ? storedA : kLoadCellCountsPerGramForceA;
  scaleB = scaleBSaved ? storedB : kLoadCellCountsPerGramForceB;
  const int32_t storedZeroA = preferences.getInt(kZeroAKey, kLoadCellZeroCountsA);
  const int32_t storedZeroB = preferences.getInt(kZeroBKey, kLoadCellZeroCountsB);
  zeroASaved = zeroASaved && validZero(storedZeroA);
  zeroBSaved = zeroBSaved && validZero(storedZeroB);
  zeroA = zeroASaved ? storedZeroA : kLoadCellZeroCountsA;
  zeroB = zeroBSaved ? storedZeroB : kLoadCellZeroCountsB;
}

float loadCellScaleA() {
  return scaleA;
}

float loadCellScaleB() {
  return scaleB;
}

int32_t loadCellZeroA() {
  return zeroA;
}

int32_t loadCellZeroB() {
  return zeroB;
}

bool loadCellScaleIsSaved(char sensorId) {
  return sensorId == 'A' || sensorId == 'a' ? scaleASaved
       : sensorId == 'B' || sensorId == 'b' ? scaleBSaved
                                            : false;
}

bool loadCellZeroIsSaved(char sensorId) {
  return sensorId == 'A' || sensorId == 'a' ? zeroASaved
       : sensorId == 'B' || sensorId == 'b' ? zeroBSaved
                                            : false;
}

bool loadCellCalibrationIsSaved(char sensorId) {
  return loadCellScaleIsSaved(sensorId) && loadCellZeroIsSaved(sensorId);
}

bool saveLoadCellScale(char sensorId, float countsPerGramForce) {
  if (!preferencesReady || !validScale(countsPerGramForce)) {
    return false;
  }

  if (sensorId == 'A' || sensorId == 'a') {
    if (preferences.putFloat(kScaleAKey, countsPerGramForce) != sizeof(float)) {
      return false;
    }
    if (preferences.putUChar(kScaleVersionAKey, kSignedGramForceScaleVersion) != sizeof(uint8_t)) {
      return false;
    }
    scaleA = countsPerGramForce;
    scaleASaved = true;
    return true;
  }

  if (sensorId == 'B' || sensorId == 'b') {
    if (preferences.putFloat(kScaleBKey, countsPerGramForce) != sizeof(float)) {
      return false;
    }
    if (preferences.putUChar(kScaleVersionBKey, kSignedGramForceScaleVersion) != sizeof(uint8_t)) {
      return false;
    }
    scaleB = countsPerGramForce;
    scaleBSaved = true;
    return true;
  }

  return false;
}

bool saveLoadCellZero(char sensorId, int32_t zeroCounts) {
  if (!preferencesReady || !validZero(zeroCounts)) {
    return false;
  }

  if (sensorId == 'A' || sensorId == 'a') {
    if (preferences.putInt(kZeroAKey, zeroCounts) != sizeof(int32_t)) {
      return false;
    }
    zeroA = zeroCounts;
    zeroASaved = true;
    return true;
  }

  if (sensorId == 'B' || sensorId == 'b') {
    if (preferences.putInt(kZeroBKey, zeroCounts) != sizeof(int32_t)) {
      return false;
    }
    zeroB = zeroCounts;
    zeroBSaved = true;
    return true;
  }

  return false;
}

}  // namespace spirobs
