#include "LoadCellCalibration.h"

#include <Preferences.h>
#include <math.h>

#include "SpiRobsConfig.h"

namespace spirobs {
namespace {

constexpr char kPreferencesNamespace[] = "spirobs_load";
constexpr char kScaleAKey[] = "scaleA";
constexpr char kScaleBKey[] = "scaleB";
constexpr char kZeroAKey[] = "zeroA";
constexpr char kZeroBKey[] = "zeroB";
constexpr float kMinimumScale = 1.0f;
constexpr float kMaximumScale = 100000000.0f;
constexpr int32_t kMinimumRawCount = -8388608;
constexpr int32_t kMaximumRawCount = 8388607;

Preferences preferences;
float scaleA = kLoadCellCountsPerForceUnitA;
float scaleB = kLoadCellCountsPerForceUnitB;
int32_t zeroA = kLoadCellZeroCountsA;
int32_t zeroB = kLoadCellZeroCountsB;
bool preferencesReady = false;

bool validScale(float value) {
  return isfinite(value) && value >= kMinimumScale && value <= kMaximumScale;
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

  const float storedA = preferences.getFloat(kScaleAKey, kLoadCellCountsPerForceUnitA);
  const float storedB = preferences.getFloat(kScaleBKey, kLoadCellCountsPerForceUnitB);
  scaleA = validScale(storedA) ? storedA : kLoadCellCountsPerForceUnitA;
  scaleB = validScale(storedB) ? storedB : kLoadCellCountsPerForceUnitB;
  const int32_t storedZeroA = preferences.getInt(kZeroAKey, kLoadCellZeroCountsA);
  const int32_t storedZeroB = preferences.getInt(kZeroBKey, kLoadCellZeroCountsB);
  zeroA = validZero(storedZeroA) ? storedZeroA : kLoadCellZeroCountsA;
  zeroB = validZero(storedZeroB) ? storedZeroB : kLoadCellZeroCountsB;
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

bool saveLoadCellScale(char sensorId, float countsPerForceUnit) {
  if (!preferencesReady || !validScale(countsPerForceUnit)) {
    return false;
  }

  if (sensorId == 'A' || sensorId == 'a') {
    if (preferences.putFloat(kScaleAKey, countsPerForceUnit) != sizeof(float)) {
      return false;
    }
    scaleA = countsPerForceUnit;
    return true;
  }

  if (sensorId == 'B' || sensorId == 'b') {
    if (preferences.putFloat(kScaleBKey, countsPerForceUnit) != sizeof(float)) {
      return false;
    }
    scaleB = countsPerForceUnit;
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
    return true;
  }

  if (sensorId == 'B' || sensorId == 'b') {
    if (preferences.putInt(kZeroBKey, zeroCounts) != sizeof(int32_t)) {
      return false;
    }
    zeroB = zeroCounts;
    return true;
  }

  return false;
}

}  // namespace spirobs
