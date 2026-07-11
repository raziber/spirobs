#pragma once

#include <Arduino.h>

namespace spirobs {

// Loads signed counts-per-gf scale factors and zero offsets from ESP32 NVS.
// Call once during setup before converting load-cell counts to gram-force.
void beginLoadCellCalibration();

float loadCellScaleA();
float loadCellScaleB();
int32_t loadCellZeroA();
int32_t loadCellZeroB();
bool loadCellScaleIsSaved(char sensorId);
bool loadCellZeroIsSaved(char sensorId);
bool loadCellCalibrationIsSaved(char sensorId);

// Stores signed counts-per-gf so tension converts positive even if the ADC
// count direction is negative for a particular load-cell installation.
bool saveLoadCellScale(char sensorId, float countsPerGramForce);
bool saveLoadCellZero(char sensorId, int32_t zeroCounts);

}  // namespace spirobs
