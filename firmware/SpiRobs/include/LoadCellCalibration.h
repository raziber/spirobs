#pragma once

#include <Arduino.h>

namespace spirobs {

// Loads the two independently stored scale factors from ESP32 NVS. Call once
// during setup before converting load-cell counts to force units.
void beginLoadCellCalibration();

float loadCellScaleA();
float loadCellScaleB();
int32_t loadCellZeroA();
int32_t loadCellZeroB();

// Stores a positive counts-per-force-unit factor for sensor A or B.
bool saveLoadCellScale(char sensorId, float countsPerForceUnit);
bool saveLoadCellZero(char sensorId, int32_t zeroCounts);

}  // namespace spirobs
