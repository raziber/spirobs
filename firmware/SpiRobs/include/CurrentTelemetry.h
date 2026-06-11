#pragma once

#include "CurrentSensor.h"

namespace spirobs {

void printCurrentSample(const CurrentSample& sample);
void printCurrentSample(char sensorId, const CurrentSample& sample);

}  // namespace spirobs
