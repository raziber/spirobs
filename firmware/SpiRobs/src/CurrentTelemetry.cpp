#include "CurrentTelemetry.h"

#include "NetworkConsole.h"

#define Serial spirobs::networkConsole()

#include <Arduino.h>

namespace spirobs {

void printCurrentSample(const CurrentSample& sample) {
  Serial.print(F("raw_A:"));
  Serial.print(sample.rawA, 3);

  Serial.print(F("\tfiltered_A:"));
  Serial.print(sample.filteredA, 3);

  Serial.print(F("\tabs_A:"));
  Serial.println(sample.absA, 3);
}

void printCurrentSample(char sensorId, const CurrentSample& sample) {
  Serial.print(F("raw_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.rawA, 3);

  Serial.print(F("\tfiltered_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.filteredA, 3);

  Serial.print(F("\tabs_"));
  Serial.print(sensorId);
  Serial.print(F(":"));
  Serial.print(sample.absA, 3);
}

}  // namespace spirobs
