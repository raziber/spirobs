#include "CurrentTelemetry.h"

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

}  // namespace spirobs
