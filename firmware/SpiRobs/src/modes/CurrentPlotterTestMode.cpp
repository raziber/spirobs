#include "modes/CurrentPlotterTestMode.h"

#include <Arduino.h>

#include "CurrentSensor.h"
#include "CurrentTelemetry.h"
#include "MotorDriver.h"
#include "SpiRobsConfig.h"

namespace spirobs::current_plotter_test_mode {
namespace {

MotorDriver motor;
CurrentSensor current;

void printHardwareSummary() {
  Serial.println(F("ESP32 Pololu G2 single left motor test + ACS711 current sensor"));

  Serial.print(F("PWM pin: "));
  Serial.print(kLeftPwmPin);
  Serial.print(F(" DIR pin: "));
  Serial.println(kLeftDirPin);

  Serial.print(F("Current sense pin: GPIO"));
  Serial.println(kCurrentSensePin);
}

void calibrateCurrentZero() {
  Serial.println(F("Calibrating current sensor zero. Motor must be stopped."));

  motor.stop();
  delay(500);

  float zeroVoltage = current.calibrateZero();

  Serial.print(F("Current zero voltage = "));
  Serial.print(zeroVoltage, 4);
  Serial.println(F(" V"));
}

void runPhase(const char* label, int speed, uint32_t durationMs) {
  Serial.print(F("Phase: "));
  Serial.print(label);
  Serial.print(F(" speed="));
  Serial.println(speed);

  motor.setSpeed(speed);

  uint32_t startTime = millis();

  while (millis() - startTime < durationMs) {
    printCurrentSample(current.readSample());
    delay(20);  // 50 Hz current display
  }
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(1000);

  printHardwareSummary();

  motor.begin();
  current.begin();

  delay(500);
  calibrateCurrentZero();
}

void loop() {
  runPhase("stop", 0, 1000);
  runPhase("forward slow", 40, 2000);
  runPhase("stop", 0, 1000);
  runPhase("reverse slow", -40, 2000);
}

}  // namespace spirobs::current_plotter_test_mode
