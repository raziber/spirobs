#include <Arduino.h>

namespace {

constexpr uint32_t kPwmFrequency = 20000;
constexpr uint8_t kPwmResolutionBits = 8;
constexpr uint8_t kMaxDuty = (1 << kPwmResolutionBits) - 1;

constexpr uint8_t kLeftPwmPin = 25;
constexpr uint8_t kLeftDirPin = 26;
constexpr uint8_t kLeftPwmChannel = 0;

// Current sensor
constexpr uint8_t kCurrentSensePin = 34;       // D34 / GPIO34 / ADC1_CH6
constexpr float kCurrentSensitivity = 0.045f;  // 45 mV/A for ACS711 ±31A
constexpr float kCurrentFilterAlpha = 0.25f;   // lower = smoother, higher = faster

float gZeroVoltage = 1.65f;
float gFilteredCurrent = 0.0f;

void setLeftMotor(int speed) {
  int clamped = constrain(speed, -static_cast<int>(kMaxDuty), static_cast<int>(kMaxDuty));
  digitalWrite(kLeftDirPin, clamped >= 0 ? HIGH : LOW);
  ledcWrite(kLeftPwmChannel, abs(clamped));
}

float readCurrentVoltage() {
  int mv = analogReadMilliVolts(kCurrentSensePin);
  return mv / 1000.0f;
}

float readCurrentRawA() {
  float voltage = readCurrentVoltage();
  return (voltage - gZeroVoltage) / kCurrentSensitivity;
}

float updateCurrentFilter(float rawCurrent) {
  gFilteredCurrent = kCurrentFilterAlpha * rawCurrent + (1.0f - kCurrentFilterAlpha) * gFilteredCurrent;
  return gFilteredCurrent;
}

void calibrateCurrentZero() {
  Serial.println(F("Calibrating current sensor zero. Motor must be stopped."));

  setLeftMotor(0);
  delay(500);

  constexpr int samples = 1000;
  float sum = 0.0f;

  for (int i = 0; i < samples; i++) {
    sum += readCurrentVoltage();
    delay(2);
  }

  gZeroVoltage = sum / samples;

  Serial.print(F("Current zero voltage = "));
  Serial.print(gZeroVoltage, 4);
  Serial.println(F(" V"));
}

void printCurrent() {
  float rawCurrent = readCurrentRawA();
  float filteredCurrent = updateCurrentFilter(rawCurrent);

  // Good format for Arduino Serial Plotter
  Serial.print(F("raw_A:"));
  Serial.print(rawCurrent, 3);

  Serial.print(F("\tfiltered_A:"));
  Serial.print(filteredCurrent, 3);

  Serial.print(F("\tabs_A:"));
  Serial.println(abs(filteredCurrent), 3);
}

void runPhase(const char* label, int speed, uint32_t durationMs) {
  Serial.print(F("Phase: "));
  Serial.print(label);
  Serial.print(F(" speed="));
  Serial.println(speed);

  setLeftMotor(speed);

  uint32_t startTime = millis();

  while (millis() - startTime < durationMs) {
    printCurrent();
    delay(20);  // 50 Hz current display
  }
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println(F("ESP32 Pololu G2 single left motor test + ACS711 current sensor"));

  Serial.print(F("PWM pin: "));
  Serial.print(kLeftPwmPin);
  Serial.print(F(" DIR pin: "));
  Serial.println(kLeftDirPin);

  Serial.print(F("Current sense pin: GPIO"));
  Serial.println(kCurrentSensePin);

  pinMode(kLeftDirPin, OUTPUT);
  digitalWrite(kLeftDirPin, LOW);

  ledcSetup(kLeftPwmChannel, kPwmFrequency, kPwmResolutionBits);
  ledcAttachPin(kLeftPwmPin, kLeftPwmChannel);
  ledcWrite(kLeftPwmChannel, 0);

  analogReadResolution(12);
  analogSetPinAttenuation(kCurrentSensePin, ADC_11db);

  delay(500);

  calibrateCurrentZero();
}

void loop() {
  runPhase("stop", 0, 1000);
  runPhase("forward slow", 40, 2000);
  runPhase("stop", 0, 1000);
  runPhase("reverse slow", -40, 2000);
}
