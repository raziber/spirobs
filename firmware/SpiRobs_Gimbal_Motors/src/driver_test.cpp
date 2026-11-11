#include <Arduino.h>
#include <SimpleFOC.h>

constexpr float SUPPLY_VOLTAGE_V = 12.0f;
constexpr float TEST_VOLTAGE_V = 0.5f;
constexpr float TEST_SPEED_RAD_S = 2.0f;
constexpr uint32_t TEST_DURATION_MS = 3000;
constexpr int MOTOR_POLE_PAIRS = 7;

BLDCDriver3PWM testDriver(4, 5, 6, 7);
BLDCMotor testMotor(MOTOR_POLE_PAIRS);
bool configured = false;
bool running = false;
uint32_t startedMs = 0;

void stopTest() {
  running = false;
  testDriver.disable();
  digitalWrite(7, LOW);
  Serial.println("Stopped. Driver disabled.");
}

void setup() {
  pinMode(7, OUTPUT);
  digitalWrite(7, LOW);
  pinMode(13, OUTPUT);
  digitalWrite(13, LOW);
  Serial.begin(115200);
  delay(1000);
  Serial.println("Single-driver test: IN1=4 IN2=5 IN3=6 EN=7. No sensor used.");
  Serial.println("Check the suspect driver for shorts before connecting power or the ESP.");
  testDriver.voltage_power_supply = SUPPLY_VOLTAGE_V;
  testDriver.voltage_limit = SUPPLY_VOLTAGE_V;
  if (!testDriver.init()) {
    Serial.println("ERROR: PWM initialization failed.");
    stopTest();
    return;
  }
  testDriver.disable();
  testMotor.linkDriver(&testDriver);
  testMotor.controller = MotionControlType::velocity_openloop;
  testMotor.voltage_limit = TEST_VOLTAGE_V;
  testMotor.velocity_limit = TEST_SPEED_RAD_S;
  testMotor.init();
  if (testMotor.motor_status == FOCMotorStatus::motor_init_failed) {
    Serial.println("ERROR: motor software initialization failed.");
    stopTest();
    return;
  }
  testMotor.disable();
  configured = true;
  Serial.println("PWM configured; this does not confirm the physical driver works.");
  Serial.println("Send g for a 3-second spin at 0.5 V and 2 rad/s; x stops immediately.");
}

void loop() {
  while (Serial.available()) {
    const char command = static_cast<char>(Serial.read());
    if (command == 'x' || command == 'X') {
      stopTest();
    } else if (command == 'g' || command == 'G') {
      if (!configured) {
        Serial.println("Cannot start: PWM/motor initialization failed.");
      } else if (running) {
        Serial.println("Test already running; timer unchanged.");
      } else {
        testMotor.enable();
        startedMs = millis();
        running = true;
        Serial.println("Running brief test. No encoder or current measurement.");
      }
    }
  }
  if (!running) return;
  if (millis() - startedMs >= TEST_DURATION_MS) {
    stopTest();
    return;
  }
  // Open-loop velocity needs no sensor, alignment, or loopFOC().
  testMotor.move(TEST_SPEED_RAD_S);
}
