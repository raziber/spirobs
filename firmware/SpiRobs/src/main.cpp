#include <Arduino.h>
#include <ax12.h>

const uint8_t MOTOR_ID = 3;
const uint8_t REG_CW_ANGLE_LIMIT     = 6;
const uint8_t REG_CCW_ANGLE_LIMIT    = 8;
const uint8_t REG_TORQUE_ENABLE      = 24;
const uint8_t REG_TORQUE_CTRL_ENABLE = 70;
const uint8_t REG_GOAL_TORQUE        = 71;

void writeAndCheck(uint16_t cmd) {
  ax12SetRegister2(MOTOR_ID, REG_GOAL_TORQUE, cmd);
  delay(50);
  uint16_t readback = ax12GetRegister(MOTOR_ID, REG_GOAL_TORQUE, 2);
  Serial.print(F("Wrote: "));
  Serial.print(cmd);
  Serial.print(F("  Read back: "));
  Serial.println(readback);
}

void setup() {
  Serial.begin(115200);
  delay(2000);

  ax12SetRegister(MOTOR_ID, REG_TORQUE_ENABLE, 0);
  delay(20);
  ax12SetRegister2(MOTOR_ID, REG_CW_ANGLE_LIMIT, 0);
  delay(20);
  ax12SetRegister2(MOTOR_ID, REG_CCW_ANGLE_LIMIT, 0);
  delay(20);
  ax12SetRegister(MOTOR_ID, REG_TORQUE_CTRL_ENABLE, 1);
  delay(20);

  uint8_t tcEnable = ax12GetRegister(MOTOR_ID, REG_TORQUE_CTRL_ENABLE, 1);
  Serial.print(F("Torque Control Enable: "));
  Serial.println(tcEnable);

  writeAndCheck(0);
  delay(1000);
  writeAndCheck(50);
  delay(8000);
  writeAndCheck(100);
  delay(2000);
  writeAndCheck(200);
  delay(2000);
  writeAndCheck(0);
}

void loop() {}