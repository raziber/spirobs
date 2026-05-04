#include <Arduino.h>
#include <ax12.h>

#define MOTOR_F1 2
#define MOTOR_F2 3

// ---- tuning ----
const int MAX_FORCE = 250;     // keep low at first
const int SPEED     = 120;     // wheel-mode speed
const int STEP_MS   = 30;

// phase durations
const int PACKING_MS  = 3000;
const int REACHING_MS = 3000;
const int WRAPPING_MS = 3000;
const int GRASPING_MS = 3000;

// ----------------

void setWheelMode(int id) {
  ax12SetRegister(id, 24, 0);       // torque off
  delay(20);

  ax12SetRegister2(id, 6, 0);       // CW angle limit = 0
  delay(20);
  ax12SetRegister2(id, 8, 0);       // CCW angle limit = 0
  delay(20);

  ax12SetRegister(id, 24, 1);       // torque on
  delay(20);
}

void setForce(int id, int force) {
  force = constrain(force, 0, 1023);

  if (force == 0) {
    ax12SetRegister(id, 24, 0);     // zero force = limp
  } else {
    ax12SetRegister(id, 24, 1);
    ax12SetRegister2(id, 34, force); // Torque Limit
  }
}

void setMotorPull(int id, int force, bool reverse = false) {
  setForce(id, force);

  if (force == 0) {
    ax12SetRegister2(id, 32, 0);     // stop
    return;
  }

  int speedValue = reverse ? (1024 + SPEED) : SPEED;
  ax12SetRegister2(id, 32, speedValue);
}

void rampForces(int f1Start, int f1End, int f2Start, int f2End, int durationMs) {
  int steps = durationMs / STEP_MS;

  for (int i = 0; i <= steps; i++) {
    float t = (float)i / steps;

    int f1 = f1Start + (f1End - f1Start) * t;
    int f2 = f2Start + (f2End - f2Start) * t;

    setMotorPull(MOTOR_F1, f1);
    setMotorPull(MOTOR_F2, f2);

    delay(STEP_MS);
  }
}

void holdForces(int f1, int f2, int durationMs) {
  int steps = durationMs / STEP_MS;

  for (int i = 0; i < steps; i++) {
    setMotorPull(MOTOR_F1, f1);
    setMotorPull(MOTOR_F2, f2);
    delay(STEP_MS);
  }
}

void stopMotors() {
  ax12SetRegister2(MOTOR_F1, 32, 0);
  ax12SetRegister2(MOTOR_F2, 32, 0);

  setForce(MOTOR_F1, 0);
  setForce(MOTOR_F2, 0);
}

void setup() {
  delay(2000);

  setWheelMode(MOTOR_F1);
  setWheelMode(MOTOR_F2);

  stopMotors();
  delay(1000);
}

void loop() {
  // Packing:
  // F1 ramps up, F2 stays 0
  rampForces(
    0, MAX_FORCE * 0.45,
    0, 0,
    PACKING_MS
  );

  // Reaching:
  // F1 holds, F2 ramps up higher
  rampForces(
    MAX_FORCE * 0.45, MAX_FORCE * 0.45,
    0, MAX_FORCE * 0.75,
    REACHING_MS
  );

  // Wrapping:
  // F1 ramps down to 0, F2 holds
  rampForces(
    MAX_FORCE * 0.45, 0,
    MAX_FORCE * 0.75, MAX_FORCE * 0.75,
    WRAPPING_MS
  );

  // Grasping:
  // F1 stays 0, F2 ramps slightly higher
  rampForces(
    0, 0,
    MAX_FORCE * 0.75, MAX_FORCE,
    GRASPING_MS
  );

  holdForces(0, MAX_FORCE, 3000);

  stopMotors();
  delay(3000);
}