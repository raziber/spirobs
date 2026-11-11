#include <Arduino.h>
#include <Wire.h>

constexpr int SDA_PIN = 8;
constexpr int SCL_PIN = 9;
constexpr uint8_t SENSOR_ADDRESS = 0x36;
constexpr uint8_t STATUS_REGISTER = 0x0B;
constexpr uint8_t RAW_ANGLE_REGISTER = 0x0C;
bool i2cReady = false;

bool probeSensor() {
  Wire.beginTransmission(SENSOR_ADDRESS);
  const uint8_t error = Wire.endTransmission(true);
  if (error != 0) {
    Serial.printf("Address 0x36: NO ACK, error=%u, SDA=%d SCL=%d\n",
                  error, digitalRead(SDA_PIN), digitalRead(SCL_PIN));
    return false;
  }
  return true;
}

bool readRegisters(uint8_t address, uint8_t* data, uint8_t count) {
  Wire.beginTransmission(SENSOR_ADDRESS);
  Wire.write(address);
  // Complete the register-pointer write before reading, so its error is explicit.
  const uint8_t error = Wire.endTransmission(true);
  if (error != 0) {
    Serial.printf("AS5600 not responding at 0x36 (I2C error %u). Check 3.3 V, GND, SDA=8, SCL=9.\n", error);
    return false;
  }
  const size_t received = Wire.requestFrom(SENSOR_ADDRESS, count);
  Serial.printf("Register 0x%02X response (%u/%u bytes):", address,
                static_cast<unsigned>(received), count);
  uint8_t copied = 0;
  while (Wire.available()) {
    const uint8_t byte = static_cast<uint8_t>(Wire.read());
    Serial.printf(" %02X", byte);
    if (copied < count) data[copied] = byte;
    ++copied;
  }
  if (copied == 0) Serial.print(" <no bytes>");
  Serial.println();
  if (received != count || copied != count) {
    Serial.println("Incomplete response; no angle will be reported.");
    return false;
  }
  return true;
}

void setup() {
  // Both driver enable pins stay LOW throughout this sensor-only sketch.
  pinMode(7, OUTPUT);
  digitalWrite(7, LOW);
  pinMode(13, OUTPUT);
  digitalWrite(13, LOW);
  Serial.begin(115200);
  delay(1000);
  Serial.println("AS5600 encoder-only test. Motor drivers disabled.");
  Serial.println("Use USB power, disconnect the 12 V motor supply and camera module.");
  i2cReady = Wire.begin(SDA_PIN, SCL_PIN, 100000);
  if (!i2cReady) {
    Serial.println("ERROR: I2C initialization failed.");
  }
  Wire.setTimeOut(50);
}

void loop() {
  if (!i2cReady) {
    delay(1000);
    return;
  }
  if (!probeSensor()) {
    delay(1000);
    return;
  }
  Serial.println("Address 0x36: ACK");
  uint8_t angleBytes[2];
  uint8_t status;
  if (!readRegisters(RAW_ANGLE_REGISTER, angleBytes, 2) ||
      !readRegisters(STATUS_REGISTER, &status, 1)) {
    delay(1000);
    return;
  }

  const uint16_t raw = ((static_cast<uint16_t>(angleBytes[0]) << 8) | angleBytes[1]) & 0x0FFF;
  const float degrees = raw * (360.0f / 4096.0f);
  const bool magnetDetected = (status & 0x20) != 0;
  const bool magnetTooWeak = (status & 0x10) != 0;
  const bool magnetTooStrong = (status & 0x08) != 0;
  Serial.printf("AS5600 responding: raw=%u angle=%.2f deg magnet=%s weak=%u strong=%u\n",
                raw, degrees, magnetDetected ? "detected" : "missing",
                magnetTooWeak, magnetTooStrong);
  Serial.printf(">encoder_deg:%.2f\n", degrees);
  delay(100);
}
