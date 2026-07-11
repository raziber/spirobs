#pragma once

#include <Arduino.h>

namespace spirobs {

class NetworkConsole : public Print {
 public:
  void begin(uint32_t baud) { Serial.begin(baud); }
  void begin(const char* hostname);
  void loop();

  int available();
  int read();
  void flush();

  size_t write(uint8_t value) override;
  size_t write(const uint8_t* buffer, size_t size) override;
  using Print::write;

  bool wifiConnected() const;
  const char* ipAddress() const;

 private:
  void startNetworkServices(const char* hostname);
  void queueCommand(const uint8_t* data, size_t size);
  void finishTelemetryLine();

  static constexpr size_t kCommandCapacity = 512;
  static constexpr size_t kTelemetryCapacity = 1024;
  uint8_t commandBuffer_[kCommandCapacity] = {};
  size_t commandHead_ = 0;
  size_t commandTail_ = 0;
  char telemetryLine_[kTelemetryCapacity] = {};
  size_t telemetryLength_ = 0;
  String ipAddress_ = "offline";
  String hostname_ = "spirobs";
  bool started_ = false;
  bool servicesReady_ = false;
};

NetworkConsole& networkConsole();

}  // namespace spirobs
