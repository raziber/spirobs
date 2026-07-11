#include "NetworkConsole.h"

#include <ArduinoOTA.h>
#include <WebSocketsServer.h>
#include <WiFi.h>

#if __has_include("WifiSecrets.h")
#include "WifiSecrets.h"
#endif

#ifndef SPIROBS_WIFI_SSID
#define SPIROBS_WIFI_SSID ""
#endif

#ifndef SPIROBS_WIFI_PASSWORD
#define SPIROBS_WIFI_PASSWORD ""
#endif

namespace spirobs {
namespace {

WebSocketsServer webSocket(81);
NetworkConsole consoleInstance;

}  // namespace

NetworkConsole& networkConsole() {
  return consoleInstance;
}

void NetworkConsole::begin(const char* hostname) {
  if (started_ || SPIROBS_WIFI_SSID[0] == '\0') {
    if (SPIROBS_WIFI_SSID[0] == '\0') {
      Serial.println(F("Wi-Fi disabled: create include/WifiSecrets.h from WifiSecrets.example.h"));
    }
    return;
  }

  started_ = true;
  hostname_ = hostname;
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(hostname);
  WiFi.begin(SPIROBS_WIFI_SSID, SPIROBS_WIFI_PASSWORD);

  Serial.print(F("Connecting to Wi-Fi"));
  const uint32_t deadline = millis() + 10000;
  while (WiFi.status() != WL_CONNECTED && static_cast<int32_t>(deadline - millis()) > 0) {
    delay(100);
    Serial.print('.');
  }
  Serial.println();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println(F("Wi-Fi connection timed out; USB serial remains available"));
    return;
  }

  startNetworkServices(hostname);
}

void NetworkConsole::startNetworkServices(const char* hostname) {
  if (servicesReady_) {
    return;
  }

  ipAddress_ = WiFi.localIP().toString();
  ArduinoOTA.setHostname(hostname);
  ArduinoOTA.onStart([]() {
    static const uint8_t stopCommand[] = {'s', 't', 'o', 'p', '\n'};
    consoleInstance.queueCommand(stopCommand, sizeof(stopCommand));
  });
  ArduinoOTA.begin();

  webSocket.begin();
  webSocket.onEvent([](uint8_t, WStype_t type, uint8_t* payload, size_t length) {
    if (type != WStype_TEXT && type != WStype_BIN) {
      return;
    }
    consoleInstance.queueCommand(payload, length);
    const uint8_t newline = '\n';
    consoleInstance.queueCommand(&newline, 1);
  });
  servicesReady_ = true;

  Serial.print(F("Wi-Fi ready: "));
  Serial.println(ipAddress_);
  Serial.print(F("OTA hostname: "));
  Serial.println(hostname);
  Serial.print(F("WebSocket: ws://"));
  Serial.print(ipAddress_);
  Serial.println(F(":81"));
}

void NetworkConsole::loop() {
  if (!started_ || WiFi.status() != WL_CONNECTED) {
    return;
  }
  if (!servicesReady_) {
    startNetworkServices(hostname_.c_str());
  }
  ArduinoOTA.handle();
  webSocket.loop();
}

int NetworkConsole::available() {
  const size_t queued = (commandHead_ + kCommandCapacity - commandTail_) % kCommandCapacity;
  return Serial.available() + static_cast<int>(queued);
}

int NetworkConsole::read() {
  if (Serial.available() > 0) {
    return Serial.read();
  }
  if (commandTail_ == commandHead_) {
    return -1;
  }
  const uint8_t value = commandBuffer_[commandTail_];
  commandTail_ = (commandTail_ + 1) % kCommandCapacity;
  return value;
}

void NetworkConsole::flush() {
  Serial.flush();
}

size_t NetworkConsole::write(uint8_t value) {
  Serial.write(value);
  if (value == '\n') {
    finishTelemetryLine();
  } else if (value != '\r' && telemetryLength_ + 1 < kTelemetryCapacity) {
    telemetryLine_[telemetryLength_++] = static_cast<char>(value);
  }
  return 1;
}

size_t NetworkConsole::write(const uint8_t* buffer, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    write(buffer[index]);
  }
  return size;
}

bool NetworkConsole::wifiConnected() const {
  return started_ && WiFi.status() == WL_CONNECTED;
}

const char* NetworkConsole::ipAddress() const {
  return ipAddress_.c_str();
}

void NetworkConsole::queueCommand(const uint8_t* data, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    const size_t next = (commandHead_ + 1) % kCommandCapacity;
    if (next == commandTail_) {
      break;
    }
    commandBuffer_[commandHead_] = data[index];
    commandHead_ = next;
  }
}

void NetworkConsole::finishTelemetryLine() {
  if (telemetryLength_ == 0) {
    return;
  }
  telemetryLine_[telemetryLength_] = '\0';
  if (wifiConnected()) {
    webSocket.broadcastTXT(telemetryLine_, telemetryLength_);
  }
  telemetryLength_ = 0;
}

}  // namespace spirobs
