#pragma once

// Copy this file to include/WifiSecrets.h and enter the credentials for the
// 2.4 GHz Wi-Fi network used by both the computer and the ESP32.
#define SPIROBS_WIFI_SSID "your-wifi-name"
#define SPIROBS_WIFI_PASSWORD "your-wifi-password"

// Commands on port 81 are intentionally available to devices on this LAN.
// Use a trusted/private network, especially with motor-control firmware.
