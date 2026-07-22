# SpiRobs Wi-Fi communication and OTA uploads

## One-time setup

1. Copy `include/WifiSecrets.example.h` to `include/WifiSecrets.h`.
2. Put the SSID and password of a trusted 2.4 GHz Wi-Fi network in that file.
   The real credentials file is ignored by Git.
3. Upload the desired USB environment once. For the no-motor load-cell mode:

   ```powershell
   & $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e load_cell_plotter -t upload
   ```

4. Open the USB serial monitor once and note the printed IP address. The ESP32
   also advertises itself as `spirobs.local` when mDNS is available.

## Dashboard over Wi-Fi

Serve either dashboard using its existing helper script, select **Wi-Fi**, leave
`spirobs.local` in the host field (or enter the printed IP), and click Connect.
USB serial remains selectable as a fallback.

Telemetry and commands use a WebSocket on TCP port 81. Motor heartbeats and stop
commands use the same protocol as USB. Devices on the same LAN can reach this
port, so use a trusted/private network for motor-control firmware.

## Later OTA uploads

Use the OTA environment matching the currently desired firmware mode:

```powershell
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e load_cell_plotter_ota -t upload
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e encoder_plotter_ota -t upload
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e current_plotter_test_ota -t upload
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e constant_force_ota -t upload
```

This installation currently uses `192.168.1.131` for OTA because PlatformIO on
this Windows machine did not complete uploads through the `.local` name. If the
router later assigns a different IP, update `upload_port` in `platformio.ini`.
Keep USB access available as the recovery path.
