# SpiRobs agent notes

## System model

SpiRobs is a flexible robotic arm controlled by two opposing cords. Each cord is pulled by one motor and routed over an idler mounted to a load cell. The measured tension is the feedback force for that motor/cord pair (`F1`, `F2`). Arm control is force-based, using closed-loop motor control to track force targets.

Calibrate both load cells in gram-force (`gf`) and establish safe touch and hard-hit thresholds before force-controlled operation. Calibration stores a signed counts-per-gf scale and zero for each cell in NVS; motor force control must refuse to start if either saved calibration is missing.

## Grasp sequence

1. **Packing:** Ramp `F1` linearly until hard hit; hold `F2 = 0`.
2. **Reaching:** Hold `F1` at its reached value; ramp `F2` until touch.
3. **Wrapping:** Hold `F2` at its reached value; ramp `F1` down to zero.
4. **Grasping:** Hold `F1 = 0`; ramp `F2` until hard hit.

Transitions depend on calibrated force feedback, not elapsed time alone.

## Build and safety

- ESP32 Arduino project built with PlatformIO. Use `C:\Users\razib\.platformio\penv\Scripts\platformio.exe` and build the exact changed environment.
- Main environments: `load_cell_plotter` and `encoder_plotter` (motors disabled), `current_plotter_test` (motors enabled, load-cell/encoder feedback), and `constant_force`; append `_ota` for OTA variants.
- Default to Wi-Fi/OTA uploads with the matching `_ota` environment and reserved IP `192.168.1.131`. Use USB/esptool only for first-time Wi-Fi setup or recovery when OTA is unavailable.
- Use `load_cell_plotter` for sensor, calibration, touch, telemetry, network, and plotter work that must not move motors.
- Use `encoder_plotter` for encoder wiring and direction checks that must not move motors. Encoder 1 / motor A is GPIO34/35 with pull-negative raw counts; encoder 2 / motor B is GPIO27/33 with pull-positive raw counts. Both use 383.6 decoded x4 counts per output-shaft/winch turn.
- Encoder inputs share GPIO34/27 with the legacy current-sense configuration; do not run `constant_force` with the encoders connected unless that current-sense wiring/configuration is changed.
- Preserve USB/esptool recovery, the motor heartbeat timeout, and the OTA pre-upload `stop` command.
- Motor-control WebSocket traffic is unauthenticated; use only a trusted private LAN and avoid competing command clients.

## Connectivity and tools

- `NetworkConsole` keeps USB serial active while serving WebSocket traffic on port 81.
- Prefer reserved IP `192.168.1.131` for OTA; `spirobs.local` works for dashboard traffic but not reliably for PlatformIO OTA on Windows.
- Wi-Fi secrets belong only in ignored `include/WifiSecrets.h`; use `include/WifiSecrets.example.h` as the schema. Never print or commit credentials.
- No-motor dashboard: `tools/load_cell_plotter.html`, served by `tools/serve_load_cell_plotter.ps1` (USB: 230400 baud).
- Encoder dashboard: `tools/encoder_plotter.html`, served by `tools/serve_encoder_plotter.ps1` (USB: 230400 baud).
- Motor dashboard: `tools/current_plotter.html`, served by `tools/serve_current_plotter.ps1` (USB: 230400 baud).
- Plotter servers default to port 8765; pass `-Port` when running more than one. See `WIFI_OTA.md` for operator steps.
- Whenever asking the user to run, upload, serve, monitor, or open something, provide the exact copy-paste PowerShell command and the exact URL or file path to open; do not give only a generic instruction.
- For autonomous experiments, use `skills/control-spirobs/SKILL.md` and the safety-supervised MCP stack in `AGENT_CONTROL.md`; never run a competing dashboard command client.
