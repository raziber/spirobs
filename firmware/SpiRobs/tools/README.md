# Current plotter

`current_plotter.html` is the dashboard for the motor-enabled
`current_plotter_test` firmware. It can command motors; use it only on the
trusted private LAN and keep the arm clear. The dashboard sends a motor stop
when it disconnects, but use the red **STOP** button before changing anything.

## Start the page

From the repository root, run:

```powershell
.\tools\serve_current_plotter.ps1
```

Open [http://127.0.0.1:8765/current_plotter.html](http://127.0.0.1:8765/current_plotter.html).
Press `Ctrl+C` in the serving PowerShell window to stop the local server.

## Connect to the ESP32

Upload the matching firmware first if the ESP32 is not already running it:

```powershell
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e current_plotter_test_ota -t upload
```

In the page, choose **Wi-Fi**, enter `192.168.1.131` (or `spirobs.local` for
dashboard traffic), then click **Connect**. The device WebSocket is port 81.

For USB instead, choose **USB serial**, click **Connect**, and select the
ESP32. The dashboard uses **230400 baud**.

The ESP32 must report `mode_id:3` and valid saved calibration for both load
cells before force control will start. Do not run another dashboard command
client at the same time.

## Encoder plotter

For a motors-disabled encoder check, upload and serve the dedicated mode:

```powershell
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e encoder_plotter_ota -t upload
.\tools\serve_encoder_plotter.ps1 -Port 8765
```

Open [http://127.0.0.1:8765/encoder_plotter.html](http://127.0.0.1:8765/encoder_plotter.html).
Encoder 1 / motor A uses GPIO34/35 and pull is negative raw count. Encoder 2 /
motor B uses GPIO27/33 and pull is positive raw count.

Both motors use the hard-coded datasheet value of **383.6 decoded x4 counts per
output-shaft/winch turn**, confirmed by measurements of about 385 on each. The
page's guided measurement is retained as a wiring and scale verification tool.
Upload the motor firmware again before testing encoder control:

```powershell
& $env:USERPROFILE\.platformio\penv\Scripts\platformio.exe run -e current_plotter_test_ota -t upload
```

Encoder control starts by holding the current position, so offset `0` is
expected to remain still. After Start, set a small nonzero differential offset
and click **Update targets** to request motion.
