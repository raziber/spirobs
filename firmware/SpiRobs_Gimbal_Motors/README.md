# SimpleFOC Mini brushless motor modes

The default environment is `driver-test`: one motor on IN1/IN2/IN3/EN GPIO 4/5/6/7, no sensor, a 12 V supply setting, and a 0.5 V motor command. Upload using `pio run -e driver-test -t upload --upload-port COM7`, then open Serial Monitor at 115200 baud. Outputs stay disabled until `g`; the test runs at 2 rad/s for 3 seconds and disables the driver automatically. `x` stops it immediately. This is a basic functional comparison, not a measurement of current or a certification that a damaged board is safe. No movement at this small command alone does not prove failure: compare both drivers with the same motor and wiring. Verify the motor pole pairs before use.

Before powering a suspect driver, disconnect USB, the supply, the ESP, sensors, and motor from it; check for persistent near-zero resistance between VM and GND and compare with the new board. Capacitor charging can cause readings that change. A passed resistance check does not rule out all failures. Keep the sensor disconnected during the driver test. The Mini's 3.3 V pin is a regulator output; leave it disconnected from ESP 3V3. After a smoke event, powered tests should use a supply with current limiting. The firmware voltage command cannot protect against a physical short or supply voltage reaching an ESP signal pin.

Select the `encoder-test` environment for checking a single AS5600 without motor control. Connect sensor VCC to ESP 3V3, GND to GND, SDA to GPIO 8, and SCL to GPIO 9. Disconnect the 12 V motor supply and camera module. Upload with `pio run -e encoder-test -t upload --upload-port COM7` (adjust the port if needed), then open the serial monitor at 115200 baud. Turn the magnet by hand: `raw` and `angle` should change, and `magnet=detected` indicates the sensor sees a magnet. `weak=1` or `strong=1` indicates a field-strength issue; a missing I2C response can indicate wiring, power, or sensor damage. The sketch also emits `>encoder_deg` for Teleplot. Test each sensor individually using these same connections, powering off before moving wires.

To upload the full motor modes again, explicitly select `esp32-s3-devkitc-1`: `pio run -e esp32-s3-devkitc-1 -t upload --upload-port COM7`.

## Modes and plots

`src/main.cpp` supports two independent motors and two AS5600 encoders. Motor 1 retains speed (`s`), zero-position hold (`p`), and indexed-knob (`k`) tests at a 3 V cap. Dual torque mode (`t`) runs both motors in voltage torque control; set each signed target independently from -12 V to +12 V. `M1=` / `M2=` set a signed torque voltage and turn on only that motor. `ten1=` / `ten2=` still apply the cord-pull signs. Pull pattern (`a`) starts Packing; click **Next phase** or send `n` to advance manually. Clicking Next phase after Grasping stops both motors. Stop both at any time with `x`, or stop one motor with `M1X` / `M2X`. Telemetry plots both encoder angles and measured velocities at 50 Hz, and torque mode also reports driver state, q-axis voltage, and unwrapped angle four times a second.

### Browser dashboard

Web Serial only works on localhost or HTTPS. From this directory:

```
py -m http.server 8765
```

The quad bench targets the ESP32-WROOM-32 terminal board, the TCA9548A, and four Minis. Upload that firmware with `pio run -e esp32-quad -t upload --upload-port COM7`. Do not upload `esp32-s3-devkitc-1` onto this board: that sketch drives the S3 camera pins, including flash pins on the WROOM-32.

Open `http://127.0.0.1:8765/tools/motor_bench.html` in Chrome or Edge. Connect to the ESP32. Each side is a mechanical pair: **1 motor** drives the first motor of that side and forces the other driver into coast, **2 motors** enables both. **+** and **−** set that shaft's direction. Turn a motor on to apply its voltage, or use **Run active motors**. **Coast all** and **Disconnect** disable every driver. The page shows command voltage, q-axis voltage, shaft speed, unwrapped angle, mechanical angle, and encoder rate.

### Automatic pull pattern

The pattern starts both motors at the 0.6 V minimum pull effort. Packing ramps Motor 1's negative voltage while holding Motor 2 at +0.6 V. Click **Next phase** when ready: Reaching holds Motor 1 at the voltage where you advanced and ramps Motor 2 positive. Click again to enter Wrapping, which holds Motor 2 and ramps Motor 1 back down to -0.6 V. After Motor 1 reaches the minimum, click **Next phase** to enter Grasping; Motor 1 stays at -0.6 V while Motor 2 ramps up from its previous level. Click **Next phase** after Grasping to stop both motors. At any time, `x` stops both motors. Ramps run at 0.25 V/s, hold when they reach their phase limit, and are capped at 12 V. State changes happen only when you click the button or send `n`.

### GPIO and camera board

The configured pins match the proposed wiring: Motor 1 PWM/EN on GPIO 4/5/6/7 and AS5600 #1 I2C on GPIO 8/9; Motor 2 PWM/EN on GPIO 10/11/12/13 and AS5600 #2 I2C on GPIO 15/16. The board marking `127294G_Y1127_231016` appears to be an ESP32-S3 camera board; its camera uses GPIO 4–18. **Disconnect the camera module before motor testing**, since these motor signals share the camera pins. Do not initialize the camera in this firmware. GPIO 35–37 are reserved for the module's OPI PSRAM. The matching board documentation lists these camera assignments and PSRAM constraints: [ESP32-S3-CAM hardware reference](https://github.com/larryli/esp-idf_esp32_s3_cam/blob/master/docs/hardware.md).

`platformio.ini` targets an ESP32-S3-N16R8 (16 MB flash, 8 MB OPI PSRAM) using the generic DevKitC board definition with the memory settings overridden. Confirm the selected serial port is the board's USB UART or native USB connection.

### Teleplot with command buttons

Teleplot's serial connection occupies the COM port, so it cannot also be opened by a command terminal. To plot and control at once, run the included serial bridge and use Teleplot's UDP input:

1. Create an isolated Python environment and install the bridge dependency: `py -m venv .venv-teleplot`, then `.venv-teleplot\Scripts\python.exe -m pip install -r tools/requirements.txt`.
2. Open Teleplot and select its UDP input (port 47269), rather than the ESP32 serial port.
3. Run `.venv-teleplot\Scripts\python.exe tools/teleplot_motor_panel.py` and connect to the ESP32's COM port.
4. Use **Dual torque mode** to initialize and enable both motors at zero command, **Pull pattern** to start at Packing, and **Next phase** to move through the states manually. You can also set signed voltage on each motor slider and click **Apply** for manual control. Positive and negative values select opposite directions. Each motor can also be stopped independently. Encoder plots continue in Teleplot.

The panel owns the serial port and forwards only Teleplot samples over localhost UDP. Closing the panel sends the motor's stop command before disconnecting.

## Before powering the motor

Edit the configuration constants near the top of `src/main.cpp`:

- Set `MOTOR_POLE_PAIRS` from the motor specification. `2804` describes the motor size, not its pole-pair count. Seven is only a common 14-magnet outrunner assumption.
- Set `SUPPLY_VOLTAGE_V` to the voltage you will actually apply to the SimpleFOC Mini VM input. The Mini v1 driver is specified for 8 to 24 V; stay within the board and motor ratings.
- `SUPPLY_VOLTAGE_V` is 12 V. Speed and position tests use `MAX_PHASE_VOLTAGE_V` = 3 V; torque mode uses a 12 V cap per driver, matching the configured supply. These voltage settings do not measure or limit phase current. Watch both motors and drivers for heating and use a current-limited supply with enough headroom.

Secure the motor, remove any propeller or attached load, use a current-limited bench supply, and keep clear of the shaft. The initial FOC alignment may move the rotor briefly. Connect ESP32, driver, and supply grounds together. Do not power the motor from the ESP32 3V3 pin.

Wiring correction: the SimpleFOC Mini v1 3.3V pin is a regulator output, not a logic-supply input. Leave it disconnected from the ESP32 3V3 rail. Power the AS5600 from ESP32 3V3 as shown in the sensor wiring. See the [Mini v1 hardware documentation](https://docs.simplefoc.com/mini_v1_connect_hardware).

## Holding strength

The sketch uses voltage torque control without current sensing. Signed voltage controls torque direction and approximate effort, not torque in N·m. The 3 V normal-mode cap and 12 V torque-mode cap are voltage limits, not measured current limits. Current and heating depend on the motor windings, and the 2804 size alone does not specify its resistance or ratings. A bench supply current reading is not the same as phase current under PWM. Changing `motor.current_limit` alone does not provide current regulation in this configuration. See [SimpleFOC voltage control](https://docs.simplefoc.com/voltage_torque_mode).

## Build and run

Open this directory as the PlatformIO project, build, upload, then open the serial monitor at 115200 baud. Confirm the sketch reports that the AS5600 and PWM driver are ready, then send `s` to align and start at 3 rad/s (about 29 RPM).

Serial commands:

- `s` - align the motor and start at 3 rad/s
- `p` - hold the zero position
- `k` - enable a knob with 20 positions per rotation (18 degrees apart)
- `t` - enter dual voltage torque mode; both axes start at 0 V
- `a` - start the manual Packing/Reaching/Wrapping/Grasping pull pattern
- `n` - advance to the next pattern state; after Grasping, stop both motors
- `M1=-1.1` / `M2=0.6` - set signed torque voltage for one axis, clamped to ±12 V
- `M1X` / `M2X` - disable one motor while leaving the other running
- `z` - make the current shaft position the new zero after FOC has been initialized
- `+` / `-` - adjust Motor 1 speed by 0.5 rad/s, up to 6 rad/s
- `x` - disable both drivers immediately
- `?` - print command help

Zero is initially the shaft position after the first FOC alignment. To choose your own zero, select a mode, send `x`, turn the shaft to the desired position, send `z`, then send `p` or `k`. Zero is stored in RAM and resets when the board restarts. Hold mode selects the nearest full-turn equivalent of zero when activated, then holds that fixed target.

Knob positions are 0, 18, 36, ..., 342 degrees relative to zero and repeat on further turns. The target changes when the shaft crosses the midpoint between adjacent positions (9 degrees from a detent), pulling toward the newly nearest position. Movement remains continuous across the 0/360-degree boundary. Telemetry reports the selected index from 0 to 19. Change `KNOB_POSITIONS` to adjust the number of positions and `POSITION_GAIN` to adjust the position response; the 3 V phase-voltage cap limits the available holding force.

The serial output reports target and measured shaft speed four times per second. The AS5600 must be mounted over the motor shaft with its magnet centered and at the sensor's specified gap. If startup reports that the sensor is missing, check SDA/SCL, common ground, 3.3 V logic power, and the I2C address before enabling the driver.
