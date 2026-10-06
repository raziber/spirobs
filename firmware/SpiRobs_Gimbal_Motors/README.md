# SimpleFOC Mini brushless motor modes

This PlatformIO sketch runs one BLDC motor in speed, zero-position hold, or indexed-knob mode using the AS5600 over I2C.
It uses the ESP32-S3 pins from the wiring table and does not start the motor at boot.

## Before powering the motor

Edit the configuration constants near the top of `src/main.cpp`:

- Set `MOTOR_POLE_PAIRS` from the motor specification. `2804` describes the motor size, not its pole-pair count. Seven is only a common 14-magnet outrunner assumption.
- Set `SUPPLY_VOLTAGE_V` to the voltage you will actually apply to the SimpleFOC Mini VM input. The Mini v1 driver is specified for 8 to 24 V; stay within the board and motor ratings.
- Keep `MAX_PHASE_VOLTAGE_V` at 1 V for the first spin. Increase it only if needed, in small steps, while monitoring motor and driver temperature and supply current.

Secure the motor, remove any propeller or attached load, use a current-limited bench supply, and keep clear of the shaft. The initial FOC alignment may move the rotor briefly. Connect ESP32, driver, and supply grounds together. Do not power the motor from the ESP32 3V3 pin.

Wiring correction: the SimpleFOC Mini v1 3.3V pin is a regulator output, not a logic-supply input. Leave it disconnected from the ESP32 3V3 rail. Power the AS5600 from ESP32 3V3 as shown in the sensor wiring. See the [Mini v1 hardware documentation](https://docs.simplefoc.com/mini_v1_connect_hardware).

## Holding strength

The sketch uses voltage torque control without current sensing. `MAX_PHASE_VOLTAGE_V` is currently 1 V and limits both the motor and driver voltage settings. It is not a measured current limit. Raising it can increase holding torque, but also winding current and heating, especially while stationary. Determine the exact motor rating and winding resistance before increasing this limit; the 2804 size alone does not specify them. A bench supply current reading is not the same as phase current under PWM. Changing `motor.current_limit` alone does not provide current regulation in this configuration. See [SimpleFOC voltage control](https://docs.simplefoc.com/voltage_torque_mode).

## Build and run

Open this directory as the PlatformIO project, build, upload, then open the serial monitor at 115200 baud. Confirm the sketch reports that the AS5600 and PWM driver are ready, then send `s` to align and start at 3 rad/s (about 29 RPM).

Serial commands:

- `s` - align the motor and start at 3 rad/s
- `p` - hold the zero position
- `k` - enable a knob with 20 positions per rotation (18 degrees apart)
- `z` - make the current shaft position the new zero after FOC has been initialized
- `+` / `-` - adjust the target by 0.5 rad/s, up to 6 rad/s
- `x` - disable the driver immediately
- `?` - print command help

Zero is initially the shaft position after the first FOC alignment. To choose your own zero, select a mode, send `x`, turn the shaft to the desired position, send `z`, then send `p` or `k`. Zero is stored in RAM and resets when the board restarts. Hold mode selects the nearest full-turn equivalent of zero when activated, then holds that fixed target.

Knob positions are 0, 18, 36, ..., 342 degrees relative to zero and repeat on further turns. The target changes when the shaft crosses the midpoint between adjacent positions (9 degrees from a detent), pulling toward the newly nearest position. Movement remains continuous across the 0/360-degree boundary. Telemetry reports the selected index from 0 to 19. Change `KNOB_POSITIONS` to adjust the number of positions and `POSITION_GAIN` to adjust the position response; the 1 V phase-voltage cap limits the available holding force. The `+` and `-` commands adjust speed only in speed mode.

The serial output reports target and measured shaft speed four times per second. The AS5600 must be mounted over the motor shaft with its magnet centered and at the sensor's specified gap. If startup reports that the sensor is missing, check SDA/SCL, common ground, 3.3 V logic power, and the I2C address before enabling the driver.
