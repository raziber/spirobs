---
name: control-spirobs
description: Safely control and experiment with the SpiRobs dual-cord robot through its local MCP safety supervisor. Use for live force-control tuning, controller comparisons, step responses, force paths, telemetry recordings, jog tests, run plots/data, or emergency stops against current_plotter_test firmware.
---

# Control SpiRobs

Control the robot only through the `spirobs` MCP tools backed by the separate safety supervisor. Never connect a competing dashboard or raw command client during autonomous motion.

## Safety gate

1. Call `get_status` before any motion.
2. Require all of the following: `robot_connected=true`, `firmware_mode_id=3`, fresh telemetry, valid A/B load cells, saved A/B calibration, `operator_enabled=true`, and `estop_latched=false`.
3. Keep targets, PWM, ramps, jogs, and duration inside the returned `safety_limits`; do not treat them as goals.
4. Call `emergency_stop` immediately for unexpected motion, rising force, invalid/stale telemetry, reconnects, unusual noise, or inconsistent state.
5. Never attempt to clear or bypass a human E-stop. A human clears it only from the local operator page after inspecting the mechanism.
6. Treat a physical power-cut E-stop as the final authority. Software stop depends on the PC, network, and firmware.

## Experiment workflow

1. Record a stopped baseline with `record_telemetry` when sensor state is uncertain.
2. Apply one controller candidate with `configure_controller`. The firmware stops outputs whenever controller settings change.
3. Prefer `run_step_response`, `run_path`, or `run_encoder_offset` for meaningful motion. Default visible experiments to several seconds when the confirmed `max_run_s` permits it; use ramps and holds rather than timid sub-second pulses.
4. Inspect the returned stop reason, peak forces, MAE, RMSE, overshoot, PWM saturation, CSV/JSONL data, and SVG plot.
5. Reject candidates that trip safety, saturate, oscillate, or worsen tracking. Change one logical group of parameters at a time.
6. Repeat only while the human enable remains active. Re-check `get_status` after every abnormal stop.
7. Finish with `stop`, even though bounded runs stop automatically.

Use `jog` only for a brief mechanism-direction test. For visible motion, choose a bounded force path long enough to overcome breakaway and observe the response while staying below the confirmed limits. Use `manual_pwm` and `tare_load_cells` only when the safety configuration explicitly enables them; they are disabled by default.

## Paths and analysis

Pass an absolute or workspace-relative JSON/CSV path to `run_path`. Timeline JSON interpolates `force_A` and `force_B` by `time_s`. Step JSON supports `hold`, `set`, `ramp`, and `wait_until`; every `wait_until` requires `timeout_s`.

Read [references/api.md](references/api.md) when constructing paths, selecting controller field meanings, using the raw JSON API, or interpreting artifacts.
