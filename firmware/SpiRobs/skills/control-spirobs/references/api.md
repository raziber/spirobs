# SpiRobs agent-control reference

## MCP tools

- `get_status`: live safety, connection, firmware config, and telemetry state.
- `configure_controller`: controller type plus two PID triplets, deadband, and PWM ceilings.
- `configure_force`: stopped-state targets, per-cord limits, taut threshold, and ramp.
- `run_step_response`: bounded baseline and force step with automatic recording and stop.
- `run_encoder_offset`: bounded encoder-inner differential offset with automatic recording and stop.
- `run_path`: JSON/CSV path playback with automatic recording and stop.
- `record_telemetry`: passive recording; never starts motors.
- `pause_path`, `resume_path`: pause/resume trajectory progress while the firmware holds the last target; the wall-clock safety timeout continues.
- `jog`: firmware-bounded common/differential pulse.
- `manual_pwm`: time-bounded manual mode; disabled by default.
- `tare_load_cells`: persistent zero update; disabled by default.
- `stop`: normal stop; does not latch the human E-stop.
- `emergency_stop`: repeated stop plus a human-reset latch.
- `list_runs`, `get_run`: prior summaries and artifact paths.

The MCP server deliberately has no enable or E-stop reset tool.

## Controller fields

- `coupled`: PID 1 controls common force `Fc=(Fa+Fb)/2`; PID 2 controls differential force `Fd=(Fa-Fb)/2`.
- `independent`: PID 1 controls cord A; PID 2 controls cord B.
- `bangbang`: `pull_pwm` and `release_pwm` are direct switching efforts.
- `saturated`: A/B proportional control outside `deadband_gf`, capped separately by `pull_pwm` and `release_pwm`.
- `tension`: PI 1 controls A and PI 2 controls B; `pull_pwm` and `release_pwm` are A/B breakaway ceilings in the current firmware.

All controller PWM values are further capped by the supervisor safety configuration and firmware.

## Path formats

Timeline JSON:

```json
{
  "name": "short ramp",
  "points": [
    {"time_s": 0.0, "force_A": 0, "force_B": 0},
    {"time_s": 2.0, "force_A": 30, "force_B": 20},
    {"time_s": 4.0, "force_A": 30, "force_B": 20}
  ]
}
```

Step JSON:

```json
{
  "name": "touch guarded",
  "steps": [
    {"type": "ramp", "duration_s": 2, "to_A": 25, "to_B": 0},
    {"type": "wait_until", "force_A": 25, "force_B": 20, "until_B": 15, "timeout_s": 3},
    {"type": "hold", "duration_s": 1, "force_A": 25, "force_B": 20}
  ]
}
```

CSV accepts a header with `time_s,force_A,force_B` and at least two rows.

## Artifacts and metrics

Each recording creates a run directory with:

- `telemetry.jsonl`: full parsed frames with host UTC and monotonic timestamps.
- `telemetry.csv`: analysis-friendly table.
- `plot.svg`: measured A/B force and requested A/B target.
- `summary.json`: stop reason, duration, sample count, per-axis peak, MAE, RMSE, maximum absolute error, overshoot, and PWM saturation fraction.
- `path.json`: normalized path for motion runs.

Tracking metrics compare `pull_A/B` with the requested `target_A/B`. During slow firmware target ramping, inspect `control_target_A/B` in CSV when separating trajectory lag from controller lag.

## JSON API

The supervisor listens only on `http://127.0.0.1:8767` by default. The MCP adapter maps to `/v1/status`, `/v1/configure/controller`, `/v1/configure/force`, `/v1/runs`, `/v1/encoder-offset-runs`, `/v1/runs/pause`, `/v1/runs/resume`, `/v1/recordings`, `/v1/jog`, `/v1/manual-pwm`, `/v1/tare`, `/v1/stop`, `/v1/emergency-stop`, and `/v1/runs/{id}`.

`run_encoder_offset` uses the encoder inner loop only; load-cell force is not a control input. Counts-per-turn defaults to the verified hardware value of 383.6 for both encoders. The supervisor still requires valid calibrated load cells and the firmware continues sampling them solely for an independent safety cutoff. Offset, rate, PWM, force, and duration are capped by `safety.json`.
