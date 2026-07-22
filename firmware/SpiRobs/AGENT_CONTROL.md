# Agent control

The agent stack keeps robot ownership and safety outside the MCP process:

```text
agent -> stdio MCP -> localhost JSON API -> safety supervisor -> ws://192.168.1.131:81 -> ESP32
                                         -> CSV / JSONL / SVG / metrics
human -> http://127.0.0.1:8767 STOP -------^
human -> physical power-cut E-stop (independent final authority)
```

The supervisor is the only command client during autonomous motion. It latches stopped at startup, sends the firmware heartbeat only while human-enabled, enforces calibrated force/target/PWM/ramp/time limits, stops on stale or invalid telemetry and load-cell reconnects, and records every experiment. The MCP server has no E-stop reset or enable tool.

## One-time setup

From `D:\Dev\spirobs\firmware\SpiRobs`:

```powershell
python -m venv .\tools\spirobs_agent\.venv
& .\tools\spirobs_agent\.venv\Scripts\python.exe -m pip install -e .\tools\spirobs_agent
```

Edit `D:\Dev\spirobs\firmware\SpiRobs\tools\spirobs_agent\safety.json`. Replace the placeholder limits with calibrated, tested limits, then set `limits_confirmed_by_human` to `true`. Leave `allow_manual_pwm` and `allow_tare` false unless a human explicitly needs those agent operations.

Upload the matching motor firmware over OTA if it is not already running:

```powershell
& 'C:\Users\razib\.platformio\penv\Scripts\platformio.exe' run -e current_plotter_test_ota --target upload
```

## Start and enable

Start the supervisor and keep this terminal open:

```powershell
& .\tools\spirobs_agent\.venv\Scripts\spirobs-supervisor.exe --config .\tools\spirobs_agent\safety.json
```

Open `http://127.0.0.1:8767/`, verify the displayed limits and live force values, keep a physical power-cut E-stop within reach, and click **Enable autonomous session**. The enable remains valid for multiple bounded agent experiments until any safety trip or human stop.

Register this stdio MCP command in the agent host:

```text
D:\Dev\spirobs\firmware\SpiRobs\tools\spirobs_agent\.venv\Scripts\spirobs-mcp.exe
```

For hosts using the common `mcpServers` JSON shape:

```json
{
  "mcpServers": {
    "spirobs": {
      "command": "D:\\Dev\\spirobs\\firmware\\SpiRobs\\tools\\spirobs_agent\\.venv\\Scripts\\spirobs-mcp.exe"
    }
  }
}
```

Use the project skill at `D:\Dev\spirobs\firmware\SpiRobs\skills\control-spirobs\SKILL.md`. The MCP tools cover status, all current-plotter motor/force/controller/jog/tare and path play/pause/resume controls, JSON/CSV paths, passive recording, bounded step responses, bounded encoder-offset runs, normal stop, latched emergency stop, and run retrieval.

## Human stop paths

- Preferred software stop: press **STOP** or the **Spacebar** anywhere on `http://127.0.0.1:8767/`.
- From another PowerShell while the supervisor is responsive:

```powershell
& .\tools\spirobs_agent\.venv\Scripts\spirobs-cli.exe emergency-stop --reason 'human stop'
```

- Direct-to-ESP32 software stop if the supervisor is unresponsive:

```powershell
& .\tools\spirobs_agent\.venv\Scripts\spirobs-cli.exe direct-stop --robot ws://192.168.1.131:81/ --repeats 8
```

- If any software path fails or motion is dangerous, use the physical power-cut E-stop immediately.

Do not run `tools/current_plotter.html` or another WebSocket command client at the same time as the supervisor.

## JSON API

The same operations are available to non-MCP tools at `http://127.0.0.1:8767/v1/`. For example:

```powershell
Invoke-RestMethod http://127.0.0.1:8767/v1/status
Invoke-RestMethod -Method Post 'http://127.0.0.1:8767/v1/emergency-stop?reason=operator%20request'
```

See `skills/control-spirobs/references/api.md` for endpoints, path schemas, controller field meanings, and artifact definitions.

## Outputs

Runs are written under `artifacts/spirobs-runs/<run-id>/` as `telemetry.csv`, `telemetry.jsonl`, `summary.json`, `plot.svg`, and, for path runs, normalized `path.json`. The summary reports stop reason, peaks, MAE, RMSE, maximum error, overshoot, and PWM saturation fraction so agents can compare controller candidates.
