from __future__ import annotations

from pathlib import Path
from typing import Any
import urllib.parse

from mcp.server.fastmcp import FastMCP

from . import api_client
from .protocol import load_path


mcp = FastMCP(
    "SpiRobs",
    instructions=(
        "Control SpiRobs only through the local safety supervisor. Check status before motion. "
        "Use bounded runs, inspect returned metrics/artifacts, and call emergency_stop immediately "
        "for unexpected motion, force, telemetry, or sound. Never attempt to clear a human E-stop."
    ),
    json_response=True,
)


@mcp.tool()
def get_status() -> dict[str, Any]:
    """Get connection, human-enable, E-stop, live telemetry, firmware config, and safety limits."""
    return api_client.get("/v1/status")


@mcp.tool()
def configure_controller(
    controller_type: str = "coupled",
    kp1: float = 0.12,
    ki1: float = 0.0,
    kd1: float = 0.04,
    kp2: float = 0.18,
    ki2: float = 0.0,
    kd2: float = 0.08,
    deadband_gf: float = 1.0,
    max_pwm1: int = 25,
    max_pwm2: int = 25,
    pull_pwm: int = 25,
    release_pwm: int = 20,
) -> dict[str, Any]:
    """Configure coupled, independent, bang-bang, saturated proportional, or tension control while stopped."""
    return api_client.post("/v1/configure/controller", {
        "type": controller_type,
        "kp1": kp1, "ki1": ki1, "kd1": kd1,
        "kp2": kp2, "ki2": ki2, "kd2": kd2,
        "deadband_gf": deadband_gf,
        "max_pwm1": max_pwm1, "max_pwm2": max_pwm2,
        "pull_pwm": pull_pwm, "release_pwm": release_pwm,
    })


@mcp.tool()
def configure_force(
    target_A: float = 0.0,
    target_B: float = 0.0,
    limit_A: float = 100.0,
    limit_B: float = 100.0,
    minimum_taut_gf: float = 0.0,
    ramp_gf_s: float = 25.0,
) -> dict[str, Any]:
    """Set stopped-state force targets, enforced limits, taut threshold, and ramp rate."""
    return api_client.post("/v1/configure/force", locals())


@mcp.tool()
def run_path(
    path_file: str,
    label: str = "agent-path",
    limit_A: float = 100.0,
    limit_B: float = 100.0,
    minimum_taut_gf: float = 0.0,
    ramp_gf_s: float = 25.0,
) -> dict[str, Any]:
    """Run a JSON/CSV force path and return metrics plus CSV, JSONL, and SVG artifact paths."""
    path = load_path(Path(path_file).expanduser().resolve())
    return api_client.post("/v1/runs", {
        "path": path,
        "label": label,
        "limit_A": limit_A,
        "limit_B": limit_B,
        "minimum_taut_gf": minimum_taut_gf,
        "ramp_gf_s": ramp_gf_s,
    }, timeout=90.0)


@mcp.tool()
def run_step_response(
    target_A: float,
    target_B: float,
    hold_s: float = 3.0,
    baseline_s: float = 0.5,
    limit_A: float = 100.0,
    limit_B: float = 100.0,
    ramp_gf_s: float = 50.0,
    label: str = "step-response",
) -> dict[str, Any]:
    """Run a bounded baseline then force step, record it, and return controller tracking metrics."""
    path = {
        "name": label,
        "steps": [
            {"type": "hold", "duration_s": baseline_s, "force_A": 0.0, "force_B": 0.0},
            {"type": "hold", "duration_s": hold_s, "force_A": target_A, "force_B": target_B},
        ],
    }
    return api_client.post("/v1/runs", {
        "path": path,
        "label": label,
        "limit_A": limit_A,
        "limit_B": limit_B,
        "ramp_gf_s": ramp_gf_s,
    }, timeout=90.0)


@mcp.tool()
def run_encoder_offset(
    offset_turns: float,
    counts_per_turn_A: float = 383.6,
    counts_per_turn_B: float = 383.6,
    duration_s: float = 3.0,
    count_sign_A: int = -1,
    count_sign_B: int = 1,
    common_kp: float = 2000.0,
    common_kd: float = 2.0,
    differential_kp: float = 2000.0,
    differential_kd: float = 2.0,
    deadband_turns: float = 0.001,
    max_pwm: int = 35,
    rate_turns_s: float = 0.1,
    force_limit_gf: float = 300.0,
    label: str = "encoder-offset",
) -> dict[str, Any]:
    """Run a bounded encoder-inner differential offset, record telemetry, and stop."""
    return api_client.post("/v1/encoder-offset-runs", locals(), timeout=90.0)


@mcp.tool()
def record_telemetry(duration_s: float = 5.0, label: str = "recording") -> dict[str, Any]:
    """Record live telemetry without starting motors; return data and SVG artifact paths."""
    return api_client.post("/v1/recordings", {"duration_s": duration_s, "label": label}, timeout=90.0)


@mcp.tool()
def pause_path() -> dict[str, Any]:
    """Pause path progression while continuing to hold the last bounded force targets."""
    return api_client.post("/v1/runs/pause")


@mcp.tool()
def resume_path() -> dict[str, Any]:
    """Resume a paused path; the wall-clock safety timeout continues during pauses."""
    return api_client.post("/v1/runs/resume")


@mcp.tool()
def jog(
    axis: str,
    direction: str,
    pwm: int = 8,
    duration_ms: int = 150,
    limit_A: float = 100.0,
    limit_B: float = 100.0,
) -> dict[str, Any]:
    """Issue one firmware-bounded common/differential jog pulse with force cutoffs."""
    return api_client.post("/v1/jog", locals())


@mcp.tool()
def manual_pwm(selection: str, pwm: int, duration_s: float) -> dict[str, Any]:
    """Run time-bounded manual PWM only when the human enabled it in safety.json."""
    return api_client.post("/v1/manual-pwm", locals(), timeout=90.0)


@mcp.tool()
def tare_load_cells() -> dict[str, Any]:
    """Tare both load cells only when human-authorized agent tare is enabled in safety.json."""
    return api_client.post("/v1/tare")


@mcp.tool()
def stop(reason: str = "agent requested stop") -> dict[str, Any]:
    """Stop the active run and motors without latching the human E-stop."""
    return api_client.post("/v1/stop?reason=" + urllib.parse.quote(reason))


@mcp.tool()
def emergency_stop(reason: str = "agent detected unsafe behavior") -> dict[str, Any]:
    """Immediately stop repeatedly, disable the session, and latch E-stop until a human resets it."""
    return api_client.emergency_stop(reason)


@mcp.tool()
def list_runs() -> list[dict[str, Any]]:
    """List recent recorded experiment summaries and artifact paths."""
    return api_client.get("/v1/runs")


@mcp.tool()
def get_run(run_id: str) -> dict[str, Any]:
    """Get one recorded run summary by id."""
    return api_client.get(f"/v1/runs/{run_id}")


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
