from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SafetyConfig:
    robot_ws_url: str = "ws://192.168.1.131:81/"
    listen_host: str = "127.0.0.1"
    listen_port: int = 8767
    data_dir: str = "artifacts/spirobs-runs"
    limits_confirmed_by_human: bool = False
    max_force_gf_A: float = 100.0
    max_force_gf_B: float = 100.0
    max_target_gf_A: float = 100.0
    max_target_gf_B: float = 100.0
    max_abs_pwm: int = 25
    max_controller_pwm: int = 25
    max_ramp_gf_s: float = 50.0
    max_run_s: float = 30.0
    max_jog_pwm: int = 12
    max_jog_ms: int = 200
    max_encoder_pwm: int = 12
    max_encoder_offset_turns: float = 0.05
    max_encoder_rate_turns_s: float = 0.10
    telemetry_timeout_s: float = 0.4
    heartbeat_period_s: float = 0.5
    path_period_s: float = 0.05
    stop_repeat_count: int = 3
    allow_manual_pwm: bool = False
    allow_tare: bool = False
    require_saved_calibration: bool = True

    @classmethod
    def load(cls, path: Path) -> "SafetyConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Unknown safety settings: {', '.join(unknown)}")
        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        positive: dict[str, float] = {
            "max_force_gf_A": self.max_force_gf_A,
            "max_force_gf_B": self.max_force_gf_B,
            "max_target_gf_A": self.max_target_gf_A,
            "max_target_gf_B": self.max_target_gf_B,
            "max_abs_pwm": self.max_abs_pwm,
            "max_controller_pwm": self.max_controller_pwm,
            "max_ramp_gf_s": self.max_ramp_gf_s,
            "max_run_s": self.max_run_s,
            "max_jog_pwm": self.max_jog_pwm,
            "max_jog_ms": self.max_jog_ms,
            "max_encoder_pwm": self.max_encoder_pwm,
            "max_encoder_offset_turns": self.max_encoder_offset_turns,
            "max_encoder_rate_turns_s": self.max_encoder_rate_turns_s,
            "telemetry_timeout_s": self.telemetry_timeout_s,
            "heartbeat_period_s": self.heartbeat_period_s,
            "path_period_s": self.path_period_s,
            "stop_repeat_count": self.stop_repeat_count,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"Safety settings must be positive: {', '.join(invalid)}")
        if self.listen_host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The supervisor must bind only to loopback")
        if self.max_controller_pwm > self.max_abs_pwm:
            raise ValueError("max_controller_pwm cannot exceed max_abs_pwm")
        if self.max_jog_pwm > self.max_abs_pwm:
            raise ValueError("max_jog_pwm cannot exceed max_abs_pwm")
        if self.max_encoder_pwm > self.max_abs_pwm:
            raise ValueError("max_encoder_pwm cannot exceed max_abs_pwm")

    def public_dict(self) -> dict[str, Any]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


def default_config_path() -> Path:
    if configured := os.environ.get("SPIROBS_SAFETY_CONFIG"):
        return Path(configured)
    checkout_config = Path.cwd() / "tools" / "spirobs_agent" / "safety.json"
    return checkout_config if checkout_config.exists() else Path(__file__).with_name("safety.json")
