from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import re
import signal
import time
import uuid
from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiohttp import ClientSession, ClientWSTimeout, WSMsgType, web

from .config import SafetyConfig, default_config_path
from .protocol import (
    PathCursor,
    normalize_path,
    parse_telemetry_line,
    summarize_samples,
    validate_path,
    write_svg_plot,
)


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class RobotLink:
    def __init__(
        self,
        url: str,
        on_line: Callable[[str], None],
        on_state: Callable[[bool, str], None],
    ) -> None:
        self.url = url
        self.on_line = on_line
        self.on_state = on_state
        self.connected = False
        self.detail = "not started"
        self._session: ClientSession | None = None
        self._socket: Any = None
        self._task: asyncio.Task[None] | None = None
        self._send_lock = asyncio.Lock()
        self._closing = False

    async def start(self) -> None:
        self._session = ClientSession()
        self._task = asyncio.create_task(self._connect_loop(), name="spirobs-websocket")

    async def close(self) -> None:
        self._closing = True
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        if self._session:
            await self._session.close()

    async def send(self, command: str) -> None:
        async with self._send_lock:
            if not self.connected or self._socket is None or self._socket.closed:
                raise ApiError("Robot WebSocket is not connected", 503)
            await self._socket.send_str(command)

    async def _connect_loop(self) -> None:
        assert self._session is not None
        while not self._closing:
            try:
                async with self._session.ws_connect(
                    self.url,
                    heartbeat=10,
                    timeout=ClientWSTimeout(ws_receive=15),
                ) as socket:
                    self._socket = socket
                    self.connected = True
                    self.detail = "connected"
                    self.on_state(True, self.detail)
                    await socket.send_str("stop")
                    await socket.send_str("?")
                    async for message in socket:
                        if message.type == WSMsgType.TEXT:
                            for line in message.data.splitlines():
                                self.on_line(line)
                        elif message.type in {WSMsgType.CLOSED, WSMsgType.CLOSE, WSMsgType.ERROR}:
                            break
            except asyncio.CancelledError:
                raise
            except Exception as error:  # connection retries are intentional
                self.detail = str(error)
            finally:
                was_connected = self.connected
                self.connected = False
                self._socket = None
                if was_connected or not self._closing:
                    self.on_state(False, self.detail)
            if not self._closing:
                await asyncio.sleep(1.0)


class Supervisor:
    def __init__(self, config: SafetyConfig, *, data_dir: Path) -> None:
        self.config = config
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.link = RobotLink(config.robot_ws_url, self._on_line, self._on_link_state)
        self.latest: dict[str, Any] = {}
        self.firmware_config: dict[str, Any] = {}
        self.last_line = ""
        self.last_telemetry_monotonic = 0.0
        self.recent: deque[dict[str, Any]] = deque(maxlen=5000)
        self.operator_enabled = False
        self.estop_latched = True
        self.estop_reason = "startup: human enable required"
        self.run_id: str | None = None
        self.run_started_monotonic = 0.0
        self.run_stop_reason = ""
        self._ignore_firmware_stops_until = 0.0
        self.run_paused = False
        self.run_pause_started = 0.0
        self.run_paused_total = 0.0
        self.motion_authorized = False
        self._recording: list[dict[str, Any]] | None = None
        self._run_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._trip_task: asyncio.Task[None] | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._reconnect_baseline = {"A": 0, "B": 0}

    async def start(self) -> None:
        await self.link.start()
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop(), name="spirobs-heartbeat")
        self._watchdog_task = asyncio.create_task(self._watchdog_loop(), name="spirobs-watchdog")

    async def close(self) -> None:
        await self.emergency_stop("supervisor shutting down")
        for task in (self._heartbeat_task, self._watchdog_task):
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        await self.link.close()

    def _on_link_state(self, connected: bool, detail: str) -> None:
        if not connected and self.run_id and not self.estop_latched:
            self._schedule_trip(f"robot connection lost: {detail}")

    def _on_line(self, line: str) -> None:
        parsed = parse_telemetry_line(line)
        if not parsed:
            return
        self.last_line = line
        now = time.monotonic()
        kind = parsed.get("_kind")
        if kind == "config":
            self.firmware_config.update({key: value for key, value in parsed.items() if not key.startswith("_")})
            return
        if kind == "stop":
            # A confirmed pre-run stop may still have acknowledgements queued
            # when the next run id is allocated.  Only attribute a firmware
            # stop to the active run after telemetry has shown its outputs on.
            if (self.run_id and self.latest.get("enabled") == 1 and
                    now >= self._ignore_firmware_stops_until and not self.run_stop_reason):
                self.run_stop_reason = str(parsed.get("reason", "firmware stopped"))
            return
        if kind != "telemetry" or parsed.get("mode_id") != 3:
            return
        self.last_telemetry_monotonic = now
        sample = {key: value for key, value in parsed.items() if key != "_raw"}
        sample["host_time_s"] = now
        sample["host_time_utc"] = datetime.now(timezone.utc).isoformat()
        self.latest = sample
        self.recent.append(sample)
        if self._recording is not None:
            self._recording.append(dict(sample))
        self._check_sample_safety(sample)

    def _check_sample_safety(self, sample: dict[str, Any]) -> None:
        if sample.get("enabled") != 1 and not self.motion_authorized:
            return
        if sample.get("enabled") == 1 and not self.motion_authorized:
            self._schedule_trip("motor output observed outside a supervisor-authorized operation")
            return
        if not self.operator_enabled:
            self._schedule_trip("motor output observed without human enable")
            return
        checks = (
            ("pull_A", self.config.max_force_gf_A, "force A"),
            ("pull_B", self.config.max_force_gf_B, "force B"),
            ("target_A", self.config.max_target_gf_A, "target A"),
            ("target_B", self.config.max_target_gf_B, "target B"),
            ("pwm_A", self.config.max_abs_pwm, "PWM A"),
            ("pwm_B", self.config.max_abs_pwm, "PWM B"),
        )
        for key, limit, label in checks:
            value = sample.get(key)
            if isinstance(value, (int, float)) and abs(float(value)) > limit:
                self._schedule_trip(f"{label} {value:g} exceeded safety limit {limit:g}")
                return
        if sample.get("load_valid_A") != 1 or sample.get("load_valid_B") != 1:
            self._schedule_trip("load-cell telemetry became invalid")
            return
        for axis in ("A", "B"):
            reconnect = sample.get(f"load_reconnect_{axis}")
            if isinstance(reconnect, (int, float)) and reconnect > self._reconnect_baseline[axis]:
                self._schedule_trip(f"load cell {axis} reconnected during motion")
                return

    def _schedule_trip(self, reason: str) -> None:
        if self._trip_task and not self._trip_task.done():
            return
        self._trip_task = asyncio.create_task(self.emergency_stop(reason), name="spirobs-safety-trip")

    async def _heartbeat_loop(self) -> None:
        while True:
            if self.motion_authorized and self.operator_enabled and not self.estop_latched and self.link.connected:
                with suppress(Exception):
                    await self.link.send("hb")
            await asyncio.sleep(self.config.heartbeat_period_s)

    async def _watchdog_loop(self) -> None:
        while True:
            if self.latest.get("enabled") == 1:
                age = time.monotonic() - self.last_telemetry_monotonic
                if age > self.config.telemetry_timeout_s:
                    self._schedule_trip(f"telemetry timeout ({age:.3f}s)")
            if self.run_id and time.monotonic() - self.run_started_monotonic > self.config.max_run_s + 0.25:
                self._schedule_trip("run exceeded supervisor time limit")
            await asyncio.sleep(0.05)

    def status(self) -> dict[str, Any]:
        age = None if not self.last_telemetry_monotonic else time.monotonic() - self.last_telemetry_monotonic
        return {
            "robot_connected": self.link.connected,
            "robot_connection_detail": self.link.detail,
            "robot_ws_url": self.config.robot_ws_url,
            "operator_enabled": self.operator_enabled,
            "estop_latched": self.estop_latched,
            "estop_reason": self.estop_reason,
            "limits_confirmed_by_human": self.config.limits_confirmed_by_human,
            "active_run_id": self.run_id,
            "active_run_paused": self.run_paused,
            "motion_authorized": self.motion_authorized,
            "telemetry_age_s": None if age is None else round(age, 4),
            "firmware_mode_id": self.latest.get("mode_id", self.firmware_config.get("mode_id")),
            "firmware_config": self.firmware_config,
            "latest": self.latest,
            "safety_limits": self.config.public_dict(),
            "operator_url": f"http://{self.config.listen_host}:{self.config.listen_port}/",
        }

    def _require_stopped(self) -> None:
        if self.latest.get("enabled") == 1 or self.run_id or self.motion_authorized:
            raise ApiError("Operation requires stopped motors")

    def _require_motion_ready(self) -> None:
        if not self.config.limits_confirmed_by_human:
            raise ApiError("Safety limits are placeholders; set limits_confirmed_by_human=true after calibration", 423)
        if self.estop_latched or not self.operator_enabled:
            raise ApiError("Human enable is not active; use the local operator page", 423)
        if not self.link.connected:
            raise ApiError("Robot WebSocket is not connected", 503)
        age = time.monotonic() - self.last_telemetry_monotonic
        if not self.latest or age > self.config.telemetry_timeout_s:
            raise ApiError("Fresh mode_id:3 telemetry is required", 503)
        if self.latest.get("mode_id") != 3:
            raise ApiError("Robot is not running current_plotter_test firmware")
        if self.latest.get("load_valid_A") != 1 or self.latest.get("load_valid_B") != 1:
            raise ApiError("Both load cells must be valid")
        if self.config.require_saved_calibration:
            if self.firmware_config.get("calibration_saved_A") != 1 or self.firmware_config.get("calibration_saved_B") != 1:
                raise ApiError("Saved signed gf calibration is required for both load cells", 423)

    async def operator_enable(self, acknowledgement: str) -> dict[str, Any]:
        if acknowledgement != "I CONFIRM THE AREA IS CLEAR":
            raise ApiError("Exact operator acknowledgement is required")
        if not self.config.limits_confirmed_by_human:
            raise ApiError("Confirm calibrated limits in safety.json before enabling", 423)
        if not self.link.connected:
            raise ApiError("Robot is not connected", 503)
        if not self.latest or self.latest.get("mode_id") != 3:
            raise ApiError("Fresh current_plotter_test telemetry is required", 503)
        self._require_stopped()
        self.estop_latched = False
        self.estop_reason = ""
        self.operator_enabled = True
        await self._send_stop()
        return self.status()

    async def emergency_stop(self, reason: str = "emergency stop requested") -> dict[str, Any]:
        self.estop_latched = True
        self.operator_enabled = False
        self.estop_reason = reason
        self.run_stop_reason = reason
        self._stop_event.set()
        await self._send_stop_confirmed()
        self.motion_authorized = False
        return self.status()

    async def normal_stop(self, reason: str = "stop requested") -> dict[str, Any]:
        self.run_stop_reason = reason
        self._stop_event.set()
        await self._send_stop_confirmed()
        self.motion_authorized = False
        return self.status()

    async def pause_run(self) -> dict[str, Any]:
        if not self.run_id:
            raise ApiError("No active path run to pause", 409)
        if not self.run_paused:
            self.run_paused = True
            self.run_pause_started = time.monotonic()
        return self.status()

    async def resume_run(self) -> dict[str, Any]:
        if not self.run_id:
            raise ApiError("No active path run to resume", 409)
        if self.run_paused:
            self.run_paused_total += time.monotonic() - self.run_pause_started
            self.run_paused = False
            self.run_pause_started = 0.0
        return self.status()

    async def _send_stop(self) -> None:
        for _ in range(self.config.stop_repeat_count):
            if self.link.connected:
                with suppress(Exception):
                    await self.link.send("force 0 0")
                    await self.link.send("stop")
            await asyncio.sleep(0.04)

    async def _send_stop_confirmed(self, timeout_s: float = 0.75) -> None:
        """Keep ownership until a telemetry frame newer than stop confirms outputs off."""
        stop_started = time.monotonic()
        await self._send_stop()
        # The ESP32 prints one acknowledgement for every repeated stop.  Keep
        # those queued pre-run acknowledgements from terminating the next run.
        self._ignore_firmware_stops_until = time.monotonic() + 0.15
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.last_telemetry_monotonic > stop_started and self.latest.get("enabled") == 0:
                return
            await asyncio.sleep(0.02)

    async def configure_controller(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self._run_lock:
            return await self._configure_controller(body)

    async def _configure_controller(self, body: dict[str, Any]) -> dict[str, Any]:
        self._require_stopped()
        controller_type = str(body.get("type", "coupled"))
        if controller_type not in {"coupled", "independent", "bangbang", "saturated", "tension"}:
            raise ApiError("Controller type must be coupled, independent, bangbang, saturated, or tension")
        gains = [float(body.get(key, default)) for key, default in (
            ("kp1", 0.12), ("ki1", 0.0), ("kd1", 0.04),
            ("kp2", 0.18), ("ki2", 0.0), ("kd2", 0.08),
        )]
        if any(not math.isfinite(value) or value < 0 for value in gains):
            raise ApiError("Controller gains must be finite and nonnegative")
        deadband = float(body.get("deadband_gf", 1.0))
        pwm_values = [int(body.get("max_pwm1", 25)), int(body.get("max_pwm2", 25)), int(body.get("pull_pwm", 25)), int(body.get("release_pwm", 20))]
        if not math.isfinite(deadband) or deadband < 0:
            raise ApiError("deadband_gf must be finite and nonnegative")
        if any(value < 0 or value > self.config.max_controller_pwm for value in pwm_values):
            raise ApiError(f"Controller PWM values must be between 0 and {self.config.max_controller_pwm}")
        command = "control {} {} {} {} {} {} {} {} {} {} {} {}".format(
            controller_type, *gains, deadband, *pwm_values
        )
        await self.link.send(command)
        return {"ok": True, "command": command}

    async def configure_force(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self._run_lock:
            return await self._configure_force(body)

    async def _configure_force(self, body: dict[str, Any]) -> dict[str, Any]:
        self._require_stopped()
        target_a = float(body.get("target_A", 0.0))
        target_b = float(body.get("target_B", 0.0))
        limit_a = float(body.get("limit_A", self.config.max_target_gf_A))
        limit_b = float(body.get("limit_B", self.config.max_target_gf_B))
        taut = float(body.get("minimum_taut_gf", 0.0))
        ramp = float(body.get("ramp_gf_s", min(25.0, self.config.max_ramp_gf_s)))
        if not (0 <= target_a <= limit_a <= self.config.max_target_gf_A):
            raise ApiError("Force A target/limit is outside the safety envelope")
        if not (0 <= target_b <= limit_b <= self.config.max_target_gf_B):
            raise ApiError("Force B target/limit is outside the safety envelope")
        if not (0 <= taut <= min(limit_a, limit_b)):
            raise ApiError("minimum_taut_gf must be within both limits")
        if not (1 <= ramp <= self.config.max_ramp_gf_s):
            raise ApiError(f"ramp_gf_s must be between 1 and {self.config.max_ramp_gf_s:g}")
        commands = ["mode force", f"limit {limit_a:.3f} {limit_b:.3f}", f"taut {taut:.3f}", f"ramp {ramp:.3f}", f"force {target_a:.3f} {target_b:.3f}"]
        for command in commands:
            await self.link.send(command)
        return {"ok": True, "commands": commands}

    async def record(self, duration_s: float, label: str = "recording") -> dict[str, Any]:
        if duration_s <= 0 or duration_s > self.config.max_run_s:
            raise ApiError(f"duration_s must be in (0, {self.config.max_run_s:g}]")
        async with self._run_lock:
            self._require_stopped()
            if not self.link.connected or time.monotonic() - self.last_telemetry_monotonic > self.config.telemetry_timeout_s:
                raise ApiError("Fresh robot telemetry is required for recording", 503)
            self._recording = []
            started = time.monotonic()
            try:
                await asyncio.sleep(duration_s)
            finally:
                samples = self._recording
                self._recording = None
            return self._save_run(label, samples or [], "recording complete", started, path=None)

    async def run_path(self, body: dict[str, Any]) -> dict[str, Any]:
        path = normalize_path(body.get("path"))
        duration = validate_path(
            path,
            max_a=self.config.max_target_gf_A,
            max_b=self.config.max_target_gf_B,
            max_duration_s=self.config.max_run_s,
        )
        label = str(body.get("label", path.get("name", "path")))
        limit_a = float(body.get("limit_A", self.config.max_target_gf_A))
        limit_b = float(body.get("limit_B", self.config.max_target_gf_B))
        taut = float(body.get("minimum_taut_gf", 0.0))
        ramp = float(body.get("ramp_gf_s", min(25.0, self.config.max_ramp_gf_s)))
        async with self._run_lock:
            self._require_stopped()
            self._require_motion_ready()
            if limit_a > self.config.max_target_gf_A or limit_b > self.config.max_target_gf_B:
                raise ApiError("Requested force limits exceed the safety envelope")
            if not 1 <= ramp <= self.config.max_ramp_gf_s:
                raise ApiError("Requested ramp exceeds the safety envelope")
            await self._configure_force({
                "target_A": 0,
                "target_B": 0,
                "limit_A": limit_a,
                "limit_B": limit_b,
                "minimum_taut_gf": taut,
                "ramp_gf_s": ramp,
            })
            self.run_id = self._new_run_id(label)
            self.run_started_monotonic = time.monotonic()
            started = self.run_started_monotonic
            self.run_stop_reason = ""
            self.run_paused = False
            self.run_pause_started = 0.0
            self.run_paused_total = 0.0
            self._stop_event.clear()
            self._recording = []
            self._reconnect_baseline = {
                "A": int(self.latest.get("load_reconnect_A", 0)),
                "B": int(self.latest.get("load_reconnect_B", 0)),
            }
            cursor = PathCursor(path)
            try:
                self.motion_authorized = True
                await self.link.send("start")
                while not self._stop_event.is_set():
                    if self.run_paused:
                        await asyncio.sleep(self.config.path_period_s)
                        continue
                    elapsed = time.monotonic() - started - self.run_paused_total
                    target_a, target_b, done = cursor.target(elapsed, self.latest)
                    if done:
                        self.run_stop_reason = "path complete"
                        break
                    await self.link.send(f"force {target_a:.3f} {target_b:.3f}")
                    await asyncio.sleep(self.config.path_period_s)
                    if elapsed > duration + 0.5:
                        self.run_stop_reason = "path duration guard"
                        break
            except Exception as error:
                if not self.run_stop_reason:
                    self.run_stop_reason = f"run error: {error}"
                raise
            finally:
                await self._send_stop_confirmed()
                samples = self._recording or []
                self._recording = None
                run_id = self.run_id
                reason = self.run_stop_reason or "stopped"
                self.run_id = None
                self.run_paused = False
                self.motion_authorized = False
                result = self._save_run(label, samples, reason, started, path=path, run_id=run_id)
            return result

    async def run_encoder_offset(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run one bounded encoder-inner differential offset and always stop."""
        async with self._run_lock:
            self._require_stopped()
            self._require_motion_ready()

            counts_a = float(body.get(
                "counts_per_turn_A",
                self.firmware_config.get("encoder_counts_per_turn_A", 0),
            ))
            counts_b = float(body.get(
                "counts_per_turn_B",
                self.firmware_config.get("encoder_counts_per_turn_B", 0),
            ))
            sign_a = int(body.get("count_sign_A", -1))
            sign_b = int(body.get("count_sign_B", 1))
            offset = float(body.get("offset_turns", 0.0))
            duration_s = float(body.get("duration_s", 3.0))
            common_kp = float(body.get("common_kp", 2000.0))
            common_kd = float(body.get("common_kd", 2.0))
            differential_kp = float(body.get("differential_kp", 2000.0))
            differential_kd = float(body.get("differential_kd", 2.0))
            deadband = float(body.get("deadband_turns", 0.001))
            max_pwm = int(body.get("max_pwm", self.config.max_encoder_pwm))
            rate = float(body.get("rate_turns_s", self.config.max_encoder_rate_turns_s))
            force_limit = float(body.get(
                "force_limit_gf",
                min(self.config.max_force_gf_A, self.config.max_force_gf_B),
            ))
            label = str(body.get("label", "encoder-offset"))

            if any(not math.isfinite(value) or value < 1 for value in (counts_a, counts_b)):
                raise ApiError("Encoder counts per turn must be finite and at least 1")
            if sign_a not in {-1, 1} or sign_b not in {-1, 1}:
                raise ApiError("Encoder count signs must be -1 or 1")
            if not math.isfinite(offset) or abs(offset) > self.config.max_encoder_offset_turns:
                raise ApiError(
                    f"offset_turns exceeds the confirmed limit of {self.config.max_encoder_offset_turns:g}"
                )
            if not math.isfinite(duration_s) or duration_s <= 0 or duration_s > self.config.max_run_s:
                raise ApiError(f"duration_s must be in (0, {self.config.max_run_s:g}]")
            gains = (common_kp, common_kd, differential_kp, differential_kd)
            if any(not math.isfinite(value) or value < 0 for value in gains):
                raise ApiError("Encoder gains must be finite and nonnegative")
            if not math.isfinite(deadband) or not 0 <= deadband <= 0.1:
                raise ApiError("deadband_turns must be between 0 and 0.1")
            if not 1 <= max_pwm <= self.config.max_encoder_pwm:
                raise ApiError(f"max_pwm must be between 1 and {self.config.max_encoder_pwm}")
            if not math.isfinite(rate) or not 0.001 <= rate <= self.config.max_encoder_rate_turns_s:
                raise ApiError(
                    f"rate_turns_s must be between 0.001 and {self.config.max_encoder_rate_turns_s:g}"
                )
            if not math.isfinite(force_limit) or not 1 <= force_limit <= min(
                self.config.max_force_gf_A,
                self.config.max_force_gf_B,
            ):
                raise ApiError("force_limit_gf exceeds the confirmed force envelope")

            await self._send_stop_confirmed()
            commands = [
                f"encoder_config {counts_a:g} {counts_b:g} {sign_a} {sign_b}",
                "encoder_inner {} {} {} {} {} {} {} {}".format(
                    common_kp,
                    common_kd,
                    differential_kp,
                    differential_kd,
                    deadband,
                    max_pwm,
                    rate,
                    self.config.max_encoder_offset_turns,
                ),
                f"encoder_limit {force_limit:g}",
                "encoder_diff 0",
                "mode encoder",
            ]
            for command in commands:
                await self.link.send(command)

            mode_deadline = time.monotonic() + 2.0
            while time.monotonic() < mode_deadline:
                if self.latest.get("run_mode") == 3 and self.latest.get("enabled") == 0:
                    break
                await asyncio.sleep(0.02)
            else:
                await self._send_stop_confirmed()
                raise ApiError(
                    "Encoder mode was not confirmed before start: "
                    f"enabled={self.latest.get('enabled')} run_mode={self.latest.get('run_mode')}"
                )

            run_spec = {
                "kind": "encoder_offset",
                "offset_turns": offset,
                "duration_s": duration_s,
                "counts_per_turn_A": counts_a,
                "counts_per_turn_B": counts_b,
                "count_sign_A": sign_a,
                "count_sign_B": sign_b,
                "common_kp": common_kp,
                "common_kd": common_kd,
                "differential_kp": differential_kp,
                "differential_kd": differential_kd,
                "deadband_turns": deadband,
                "max_pwm": max_pwm,
                "rate_turns_s": rate,
                "force_limit_gf": force_limit,
            }
            self.run_id = self._new_run_id(label)
            self.run_started_monotonic = time.monotonic()
            started = self.run_started_monotonic
            self.run_stop_reason = ""
            self._stop_event.clear()
            self._recording = []
            self._reconnect_baseline = {
                "A": int(self.latest.get("load_reconnect_A", 0)),
                "B": int(self.latest.get("load_reconnect_B", 0)),
            }
            try:
                self.motion_authorized = True
                await self.link.send("start")
                confirmation_deadline = time.monotonic() + 0.75
                while time.monotonic() < confirmation_deadline and not self.run_stop_reason:
                    if self.latest.get("enabled") == 1 and self.latest.get("run_mode") == 3:
                        break
                    await asyncio.sleep(0.02)
                else:
                    if not self.run_stop_reason:
                        self.run_stop_reason = (
                            "encoder start not confirmed: "
                            f"enabled={self.latest.get('enabled')} run_mode={self.latest.get('run_mode')}"
                        )

                if not self.run_stop_reason:
                    await self.link.send(f"encoder_diff {offset:g}")
                    motion_deadline = time.monotonic() + duration_s
                    while time.monotonic() < motion_deadline:
                        if self._stop_event.is_set() or self.run_stop_reason:
                            break
                        if self.latest.get("enabled") != 1:
                            self.run_stop_reason = "firmware disabled encoder output"
                            break
                        await asyncio.sleep(self.config.path_period_s)
                    if not self.run_stop_reason:
                        self.run_stop_reason = "encoder duration complete"
            except Exception as error:
                if not self.run_stop_reason:
                    self.run_stop_reason = f"encoder run error: {error}"
                raise
            finally:
                await self._send_stop_confirmed()
                samples = self._recording or []
                self._recording = None
                run_id = self.run_id
                reason = self.run_stop_reason or "stopped"
                self.run_id = None
                self.motion_authorized = False
                result = self._save_run(
                    label,
                    samples,
                    reason,
                    started,
                    path=run_spec,
                    run_id=run_id,
                )
            return result

    async def jog(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self._run_lock:
            return await self._jog(body)

    async def _jog(self, body: dict[str, Any]) -> dict[str, Any]:
        self._require_stopped()
        self._require_motion_ready()
        axis = str(body.get("axis", "common"))
        direction = str(body.get("direction", "+"))
        pwm = int(body.get("pwm", 8))
        duration_ms = int(body.get("duration_ms", 150))
        if axis not in {"common", "differential"} or direction not in {"+", "-"}:
            raise ApiError("Jog axis/direction must be common|differential and +|-")
        if not 1 <= pwm <= self.config.max_jog_pwm or not 50 <= duration_ms <= self.config.max_jog_ms:
            raise ApiError("Jog PWM or duration exceeds the safety envelope")
        limit_a = float(body.get("limit_A", self.config.max_target_gf_A))
        limit_b = float(body.get("limit_B", self.config.max_target_gf_B))
        if not 1 <= limit_a <= self.config.max_target_gf_A or not 1 <= limit_b <= self.config.max_target_gf_B:
            raise ApiError("Jog cutoff exceeds the safety envelope")
        command = f"jog {axis} {direction} {pwm} {duration_ms} {limit_a:.3f} {limit_b:.3f}"
        try:
            self.motion_authorized = True
            await self.link.send(command)
            await asyncio.sleep(duration_ms / 1000 + 0.3)
        finally:
            await self._send_stop_confirmed()
            self.motion_authorized = False
        return {"ok": True, "command": command, "latest": self.latest}

    async def manual_pwm(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self._run_lock:
            return await self._manual_pwm(body)

    async def _manual_pwm(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.config.allow_manual_pwm:
            raise ApiError("Manual PWM is disabled in safety.json", 423)
        self._require_stopped()
        self._require_motion_ready()
        selection = str(body.get("selection", "A"))
        pwm = int(body.get("pwm", 0))
        duration_s = float(body.get("duration_s", 0))
        if selection not in {"a", "b", "both", "none", "A", "B"}:
            raise ApiError("selection must be A, B, both, or none")
        if abs(pwm) > self.config.max_abs_pwm or duration_s <= 0 or duration_s > self.config.max_run_s:
            raise ApiError("Manual PWM or duration exceeds the safety envelope")
        self._stop_event.clear()
        try:
            self.motion_authorized = True
            for command in ("mode pwm", f"sel {selection}", f"pwm {pwm}", "start"):
                await self.link.send(command)
            await asyncio.wait_for(self._stop_event.wait(), timeout=duration_s)
        except asyncio.TimeoutError:
            pass
        finally:
            await self._send_stop_confirmed()
            self.motion_authorized = False
        return {"ok": True, "latest": self.latest}

    async def tare(self) -> dict[str, Any]:
        async with self._run_lock:
            return await self._tare()

    async def _tare(self) -> dict[str, Any]:
        if not self.config.allow_tare:
            raise ApiError("Agent tare is disabled in safety.json", 423)
        self._require_stopped()
        await self.link.send("tare")
        return {"ok": True, "warning": "Tare changes saved zero calibration; verify the arm was unloaded"}

    def list_runs(self) -> list[dict[str, Any]]:
        results = []
        for summary_path in sorted(self.data_dir.glob("*/summary.json"), reverse=True):
            with suppress(Exception):
                results.append(json.loads(summary_path.read_text(encoding="utf-8")))
        return results[:100]

    def get_run(self, run_id: str) -> dict[str, Any]:
        path = self._run_dir(run_id) / "summary.json"
        if not path.exists():
            raise ApiError("Run not found", 404)
        return json.loads(path.read_text(encoding="utf-8"))

    def _new_run_id(self, label: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", label).strip("-")[:40] or "run"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{slug}-{uuid.uuid4().hex[:6]}"

    def _run_dir(self, run_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
            raise ApiError("Invalid run id")
        return self.data_dir / run_id

    def _save_run(
        self,
        label: str,
        samples: list[dict[str, Any]],
        stop_reason: str,
        started: float,
        *,
        path: dict[str, Any] | None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        run_id = run_id or self._new_run_id(label)
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=False)
        for sample in samples:
            sample["elapsed_s"] = round(float(sample["host_time_s"]) - started, 6)
        (run_dir / "telemetry.jsonl").write_text(
            "".join(json.dumps(sample, separators=(",", ":"), sort_keys=True) + "\n" for sample in samples),
            encoding="utf-8",
        )
        fieldnames = sorted({key for sample in samples for key in sample if not key.startswith("_")})
        with (run_dir / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
            if fieldnames:
                writer.writeheader()
                writer.writerows(samples)
        if path is not None:
            (run_dir / "path.json").write_text(json.dumps(path, indent=2) + "\n", encoding="utf-8")
        write_svg_plot(samples, run_dir / "plot.svg")
        summary = summarize_samples(samples, stop_reason=stop_reason, max_abs_pwm=self.config.max_abs_pwm)
        encoder_samples = [sample for sample in samples if sample.get("run_mode") in {3, 4}]
        if encoder_samples:
            first = encoder_samples[0]
            last = encoder_samples[-1]
            summary["encoder"] = {
                "start_count_A": first.get("encoder_count_A"),
                "end_count_A": last.get("encoder_count_A"),
                "count_delta_A": _numeric_delta(last.get("encoder_count_A"), first.get("encoder_count_A")),
                "start_count_B": first.get("encoder_count_B"),
                "end_count_B": last.get("encoder_count_B"),
                "count_delta_B": _numeric_delta(last.get("encoder_count_B"), first.get("encoder_count_B")),
                "invalid_delta_A": _numeric_delta(last.get("encoder_invalid_A"), first.get("encoder_invalid_A")),
                "invalid_delta_B": _numeric_delta(last.get("encoder_invalid_B"), first.get("encoder_invalid_B")),
                "final_common_turns": last.get("encoder_common_turns"),
                "final_common_target": last.get("encoder_common_target"),
                "final_differential_turns": last.get("encoder_differential_turns"),
                "final_differential_target": last.get("encoder_differential_target"),
                "max_abs_common_error_turns": _max_abs(encoder_samples, "encoder_common_error"),
                "max_abs_differential_error_turns": _max_abs(encoder_samples, "encoder_differential_error"),
            }
        summary.update({
            "run_id": run_id,
            "label": label,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "artifacts": {
                "summary": str((run_dir / "summary.json").resolve()),
                "csv": str((run_dir / "telemetry.csv").resolve()),
                "jsonl": str((run_dir / "telemetry.jsonl").resolve()),
                "plot_svg": str((run_dir / "plot.svg").resolve()),
                **({"path": str((run_dir / "path.json").resolve())} if path is not None else {}),
            },
        })
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


def _numeric_delta(end: Any, start: Any) -> float | None:
    if isinstance(end, (int, float)) and isinstance(start, (int, float)):
        return float(end) - float(start)
    return None


def _max_abs(samples: list[dict[str, Any]], key: str) -> float | None:
    values = [abs(float(sample[key])) for sample in samples if isinstance(sample.get(key), (int, float))]
    return max(values) if values else None


def create_app(supervisor: Supervisor) -> web.Application:
    @web.middleware
    async def errors(request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]) -> web.StreamResponse:
        try:
            return await handler(request)
        except ApiError as error:
            return web.json_response({"ok": False, "error": str(error)}, status=error.status)
        except json.JSONDecodeError:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)

    async def body(request: web.Request) -> dict[str, Any]:
        return await request.json() if request.can_read_body else {}

    async def operator_page(_: web.Request) -> web.Response:
        html = Path(__file__).with_name("operator.html").read_text(encoding="utf-8")
        return web.Response(text=html, content_type="text/html")

    async def artifact(request: web.Request) -> web.StreamResponse:
        run_dir = supervisor._run_dir(request.match_info["run_id"]).resolve()
        path = (run_dir / request.match_info["name"]).resolve()
        if run_dir not in path.parents or not path.is_file():
            raise ApiError("Artifact not found", 404)
        return web.FileResponse(path)

    app = web.Application(middlewares=[errors])
    app.add_routes([
        web.get("/", operator_page),
        web.get("/v1/status", lambda _: web.json_response(supervisor.status())),
        web.post("/v1/stop", lambda request: _json(supervisor.normal_stop(str(request.query.get("reason", "agent requested stop"))))),
        web.post("/v1/runs/pause", lambda _: _json(supervisor.pause_run())),
        web.post("/v1/runs/resume", lambda _: _json(supervisor.resume_run())),
        web.post("/v1/emergency-stop", lambda request: _json(supervisor.emergency_stop(str(request.query.get("reason", "agent emergency stop"))))),
        web.post("/v1/configure/controller", lambda request: _json_body(request, body, supervisor.configure_controller)),
        web.post("/v1/configure/force", lambda request: _json_body(request, body, supervisor.configure_force)),
        web.post("/v1/runs", lambda request: _json_body(request, body, supervisor.run_path)),
        web.post("/v1/encoder-offset-runs", lambda request: _json_body(request, body, supervisor.run_encoder_offset)),
        web.post("/v1/recordings", lambda request: _record(request, body, supervisor)),
        web.post("/v1/jog", lambda request: _json_body(request, body, supervisor.jog)),
        web.post("/v1/manual-pwm", lambda request: _json_body(request, body, supervisor.manual_pwm)),
        web.post("/v1/tare", lambda _: _json(supervisor.tare())),
        web.get("/v1/runs", lambda _: web.json_response(supervisor.list_runs())),
        web.get("/v1/runs/{run_id}", lambda request: web.json_response(supervisor.get_run(request.match_info["run_id"]))),
        web.get("/artifacts/{run_id}/{name}", artifact),
        web.post("/operator/enable", lambda request: _operator_enable(request, body, supervisor)),
        web.post("/operator/disable", lambda _: _json(supervisor.emergency_stop("human operator disabled motion"))),
        web.post("/operator/emergency-stop", lambda _: _json(supervisor.emergency_stop("HUMAN EMERGENCY STOP"))),
    ])
    return app


async def _json(awaitable: Awaitable[Any]) -> web.Response:
    return web.json_response(await awaitable)


async def _json_body(
    request: web.Request,
    read_body: Callable[[web.Request], Awaitable[dict[str, Any]]],
    function: Callable[[dict[str, Any]], Awaitable[Any]],
) -> web.Response:
    return web.json_response(await function(await read_body(request)))


async def _record(request: web.Request, read_body: Callable[[web.Request], Awaitable[dict[str, Any]]], supervisor: Supervisor) -> web.Response:
    data = await read_body(request)
    return web.json_response(await supervisor.record(float(data.get("duration_s", 5)), str(data.get("label", "recording"))))


async def _operator_enable(request: web.Request, read_body: Callable[[web.Request], Awaitable[dict[str, Any]]], supervisor: Supervisor) -> web.Response:
    data = await read_body(request)
    return web.json_response(await supervisor.operator_enable(str(data.get("acknowledgement", ""))))


async def serve(config_path: Path) -> None:
    config = SafetyConfig.load(config_path)
    data_dir = Path(config.data_dir).resolve()
    supervisor = Supervisor(config, data_dir=data_dir)
    await supervisor.start()
    runner = web.AppRunner(create_app(supervisor))
    await runner.setup()
    site = web.TCPSite(runner, config.listen_host, config.listen_port)
    await site.start()
    print(f"SpiRobs supervisor: http://{config.listen_host}:{config.listen_port}/", flush=True)
    print(f"Robot: {config.robot_ws_url}", flush=True)
    print("STARTUP E-STOP IS LATCHED. A human must enable motion on the operator page.", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        await supervisor.close()
        await runner.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SpiRobs safety supervisor and local JSON API")
    parser.add_argument("--config", type=Path, default=default_config_path())
    args = parser.parse_args()
    try:
        asyncio.run(serve(args.config.resolve()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
