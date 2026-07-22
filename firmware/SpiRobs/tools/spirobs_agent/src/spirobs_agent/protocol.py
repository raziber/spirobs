from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _value(text: str) -> Any:
    text = text.strip()
    if NUMBER.match(text):
        number = float(text)
        return int(number) if number.is_integer() else number
    return text


def parse_telemetry_line(line: str) -> dict[str, Any]:
    """Parse the dashboard's tab-separated key:value protocol."""
    original = line.strip()
    if not original:
        return {}
    kind = "telemetry"
    body = original
    if original.startswith("config:"):
        kind, body = "config", original[len("config:") :]
    elif original.startswith("controller_status:"):
        kind, body = "controller_status", original[len("controller_status:") :]
        body = "status:" + body
    elif original.startswith("tare_status:"):
        kind, body = "tare_status", original[len("tare_status:") :]
        body = "status:" + body
    elif original.startswith("Motors stopped:"):
        return {"_kind": "stop", "reason": original.split(":", 1)[1].strip(), "_raw": original}

    result: dict[str, Any] = {"_kind": kind, "_raw": original}
    for item in body.split("\t"):
        if ":" not in item:
            continue
        key, value = item.split(":", 1)
        if key:
            result[key.strip()] = _value(value)
    return result


def _number(source: dict[str, Any], keys: Iterable[str], default: float | None = None) -> float:
    for key in keys:
        value = source.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
        if isinstance(value, str):
            try:
                number = float(value.strip())
            except ValueError:
                continue
            if math.isfinite(number):
                return number
    if default is None:
        raise ValueError(f"Missing numeric field; expected one of {', '.join(keys)}")
    return default


def normalize_path(data: Any) -> dict[str, Any]:
    if isinstance(data, list):
        data = {"points": data}
    if not isinstance(data, dict):
        raise ValueError("Path must be an object or an array of timeline points")
    if isinstance(data.get("points"), list):
        points = []
        for raw in data["points"]:
            if not isinstance(raw, dict):
                raise ValueError("Every timeline point must be an object")
            time_s = _number(raw, ("time_s", "t_s", "seconds", "time", "t"), math.nan)
            if not math.isfinite(time_s):
                time_s = _number(raw, ("time_ms", "ms")) / 1000.0
            points.append(
                {
                    "time_s": time_s,
                    "force_A": _number(raw, ("force_A", "force_a", "forceA", "a", "motor_A"), 0.0),
                    "force_B": _number(raw, ("force_B", "force_b", "forceB", "b", "motor_B"), 0.0),
                }
            )
        points.sort(key=lambda point: point["time_s"])
        if len(points) < 2:
            raise ValueError("Timeline paths need at least two points")
        if points[0]["time_s"] < 0:
            raise ValueError("Timeline times cannot be negative")
        if points[0]["time_s"] > 0:
            points.insert(0, {**points[0], "time_s": 0.0})
        return {"kind": "timeline", "name": str(data.get("name", "timeline")), "points": points}
    if isinstance(data.get("steps"), list):
        steps = []
        for raw in data["steps"]:
            if not isinstance(raw, dict):
                raise ValueError("Every path step must be an object")
            step = dict(raw)
            step["type"] = str(step.get("type", "hold")).lower()
            steps.append(step)
        if not steps:
            raise ValueError("Step paths need at least one step")
        return {"kind": "steps", "name": str(data.get("name", "steps")), "steps": steps}
    raise ValueError("JSON paths need a points array or a steps array")


def load_path(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return normalize_path({"name": path.stem, "points": list(csv.DictReader(stream))})
    return normalize_path(json.loads(path.read_text(encoding="utf-8")))


def validate_path(path: dict[str, Any], *, max_a: float, max_b: float, max_duration_s: float) -> float:
    duration = 0.0
    targets: list[tuple[float, float]] = []
    if path["kind"] == "timeline":
        duration = float(path["points"][-1]["time_s"])
        targets = [(float(point["force_A"]), float(point["force_B"])) for point in path["points"]]
    else:
        current_a = current_b = 0.0
        for step in path["steps"]:
            kind = step["type"]
            if kind not in {"hold", "set", "ramp", "wait_until", "until"}:
                raise ValueError(f"Unknown step type: {kind}")
            if kind == "ramp":
                current_a = _number(step, ("to_A", "toA", "force_A", "forceA"), current_a)
                current_b = _number(step, ("to_B", "toB", "force_B", "forceB"), current_b)
                duration += _number(step, ("duration_s", "duration", "seconds"), 0.0)
            elif kind in {"wait_until", "until"}:
                timeout = _number(step, ("timeout_s", "timeout", "max_s"), math.nan)
                if not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError("wait_until steps require a positive timeout_s")
                current_a = _number(step, ("force_A", "forceA"), current_a)
                current_b = _number(step, ("force_B", "forceB"), current_b)
                duration += timeout
            else:
                current_a = _number(step, ("force_A", "forceA"), current_a)
                current_b = _number(step, ("force_B", "forceB"), current_b)
                duration += _number(step, ("duration_s", "duration", "seconds"), 0.0)
            targets.append((current_a, current_b))
    if duration <= 0 or duration > max_duration_s:
        raise ValueError(f"Path duration {duration:.3f}s is outside (0, {max_duration_s:.3f}s]")
    for force_a, force_b in targets:
        if force_a < 0 or force_a > max_a or force_b < 0 or force_b > max_b:
            raise ValueError(
                f"Path target A={force_a:g}, B={force_b:g} exceeds the safety target envelope "
                f"A=0..{max_a:g}, B=0..{max_b:g} gf"
            )
    return duration


@dataclass
class PathCursor:
    path: dict[str, Any]
    index: int = 0
    step_started_s: float = 0.0
    start_a: float = 0.0
    start_b: float = 0.0

    def target(self, elapsed_s: float, latest: dict[str, Any]) -> tuple[float, float, bool]:
        if self.path["kind"] == "timeline":
            points = self.path["points"]
            if elapsed_s >= points[-1]["time_s"]:
                return 0.0, 0.0, True
            right = next((i for i, point in enumerate(points) if point["time_s"] >= elapsed_s), 0)
            if right == 0:
                point = points[0]
                return point["force_A"], point["force_B"], False
            left_point, right_point = points[right - 1], points[right]
            span = max(0.001, right_point["time_s"] - left_point["time_s"])
            mix = min(1.0, max(0.0, (elapsed_s - left_point["time_s"]) / span))
            return (
                left_point["force_A"] + (right_point["force_A"] - left_point["force_A"]) * mix,
                left_point["force_B"] + (right_point["force_B"] - left_point["force_B"]) * mix,
                False,
            )

        for _ in range(16):
            steps = self.path["steps"]
            if self.index >= len(steps):
                return 0.0, 0.0, True
            step = steps[self.index]
            kind = step["type"]
            step_elapsed = elapsed_s - self.step_started_s
            duration = _number(step, ("duration_s", "duration", "seconds"), 0.0)
            target_a = _number(step, ("force_A", "forceA"), self.start_a)
            target_b = _number(step, ("force_B", "forceB"), self.start_b)
            if kind == "ramp":
                from_a = _number(step, ("from_A", "fromA"), self.start_a)
                from_b = _number(step, ("from_B", "fromB"), self.start_b)
                to_a = _number(step, ("to_A", "toA", "force_A", "forceA"), from_a)
                to_b = _number(step, ("to_B", "toB", "force_B", "forceB"), from_b)
                mix = 1.0 if duration <= 0 else min(1.0, max(0.0, step_elapsed / duration))
                if duration > 0 and step_elapsed < duration:
                    return from_a + (to_a - from_a) * mix, from_b + (to_b - from_b) * mix, False
                self._advance(elapsed_s, to_a, to_b)
                continue
            if kind in {"wait_until", "until"}:
                threshold_a = step.get("until_A", step.get("untilA", step.get("threshold_A")))
                threshold_b = step.get("until_B", step.get("untilB", step.get("threshold_B")))
                reached_a = threshold_a is None or float(latest.get("pull_A", -math.inf)) >= float(threshold_a)
                reached_b = threshold_b is None or float(latest.get("pull_B", -math.inf)) >= float(threshold_b)
                timeout = _number(step, ("timeout_s", "timeout", "max_s"))
                if (reached_a and reached_b) or step_elapsed >= timeout:
                    self._advance(elapsed_s, target_a, target_b)
                    continue
                return target_a, target_b, False
            if kind == "set" or duration <= 0 or step_elapsed >= duration:
                self._advance(elapsed_s, target_a, target_b)
                continue
            return target_a, target_b, False
        raise RuntimeError("Path advanced through too many zero-duration steps")

    def _advance(self, elapsed_s: float, target_a: float, target_b: float) -> None:
        self.index += 1
        self.step_started_s = elapsed_s
        self.start_a = target_a
        self.start_b = target_b


def summarize_samples(samples: list[dict[str, Any]], *, stop_reason: str, max_abs_pwm: int) -> dict[str, Any]:
    if not samples:
        return {"sample_count": 0, "stop_reason": stop_reason}
    result: dict[str, Any] = {
        "sample_count": len(samples),
        "duration_s": round(float(samples[-1]["host_time_s"]) - float(samples[0]["host_time_s"]), 4),
        "stop_reason": stop_reason,
    }
    for axis in ("A", "B"):
        pairs = [
            (float(sample[f"pull_{axis}"]), float(sample[f"target_{axis}"]))
            for sample in samples
            if isinstance(sample.get(f"pull_{axis}"), (int, float))
            and isinstance(sample.get(f"target_{axis}"), (int, float))
        ]
        if not pairs:
            continue
        errors = [measured - target for measured, target in pairs]
        result[f"axis_{axis}"] = {
            "peak_force_gf": round(max(measured for measured, _ in pairs), 4),
            "mae_gf": round(sum(abs(error) for error in errors) / len(errors), 4),
            "rmse_gf": round(math.sqrt(sum(error * error for error in errors) / len(errors)), 4),
            "max_abs_error_gf": round(max(abs(error) for error in errors), 4),
            "max_overshoot_gf": round(max(0.0, max(errors)), 4),
        }
        pwm_values = [abs(float(sample[f"pwm_{axis}"])) for sample in samples if isinstance(sample.get(f"pwm_{axis}"), (int, float))]
        if pwm_values:
            result[f"axis_{axis}"]["pwm_saturation_fraction"] = round(
                sum(value >= max_abs_pwm for value in pwm_values) / len(pwm_values), 4
            )
    return result


def write_svg_plot(samples: list[dict[str, Any]], path: Path) -> None:
    width, height, margin = 1000, 520, 55
    valid = [sample for sample in samples if isinstance(sample.get("host_time_s"), (int, float))]
    if not valid:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='600' height='120'><text x='20' y='60'>No samples</text></svg>", encoding="utf-8")
        return
    t0 = float(valid[0]["host_time_s"])
    duration = max(0.001, float(valid[-1]["host_time_s"]) - t0)
    values = [
        float(sample[key])
        for sample in valid
        for key in ("pull_A", "pull_B", "target_A", "target_B")
        if isinstance(sample.get(key), (int, float))
    ]
    ymin, ymax = min([0.0, *values]), max([1.0, *values])
    pad = max(1.0, (ymax - ymin) * 0.08)
    ymin, ymax = ymin - pad, ymax + pad

    def point(sample: dict[str, Any], key: str) -> str | None:
        if not isinstance(sample.get(key), (int, float)):
            return None
        x = margin + (float(sample["host_time_s"]) - t0) / duration * (width - 2 * margin)
        y = height - margin - (float(sample[key]) - ymin) / (ymax - ymin) * (height - 2 * margin)
        return f"{x:.1f},{y:.1f}"

    colors = {"pull_A": "#ef4444", "target_A": "#fca5a5", "pull_B": "#3b82f6", "target_B": "#93c5fd"}
    chunks = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='#0b1020'/>",
        f"<line x1='{margin}' y1='{height-margin}' x2='{width-margin}' y2='{height-margin}' stroke='#64748b'/>",
        f"<line x1='{margin}' y1='{margin}' x2='{margin}' y2='{height-margin}' stroke='#64748b'/>",
        f"<text x='{width/2}' y='{height-12}' text-anchor='middle' fill='#cbd5e1'>time (s)</text>",
        f"<text x='16' y='{height/2}' transform='rotate(-90 16 {height/2})' text-anchor='middle' fill='#cbd5e1'>force (gf)</text>",
    ]
    for key, color in colors.items():
        points = " ".join(value for sample in valid if (value := point(sample, key)) is not None)
        dash = " stroke-dasharray='8 5'" if key.startswith("target") else ""
        chunks.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2'{dash}/>")
    for index, (key, color) in enumerate(colors.items()):
        chunks.append(f"<text x='{margin + index * 145}' y='28' fill='{color}'>{key}</text>")
    chunks.append(f"<text x='{margin}' y='{margin-10}' fill='#cbd5e1'>{ymax:.1f} gf</text>")
    chunks.append(f"<text x='{margin}' y='{height-margin+18}' fill='#cbd5e1'>{ymin:.1f} gf</text>")
    chunks.append("</svg>")
    path.write_text("\n".join(chunks), encoding="utf-8")
