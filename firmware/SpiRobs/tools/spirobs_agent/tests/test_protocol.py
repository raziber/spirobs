from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from spirobs_agent.protocol import (
    PathCursor,
    load_path,
    normalize_path,
    parse_telemetry_line,
    summarize_samples,
    validate_path,
    write_svg_plot,
)


class TelemetryTests(unittest.TestCase):
    def test_parse_dashboard_telemetry(self) -> None:
        parsed = parse_telemetry_line("mode_id:3\tenabled:1\tpull_A:12.5\tcontroller_type:2")
        self.assertEqual(parsed["mode_id"], 3)
        self.assertEqual(parsed["enabled"], 1)
        self.assertEqual(parsed["pull_A"], 12.5)

    def test_parse_config_and_stop(self) -> None:
        config = parse_telemetry_line("config:mode_id:3\tcalibration_saved_A:1")
        self.assertEqual(config["_kind"], "config")
        self.assertEqual(config["calibration_saved_A"], 1)
        stopped = parse_telemetry_line("Motors stopped: heartbeat timeout")
        self.assertEqual(stopped["reason"], "heartbeat timeout")


class PathTests(unittest.TestCase):
    def test_timeline_normalization_and_interpolation(self) -> None:
        path = normalize_path({"points": [
            {"time_s": 0, "force_A": 0, "force_B": 10},
            {"time_s": 2, "force_A": 20, "force_B": 30},
        ]})
        self.assertEqual(validate_path(path, max_a=50, max_b=50, max_duration_s=3), 2)
        a, b, done = PathCursor(path).target(1, {})
        self.assertEqual((a, b, done), (10, 20, False))

    def test_wait_step_requires_timeout(self) -> None:
        path = normalize_path({"steps": [{"type": "wait_until", "until_A": 5}]})
        with self.assertRaisesRegex(ValueError, "timeout_s"):
            validate_path(path, max_a=50, max_b=50, max_duration_s=3)

    def test_rejects_target_outside_envelope(self) -> None:
        path = normalize_path({"points": [
            {"time_s": 0, "force_A": 0, "force_B": 0},
            {"time_s": 1, "force_A": 51, "force_B": 0},
        ]})
        with self.assertRaisesRegex(ValueError, "safety target envelope"):
            validate_path(path, max_a=50, max_b=50, max_duration_s=3)

    def test_load_csv_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "path.csv"
            source.write_text("time_s,force_A,force_B\n0,0,0\n1.5,12,8\n", encoding="utf-8")
            path = load_path(source)
        self.assertEqual(path["points"][1], {"time_s": 1.5, "force_A": 12.0, "force_B": 8.0})


class ArtifactTests(unittest.TestCase):
    def test_summary_and_svg(self) -> None:
        samples = [
            {"host_time_s": 10.0, "pull_A": 0, "pull_B": 0, "target_A": 0, "target_B": 0, "pwm_A": 0, "pwm_B": 0},
            {"host_time_s": 11.0, "pull_A": 9, "pull_B": 11, "target_A": 10, "target_B": 10, "pwm_A": 25, "pwm_B": 10},
        ]
        summary = summarize_samples(samples, stop_reason="complete", max_abs_pwm=25)
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["axis_A"]["pwm_saturation_fraction"], 0.5)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plot.svg"
            write_svg_plot(samples, output)
            self.assertIn("pull_A", output.read_text(encoding="utf-8"))

    def test_operator_page_spacebar_is_emergency_stop(self) -> None:
        page = (Path(__file__).parents[1] / "src" / "spirobs_agent" / "operator.html").read_text(encoding="utf-8")
        self.assertIn('event.code !== "Space"', page)
        self.assertIn('event.preventDefault()', page)
        self.assertIn('emergencyStop("spacebar")', page)
        self.assertIn('/operator/emergency-stop', page)


if __name__ == "__main__":
    unittest.main()
