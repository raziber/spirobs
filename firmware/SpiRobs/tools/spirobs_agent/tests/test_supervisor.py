from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from aiohttp import WSMsgType, web

from spirobs_agent.config import SafetyConfig
from spirobs_agent.supervisor import Supervisor


class SimulatedRobot:
    def __init__(self) -> None:
        self.enabled = 0
        self.target_a = 0.0
        self.target_b = 0.0
        self.run_mode = 0
        self.encoder_count_a = 0
        self.encoder_count_b = 0
        self.encoder_counts_per_turn_a = 383.6
        self.encoder_counts_per_turn_b = 383.6
        self.encoder_sign_a = -1
        self.encoder_sign_b = 1
        self.encoder_offset = 0.0
        self.force_override_a: float | None = None
        self.delay_stop_ack = False
        self.encoder_mode_delay_s = 0.0
        self.commands: list[str] = []
        self.clients: set[web.WebSocketResponse] = set()
        self.runner: web.AppRunner | None = None
        self.telemetry_task: asyncio.Task[None] | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/", self.websocket)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"ws://127.0.0.1:{port}/"
        self.telemetry_task = asyncio.create_task(self.telemetry_loop())

    async def close(self) -> None:
        if self.telemetry_task:
            self.telemetry_task.cancel()
            try:
                await self.telemetry_task
            except asyncio.CancelledError:
                pass
        if self.runner:
            await self.runner.cleanup()

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        self.clients.add(socket)
        try:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    continue
                command = message.data.strip()
                self.commands.append(command)
                if command == "?":
                    await socket.send_str(
                        "config:mode_id:3\tcalibration_saved_A:1\tcalibration_saved_B:1"
                        "\tencoder_counts_per_turn_A:383.6\tencoder_counts_per_turn_B:383.6"
                    )
                elif command == "start":
                    self.enabled = 1
                elif command == "stop":
                    self.enabled = 0
                    if self.delay_stop_ack:
                        asyncio.create_task(self.send_line_later("Motors stopped: command", 0.06))
                elif command == "mode encoder":
                    if self.encoder_mode_delay_s:
                        asyncio.create_task(self.set_run_mode_later(3, self.encoder_mode_delay_s))
                    else:
                        self.run_mode = 3
                elif command.startswith("mode "):
                    self.run_mode = 1 if command == "mode force" else 0
                elif command.startswith("encoder_config "):
                    _, counts_a, counts_b, sign_a, sign_b = command.split()
                    self.encoder_counts_per_turn_a = float(counts_a)
                    self.encoder_counts_per_turn_b = float(counts_b)
                    self.encoder_sign_a = int(sign_a)
                    self.encoder_sign_b = int(sign_b)
                elif command.startswith("encoder_diff "):
                    self.encoder_offset = float(command.split()[1])
                elif command.startswith("force "):
                    _, first, second = command.split()
                    self.target_a, self.target_b = float(first), float(second)
        finally:
            self.clients.discard(socket)
        return socket

    async def send_line_later(self, line: str, delay_s: float) -> None:
        await asyncio.sleep(delay_s)
        for socket in list(self.clients):
            if not socket.closed:
                await socket.send_str(line)

    async def set_run_mode_later(self, run_mode: int, delay_s: float) -> None:
        await asyncio.sleep(delay_s)
        self.run_mode = run_mode

    async def telemetry_loop(self) -> None:
        while True:
            if self.enabled and self.run_mode == 3 and self.encoder_offset != 0:
                direction = 1 if self.encoder_offset > 0 else -1
                self.encoder_count_a -= direction
                self.encoder_count_b -= direction
            turns_a = self.encoder_sign_a * self.encoder_count_a / self.encoder_counts_per_turn_a
            turns_b = self.encoder_sign_b * self.encoder_count_b / self.encoder_counts_per_turn_b
            common_turns = 0.5 * (turns_a + turns_b)
            differential_turns = 0.5 * (turns_a - turns_b)
            pull_a = self.force_override_a if self.force_override_a is not None else self.target_a
            line = (
                f"mode_id:3\trun_mode:{self.run_mode}\tenabled:{self.enabled}"
                f"\tencoder_count_A:{self.encoder_count_a}\tencoder_count_B:{self.encoder_count_b}"
                "\tencoder_invalid_A:0\tencoder_invalid_B:0"
                f"\tencoder_common_turns:{common_turns}\tencoder_common_target:0"
                f"\tencoder_differential_turns:{differential_turns}"
                f"\tencoder_differential_target:{self.encoder_offset}"
                f"\tencoder_common_error:{-common_turns}"
                f"\tencoder_differential_error:{self.encoder_offset - differential_turns}"
                f"\tpull_A:{pull_a}\tpull_B:{self.target_b}"
                f"\ttarget_A:{self.target_a}\ttarget_B:{self.target_b}"
                "\tpwm_A:5\tpwm_B:5\tload_valid_A:1\tload_valid_B:1"
                "\tload_reconnect_A:0\tload_reconnect_B:0"
            )
            for socket in list(self.clients):
                if not socket.closed:
                    await socket.send_str(line)
            await asyncio.sleep(0.02)


async def wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("condition was not reached")
        await asyncio.sleep(0.01)


class SupervisorIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.robot = SimulatedRobot()
        await self.robot.start()
        self.temp = tempfile.TemporaryDirectory()
        config = replace(
            SafetyConfig(),
            robot_ws_url=self.robot.url,
            limits_confirmed_by_human=True,
            max_force_gf_A=50,
            max_force_gf_B=50,
            max_target_gf_A=40,
            max_target_gf_B=40,
            max_abs_pwm=25,
            max_controller_pwm=25,
            max_run_s=2,
            telemetry_timeout_s=0.2,
            path_period_s=0.02,
        )
        self.supervisor = Supervisor(config, data_dir=Path(self.temp.name))
        await self.supervisor.start()
        await wait_for(lambda: bool(self.supervisor.latest) and bool(self.supervisor.firmware_config))

    async def asyncTearDown(self) -> None:
        await self.supervisor.close()
        await self.robot.close()
        self.temp.cleanup()

    async def test_bounded_run_records_and_stops(self) -> None:
        await self.supervisor.operator_enable("I CONFIRM THE AREA IS CLEAR")
        result = await self.supervisor.run_path({
            "label": "integration",
            "path": {"points": [
                {"time_s": 0, "force_A": 0, "force_B": 0},
                {"time_s": 0.12, "force_A": 10, "force_B": 8},
                {"time_s": 0.24, "force_A": 10, "force_B": 8},
            ]},
            "limit_A": 20,
            "limit_B": 20,
            "ramp_gf_s": 25,
        })
        self.assertEqual(result["stop_reason"], "path complete")
        self.assertGreater(result["sample_count"], 3)
        self.assertTrue(Path(result["artifacts"]["plot_svg"]).is_file())
        self.assertEqual(self.robot.enabled, 0)
        self.assertIn("start", self.robot.commands)
        self.assertIn("stop", self.robot.commands)
        await asyncio.sleep(0.08)
        self.assertTrue(self.supervisor.operator_enabled)
        self.assertFalse(self.supervisor.estop_latched)

    async def test_saturated_proportional_controller_is_forwarded(self) -> None:
        result = await self.supervisor.configure_controller({
            "type": "saturated",
            "kp1": 1000.5,
            "kp2": 750.25,
            "deadband_gf": 5000.0,
            "pull_pwm": 20,
            "release_pwm": 0,
        })

        self.assertTrue(result["ok"])
        self.assertTrue(result["command"].startswith("control saturated 1000.5 0.0 0.04 750.25"))
        await wait_for(lambda: result["command"] in self.robot.commands)

    async def test_force_violation_latches_human_reset(self) -> None:
        await self.supervisor.operator_enable("I CONFIRM THE AREA IS CLEAR")
        self.supervisor.motion_authorized = True
        self.robot.enabled = 1
        self.robot.force_override_a = 60
        await wait_for(lambda: self.supervisor.estop_reason.startswith("force A"))
        self.assertTrue(self.supervisor.estop_latched)
        self.assertFalse(self.supervisor.operator_enabled)
        await wait_for(lambda: self.robot.enabled == 0)

    async def test_path_can_pause_and_resume(self) -> None:
        await self.supervisor.operator_enable("I CONFIRM THE AREA IS CLEAR")
        task = asyncio.create_task(self.supervisor.run_path({
            "label": "pause-resume",
            "path": {"points": [
                {"time_s": 0, "force_A": 5, "force_B": 5},
                {"time_s": 0.5, "force_A": 10, "force_B": 10},
            ]},
            "limit_A": 20,
            "limit_B": 20,
            "ramp_gf_s": 25,
        }))
        await wait_for(lambda: self.supervisor.run_id is not None)
        await self.supervisor.pause_run()
        self.assertTrue(self.supervisor.status()["active_run_paused"])
        await asyncio.sleep(0.08)
        await self.supervisor.resume_run()
        result = await task
        self.assertEqual(result["stop_reason"], "path complete")

    async def test_unowned_motor_output_trips_even_when_human_enabled(self) -> None:
        await self.supervisor.operator_enable("I CONFIRM THE AREA IS CLEAR")
        self.robot.enabled = 1
        await wait_for(lambda: "outside a supervisor-authorized" in self.supervisor.estop_reason)
        self.assertTrue(self.supervisor.estop_latched)
        await wait_for(lambda: self.robot.enabled == 0)

    async def test_encoder_offset_run_records_and_stops(self) -> None:
        await self.supervisor.operator_enable("I CONFIRM THE AREA IS CLEAR")
        self.robot.delay_stop_ack = True
        self.robot.encoder_mode_delay_s = 0.1
        result = await self.supervisor.run_encoder_offset({
            "label": "encoder-integration",
            "counts_per_turn_A": 383.6,
            "counts_per_turn_B": 383.6,
            "offset_turns": 0.02,
            "duration_s": 0.15,
            "common_kp": 20000,
            "differential_kp": 20000,
            "max_pwm": 10,
            "force_limit_gf": 20,
        })
        self.assertEqual(result["stop_reason"], "encoder duration complete")
        self.assertIn("encoder", result)
        self.assertNotEqual(result["encoder"]["count_delta_A"], 0)
        self.assertEqual(self.robot.enabled, 0)
        self.assertIn("mode encoder", self.robot.commands)
        self.assertTrue(any(command.startswith("encoder_inner 20000.0 2.0 20000.0 2.0") for command in self.robot.commands))
        self.assertIn("encoder_diff 0.02", self.robot.commands)
        self.assertIn("stop", self.robot.commands)

    async def test_encoder_offset_above_confirmed_limit_is_rejected(self) -> None:
        await self.supervisor.operator_enable("I CONFIRM THE AREA IS CLEAR")
        with self.assertRaisesRegex(RuntimeError, "confirmed limit"):
            await self.supervisor.run_encoder_offset({
                "counts_per_turn_A": 383.6,
                "counts_per_turn_B": 383.6,
                "offset_turns": self.supervisor.config.max_encoder_offset_turns + 0.01,
            })


if __name__ == "__main__":
    unittest.main()
