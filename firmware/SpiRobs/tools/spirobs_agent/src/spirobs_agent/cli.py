from __future__ import annotations

import argparse
import asyncio
import json

from aiohttp import ClientSession

from . import api_client


async def direct_stop(robot_url: str, repeats: int) -> None:
    """Bypass the supervisor and send stop directly over the robot WebSocket."""
    async with ClientSession() as session:
        async with session.ws_connect(robot_url, timeout=2) as socket:
            for _ in range(repeats):
                await socket.send_str("force 0 0")
                await socket.send_str("stop")
                await asyncio.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description="SpiRobs supervisor client and direct software stop")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("stop")
    emergency = sub.add_parser("emergency-stop")
    emergency.add_argument("--reason", default="human CLI emergency stop")
    direct = sub.add_parser("direct-stop")
    direct.add_argument("--robot", default="ws://192.168.1.131:81/")
    direct.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.command == "status":
        result = api_client.get("/v1/status")
    elif args.command == "stop":
        result = api_client.post("/v1/stop")
    elif args.command == "emergency-stop":
        result = api_client.emergency_stop(args.reason)
    else:
        try:
            asyncio.run(direct_stop(args.robot, args.repeats))
            result = {"ok": True, "message": f"Sent {args.repeats} direct stop bursts to {args.robot}"}
        except Exception as error:
            result = {"ok": False, "error": str(error), "warning": "Use the physical power-cut E-stop now"}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
