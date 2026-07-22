from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


BASE_URL = os.environ.get("SPIROBS_API_URL", "http://127.0.0.1:8767").rstrip("/")


def request(method: str, path: str, data: dict[str, Any] | None = None, *, timeout: float = 45.0) -> Any:
    payload = None if data is None else json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=payload,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        try:
            message = json.loads(body).get("error", body)
        except json.JSONDecodeError:
            message = body
        raise RuntimeError(f"SpiRobs API HTTP {error.code}: {message}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"SpiRobs supervisor unavailable at {BASE_URL}: {error.reason}") from error


def get(path: str) -> Any:
    return request("GET", path)


def post(path: str, data: dict[str, Any] | None = None, *, timeout: float = 45.0) -> Any:
    return request("POST", path, data, timeout=timeout)


def emergency_stop(reason: str) -> Any:
    return post("/v1/emergency-stop?reason=" + urllib.parse.quote(reason))
