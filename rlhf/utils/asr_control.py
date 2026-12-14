"""Authenticated system-model control for the ASR service."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def _wait_for_asr(base: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                "ASR service did not become ready before the model switch"
            ) from last_error
        try:
            with urllib.request.urlopen(
                f"{base}/api/model-publication",
                timeout=min(5.0, remaining),
            ) as response:
                if response.headers.get_content_type() != "application/json":
                    raise ValueError("ASR readiness endpoint did not return JSON")
                data = json.loads(response.read(1024 * 1024 + 1))
                reload_state = data.get("reload") if isinstance(data, dict) else None
                if isinstance(reload_state, dict) and reload_state.get("available"):
                    return
                last_error = RuntimeError("ASR runtime is not available")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(min(1.0, max(0.0, remaining)))


def switch_asr_base_model(
    model_id: str,
    *,
    timeout_s: float = 900,
    readiness_timeout_s: float = 120,
) -> dict:
    base = os.environ.get("VOICEGRADER_ASR_URL", "").rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Invalid ASR service URL")
    token_file = os.environ.get("VOICEGRADER_BRIDGE_TOKEN_FILE", "")
    token = Path(token_file).read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError("Invalid model-bridge credential")
    _wait_for_asr(base, readiness_timeout_s)
    body = json.dumps({"base_model_id": model_id}).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/api/system-model",
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            if response.headers.get_content_type() != "application/json":
                raise ValueError("ASR model switch did not return JSON")
            data = json.loads(response.read(1024 * 1024 + 1))
    except urllib.error.HTTPError as exc:
        detail = exc.read(65536).decode("utf-8", errors="replace")
        raise RuntimeError(f"ASR model switch failed ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "ASR service became unavailable during the model switch"
        ) from exc
    if not isinstance(data, dict) or data.get("base_model_id") != model_id:
        raise RuntimeError("ASR reported a different base model after switching")
    if data.get("state") != "stock" or data.get("loaded_publication_id"):
        raise RuntimeError("ASR did not activate the selected stock base model")
    return data
