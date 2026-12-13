"""Thread-safe Gemini CLI client with exact token and cost tracking."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Pricing per 1M tokens (USD) for Gemini Flash-class models (approximate public rates)
MODEL_PRICING_PER_1M = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50, "cached": 0.03},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40, "cached": 0.01},
    "gemini-3.8-flash": {"input": 0.30, "output": 2.50, "cached": 0.03},
    "default": {"input": 0.30, "output": 2.50, "cached": 0.03},
}

_LEDGER_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
MIN_CALL_INTERVAL_SEC = 6.5  # ~9.2 RPM max, safely under 15 RPM and 250k TPM Free Tier limits


def _wait_rate_limit() -> None:
    global _LAST_CALL_TS
    with _RATE_LOCK:
        now = time.time()
        wait = MIN_CALL_INTERVAL_SEC - (now - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.time()


@dataclass
class LLMResult:
    text: str
    models: dict[str, Any]
    latency_ms: int
    raw_json: dict[str, Any]


def _append_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False)
    with _LEDGER_LOCK:
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def call_gemini(
    prompt: str,
    *,
    model: str = "gemini-2.5-flash",
    role: str = "planner",
    case_id: str | None = None,
    ledger_path: Path | None = None,
    max_retries: int = 4,
    timeout_sec: int = 120,
    cwd: Path | None = None,
) -> LLMResult:
    """Invoke Gemini CLI in headless JSON mode and record token usage."""
    cmd = [
        "gemini",
        "--skip-trust",
        "-m",
        model,
        "-p",
        prompt,
        "--output-format",
        "json",
    ]
    last_err: Exception | None = None
    for attempt in range(max_retries):
        _wait_rate_limit()
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env={**os.environ, "GEMINI_CLI_TRUST_WORKSPACE": "true"},
            )
            elapsed_ms = int((time.time() - t0) * 1000)
            stdout = proc.stdout.strip()
            # Find JSON object in stdout (skipping terminal warnings)
            idx = stdout.find("{")
            if proc.returncode != 0 or idx == -1:
                raise RuntimeError(
                    f"Gemini CLI failed (rc={proc.returncode}): {proc.stderr[:400]} | {stdout[:400]}"
                )
            data = json.loads(stdout[idx:])
            resp_text = data.get("response", "")
            models_stats = data.get("stats", {}).get("models", {})
            if ledger_path is not None:
                _append_ledger(
                    ledger_path,
                    {
                        "ts": time.time(),
                        "case_id": case_id,
                        "role": role,
                        "requested_model": model,
                        "latency_ms": elapsed_ms,
                        "models": models_stats,
                    },
                )
            return LLMResult(
                text=resp_text,
                models=models_stats,
                latency_ms=elapsed_ms,
                raw_json=data,
            )
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                msg = str(exc).lower()
                if "quota" in msg or "173" in msg or "rate" in msg or "429" in msg:
                    time.sleep(40)
                else:
                    time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Gemini CLI failed after {max_retries} attempts: {last_err}")


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the outermost JSON object from an LLM response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {cleaned[:300]}")
    return json.loads(cleaned[start : end + 1])
