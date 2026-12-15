"""Real-time, always-flushed terminal progress logging for CompanyLens."""

from __future__ import annotations

from datetime import datetime
import threading

_LOCK = threading.Lock()


def log(stage: str, message: str) -> None:
    """Print a timestamped status line immediately (flush=True)."""
    now = datetime.now().strftime("%H:%M:%S")
    with _LOCK:
        print(f"[{now}] [{stage:<8}] {message}", flush=True)
