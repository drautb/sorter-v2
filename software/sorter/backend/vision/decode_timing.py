"""How each camera's frames are doing: frames a second captured and decoded,
and how long a decode takes. Shown in the Cameras panel on Settings >
Performance."""

from __future__ import annotations

import threading
import time
from typing import Any, Optional


class _Timing:
    __slots__ = ("count", "total_ms", "failures", "size")

    def __init__(self) -> None:
        self.count = 0
        self.total_ms = 0.0
        self.failures = 0
        self.size: Optional[tuple[int, int]] = None


_lock = threading.Lock()
_timing: dict[str, _Timing] = {}  # by camera (capture thread name)
_total_decodes: dict[str, int] = {}


def recordDecode(camera: str, ms: Optional[float], size: Optional[tuple[int, int]] = None) -> None:
    """One decode of ``camera``'s frame; ``ms`` None when it failed."""
    with _lock:
        t = _timing.get(camera or "?")
        if t is None:
            t = _timing[camera or "?"] = _Timing()
        if ms is None:
            t.failures += 1
            return
        t.count += 1
        t.total_ms += ms
        _total_decodes[camera or "?"] = _total_decodes.get(camera or "?", 0) + 1
        if size is not None:
            t.size = size


def decodeCounts() -> dict[str, int]:
    """Frames decoded since the start, per camera (never reset by
    resetTiming's averages: the history's rates difference these)."""
    with _lock:
        return dict(_total_decodes)


def resetTiming() -> None:
    with _lock:
        _timing.clear()
    _last.clear()


# The previous reading of each camera's counters, and the rates worked out
# from it, so each request can say what happened since the one before. A
# request that comes less than a second after the last gets the same rates.
_MIN_WINDOW_S = 1.0
_last: dict[str, tuple[float, int, int]] = {}
_rates: dict[str, tuple[Optional[float], Optional[float]]] = {}


def report() -> list[dict[str, Any]]:
    from .camera import captureCounts

    now = time.monotonic()
    counts = captureCounts()
    with _lock:
        timing = {
            name: (t.count, t.total_ms, t.failures, t.size) for name, t in _timing.items()
        }
    out = []
    for name in sorted(set(counts) | set(timing)):
        captured = counts.get(name, {}).get("captured", 0)
        decoded, total_ms, failures, size = timing.get(name, (0, 0.0, 0, None))
        last = _last.get(name)
        if last is None or now - last[0] >= _MIN_WINDOW_S:
            if last is not None:
                seconds = now - last[0]
                # A counter that went backwards was reset: no rate this time.
                _rates[name] = (
                    round((captured - last[1]) / seconds, 1) if captured >= last[1] else None,
                    round((decoded - last[2]) / seconds, 1) if decoded >= last[2] else None,
                )
            _last[name] = (now, captured, decoded)
        captured_fps, decoded_fps = _rates.get(name, (None, None))
        out.append(
            {
                "camera": name,
                "size": f"{size[0]}x{size[1]}" if size else None,
                "captured_fps": captured_fps,
                "decoded_fps": decoded_fps,
                "decodes": decoded,
                "decode_ms": round(total_ms / decoded, 2) if decoded else None,
                "failures": failures,
                "ahead_dropped": counts.get(name, {}).get("ahead_dropped", 0),
            }
        )
    return out
