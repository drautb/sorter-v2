"""The machine's colour strip: the settings its search takes, where the search
last found it, whether its readings are recorded, and a log of its searches,
as one ``colour_strip`` document in local_state.

The search's result is kept only when it succeeds: a failed search leaves the
strip found before it in place, so a piece parked over a tile cannot lose a
good detection.

Whoever keeps a copy of the strip (the recorder, on the capture path, which
must not read the database per frame) subscribes and is told of every save.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import local_state

from .model import Detection, Settings, detectionFromDict, detectionToDict, settingsFromDict, settingsToDict

DOCUMENT_VERSION = 1
SEARCHES_KEPT = 20

_lock = threading.Lock()
_listeners: list[Callable[[], None]] = []


def _load() -> dict[str, Any]:
    state = local_state.get_colour_strip_state()
    return state if isinstance(state, dict) else {}


def _save(change: Callable[[dict[str, Any]], None]) -> None:
    with _lock:
        doc = _load()
        change(doc)
        doc["version"] = DOCUMENT_VERSION
        local_state.set_colour_strip_state(doc)
    for listener in list(_listeners):
        try:
            listener()
        except Exception:
            pass


def loadSettings() -> Settings:
    return settingsFromDict(_load().get("settings"))


def loadDetection() -> Detection | None:
    return detectionFromDict(_load().get("detection"))


def recordingEnabled() -> bool:
    """Whether readings are recorded while a strip is found: on unless the
    person turned it off."""
    return _load().get("recording") is not False


def searches() -> list[dict[str, Any]]:
    """The latest searches, newest first: when, what started it ("manual" or
    what the recorder saw), whether it found the strip, and why not."""
    out = _load().get("searches")
    return [s for s in out if isinstance(s, dict)] if isinstance(out, list) else []


def saveSettings(raw: Any) -> Settings:
    """Settings changed from what is posted, the rest kept. The saved detection
    stays until the next search, which uses the new settings."""
    out: list[Settings] = []

    def change(doc: dict[str, Any]) -> None:
        settings = settingsFromDict(raw, settingsFromDict(doc.get("settings")))
        doc["settings"] = settingsToDict(settings)
        out.append(settings)

    _save(change)
    return out[0]


def saveDetection(detection: Detection) -> None:
    _save(lambda doc: doc.__setitem__("detection", detectionToDict(detection)))


def clearDetection() -> None:
    _save(lambda doc: doc.__setitem__("detection", None))


def setRecording(enabled: bool) -> None:
    _save(lambda doc: doc.__setitem__("recording", bool(enabled)))


def logSearch(trigger: str, ok: bool, problem: str | None) -> dict[str, Any]:
    entry = {"at": round(time.time(), 3), "trigger": trigger, "ok": bool(ok), "problem": problem}

    def change(doc: dict[str, Any]) -> None:
        kept = doc.get("searches") if isinstance(doc.get("searches"), list) else []
        doc["searches"] = [entry, *kept][:SEARCHES_KEPT]

    _save(change)
    return entry


def scoredWith() -> str | None:
    """The guessing method every stored reading was last guessed with."""
    value = _load().get("scored_with")
    return value if isinstance(value, str) else None


def setScoredWith(method: str) -> None:
    _save(lambda doc: doc.__setitem__("scored_with", method))


def subscribe(listener: Callable[[], None]) -> Callable[[], None]:
    _listeners.append(listener)

    def unsubscribe() -> None:
        if listener in _listeners:
            _listeners.remove(listener)

    return unsubscribe
