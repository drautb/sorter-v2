"""The machine's colour strip: the settings its search takes and where the
search last found it, as one ``colour_strip`` document in local_state.

The search's result is kept only when it succeeds: a failed search leaves the
strip found before it in place, so a piece parked over a tile cannot lose a
good detection.
"""

from __future__ import annotations

import threading
from typing import Any

import local_state

from .model import Detection, Settings, detectionFromDict, detectionToDict, settingsFromDict, settingsToDict

DOCUMENT_VERSION = 1

_lock = threading.Lock()


def _load() -> dict[str, Any]:
    state = local_state.get_colour_strip_state()
    return state if isinstance(state, dict) else {}


def _save(settings: Settings, detection: Detection | None) -> None:
    local_state.set_colour_strip_state(
        {
            "version": DOCUMENT_VERSION,
            "settings": settingsToDict(settings),
            "detection": detectionToDict(detection) if detection is not None else None,
        }
    )


def loadSettings() -> Settings:
    return settingsFromDict(_load().get("settings"))


def loadDetection() -> Detection | None:
    return detectionFromDict(_load().get("detection"))


def saveSettings(raw: Any) -> Settings:
    """Settings changed from what is posted, the rest kept. The saved detection
    stays until the next search, which uses the new settings."""
    with _lock:
        settings = settingsFromDict(raw, loadSettings())
        _save(settings, loadDetection())
        return settings


def saveDetection(detection: Detection) -> None:
    with _lock:
        _save(loadSettings(), detection)


def clearDetection() -> None:
    with _lock:
        _save(loadSettings(), None)
