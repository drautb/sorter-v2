"""The colour strip on the classification channel: where the search found it,
its settings, a new search, and how its tiles read in the newest frame.

Nothing here talks to Hive: the search and the readings run on the machine.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException

from colour_strip import store
from colour_strip.finder import checks, find, readTiles, tileFlags
from colour_strip.model import (
    TILES,
    Detection,
    Reading,
    detectionToDict,
    readingToDict,
    settingSpecsPayload,
    settingsToDict,
)
from server import shared_state

router = APIRouter()

CAMERA_ROLE = "carousel"  # the classification channel's camera (zones.model.CAMERA_ROLE[4])
# Frames are taken this far apart from the camera's ring buffer, so the ones
# combined are not near-copies and a moving piece averages out.
FRAME_STRIDE = 10


def _captureThread():
    service = shared_state.camera_service
    if service is None:
        raise HTTPException(status_code=503, detail="The cameras are not running.")
    thread = service.get_capture_thread_for_role(CAMERA_ROLE)
    if thread is None:
        raise HTTPException(status_code=404, detail="No camera is set for the classification channel.")
    return thread


def _recentFrames(count: int) -> list:
    thread = _captureThread()
    ring = [f.raw for f in thread.drain_ring_buffer(count * FRAME_STRIDE) if getattr(f, "raw", None) is not None]
    frames = ring[::-1][::FRAME_STRIDE][:count][::-1]  # the newest, then every FRAME_STRIDE-th back; oldest first
    if not frames and thread.latest_frame is not None and thread.latest_frame.raw is not None:
        frames = [thread.latest_frame.raw]
    if not frames:
        raise HTTPException(status_code=503, detail="The classification camera has no picture yet.")
    return frames


def _checksPayload(readings: list[Optional[Reading]], detection: Detection, use_reference: bool) -> list[Dict[str, Any]]:
    reference = list(detection.reference) if use_reference else None
    return [
        {"key": c.key, "ok": c.ok, "message": c.message}
        for c in checks(readings, detection.settings, reference)
    ]


def _detectionPayload(detection: Optional[Detection]) -> Optional[Dict[str, Any]]:
    if detection is None:
        return None
    out = detectionToDict(detection)
    out["checks"] = _checksPayload(list(detection.reference), detection, use_reference=False)
    out["tile_flags"] = {
        r.name: tileFlags(r, detection.settings) for r in detection.reference
    }
    return out


@router.get("/api/colour-strip")
def getColourStrip() -> Dict[str, Any]:
    return {
        "tiles": [{"name": t.name, "bricklink_id": t.bricklink_id, "chromatic": t.chromatic} for t in TILES],
        "settings": settingsToDict(store.loadSettings()),
        "setting_specs": settingSpecsPayload(),
        "detection": _detectionPayload(store.loadDetection()),
    }


@router.put("/api/colour-strip/settings")
def putColourStripSettings(body: Dict[str, Any]) -> Dict[str, Any]:
    return {"settings": settingsToDict(store.saveSettings(body))}


@router.post("/api/colour-strip/detect")
def detectColourStrip() -> Dict[str, Any]:
    """Search the newest frames for the strip. A success replaces the saved
    detection; a failure says why and leaves the saved one as it was."""
    settings = store.loadSettings()
    result = find(_recentFrames(settings.frames), settings)
    if result.detection is not None:
        store.saveDetection(result.detection)
    return {
        "ok": result.detection is not None,
        "problems": result.problems,
        "candidates": result.candidates,
        "seconds": round(result.seconds, 3),
        "detection": _detectionPayload(result.detection if result.detection is not None else store.loadDetection()),
    }


@router.get("/api/colour-strip/live")
def liveColourStrip() -> Dict[str, Any]:
    """How the saved tiles read in the newest frame, against their reference."""
    detection = store.loadDetection()
    if detection is None:
        return {"detection": False}
    thread = _captureThread()
    frame = thread.latest_frame
    if frame is None or frame.raw is None:
        raise HTTPException(status_code=503, detail="The classification camera has no picture yet.")
    h, w = frame.raw.shape[:2]
    if (w, h) != detection.frame:
        return {
            "detection": True,
            "frame_mismatch": True,
            "message": f"The camera now sends {w} x {h}, the strip was found at "
            f"{detection.frame[0]} x {detection.frame[1]}. Detect it again.",
        }
    readings = readTiles(frame.raw, detection.tiles)
    tiles = []
    for tile, reading, ref in zip(detection.tiles, readings, detection.reference):
        tiles.append(
            {
                "name": tile.name,
                "reading": readingToDict(reading) if reading is not None else None,
                "flags": tileFlags(reading, detection.settings, ref),
            }
        )
    return {
        "detection": True,
        "frame_at": frame.timestamp,
        "tiles": tiles,
        "checks": _checksPayload(readings, detection, use_reference=True),
    }
