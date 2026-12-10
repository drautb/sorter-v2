"""The colour strip on the classification channel: where the search found it,
its settings, a new search, and how its tiles read in the newest frame.

Nothing here talks to Hive: the search and the readings run on the machine.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from colour_strip import readings, recorder, store
from colour_strip.frames import NoFrames, captureThread, recentFrames
from colour_strip.finder import checks, readTiles, tileFlags
from colour_strip.model import (
    TILES,
    Detection,
    Reading,
    detectionToDict,
    readingToDict,
    settingSpecsPayload,
    settingsToDict,
)

router = APIRouter()


def _recentFrames(count: int) -> list:
    try:
        return recentFrames(count)
    except NoFrames as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


def _captureThread():
    try:
        return captureThread()
    except NoFrames as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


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
        "recording": recorder.get().status(),
    }


@router.put("/api/colour-strip/settings")
def putColourStripSettings(body: Dict[str, Any]) -> Dict[str, Any]:
    return {"settings": settingsToDict(store.saveSettings(body))}


@router.post("/api/colour-strip/detect")
def detectColourStrip() -> Dict[str, Any]:
    """Search the newest frames for the strip. A success replaces the saved
    detection; a failure says why and leaves the saved one as it was."""
    _recentFrames(1)  # no camera or no picture: say so rather than log a search
    result = recorder.get().search("manual")
    return {
        "ok": result.detection is not None,
        "problems": result.problems,
        "candidates": result.candidates,
        "seconds": round(result.seconds, 3),
        "detection": _detectionPayload(result.detection if result.detection is not None else store.loadDetection()),
        "recording": recorder.get().status(),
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


@router.get("/api/colour-strip/recording")
def getRecording() -> Dict[str, Any]:
    return recorder.get().status()


@router.put("/api/colour-strip/recording")
def putRecording(body: Dict[str, Any]) -> Dict[str, Any]:
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="Send {\"enabled\": true} or false.")
    store.setRecording(enabled)
    return recorder.get().status()


@router.get("/api/colour-strip/readings.csv")
def exportCsv() -> StreamingResponse:
    return StreamingResponse(
        readings.csvLines(readings.iterExport()),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="colour-strip-readings.csv"'},
    )


@router.get("/api/colour-strip/readings.jsonl")
def exportJsonl() -> StreamingResponse:
    return StreamingResponse(
        (readings.jsonLine(item) for item in readings.iterExport()),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="colour-strip-readings.jsonl"'},
    )
