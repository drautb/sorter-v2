"""Tuning endpoints for runtime-adjustable parameters."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from toml_config import (
    getClassificationChannelRev01Config,
    setClassificationChannelRev01Config,
    getActiveTrackerType,
    setActiveTrackerType,
    getTrackerConfig,
    setTrackerConfig,
    getPulsePerceptionConfig,
    setPulsePerceptionConfig,
    getClassificationProviders,
    setClassificationProviders,
    getLinkMatchingConfig,
    setLinkMatchingConfig,
    getCameraDecodeConfig,
    setCameraDecodeConfig,
)
from classification.providers import COLOR_PROVIDER_SPECS, MOLD_PROVIDER_SPECS
from subsystems.classification_channel.two_piece.rev01_config import FIELD_META
from subsystems.feeder.pulse_perception.config import FIELD_META as PULSE_PERCEPTION_FIELD_META
from perception.tracker_config import TRACKER_SPECS

router = APIRouter()


@router.get("/api/tuning/classification-channel-rev01")
def get_cc_rev01_config() -> dict[str, Any]:
    return {
        "config": getClassificationChannelRev01Config(),
        "fields": FIELD_META,
    }


@router.post("/api/tuning/classification-channel-rev01")
def set_cc_rev01_config(body: dict[str, Any]) -> dict[str, Any]:
    try:
        updated = setClassificationChannelRev01Config(body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"config": updated}


@router.get("/api/tuning/feeder-pulse-perception")
def get_pulse_perception_config() -> dict[str, Any]:
    return {
        "config": getPulsePerceptionConfig(),
        "fields": PULSE_PERCEPTION_FIELD_META,
    }


@router.post("/api/tuning/feeder-pulse-perception")
def set_pulse_perception_config(body: dict[str, Any]) -> dict[str, Any]:
    try:
        updated = setPulsePerceptionConfig(body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"config": updated}


@router.get("/api/tuning/feeder-pulse-perception/hold")
def get_pulse_perception_hold() -> dict[str, Any]:
    """Each exit's hold after a fall, as measured from how long pieces take to land."""
    from subsystems.feeder.pulse_perception import landing_hold

    return landing_hold.get().report()


@router.get("/api/tuning/feeder-pulse-perception/autotune")
def get_pulse_perception_autotune_status() -> dict[str, Any]:
    from subsystems.feeder.pulse_perception.autotune import getAutoTuner

    try:
        return getAutoTuner().status()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/api/tuning/feeder-pulse-perception/autotune/start")
def start_pulse_perception_autotune(body: dict[str, Any] | None = None) -> dict[str, Any]:
    from subsystems.feeder.pulse_perception.autotune import getAutoTuner

    try:
        return getAutoTuner().start(body or {})
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/api/tuning/feeder-pulse-perception/autotune/stop")
def stop_pulse_perception_autotune(body: dict[str, Any] | None = None) -> dict[str, Any]:
    from subsystems.feeder.pulse_perception.autotune import getAutoTuner

    apply = (body or {}).get("apply", "baseline")
    if apply not in ("baseline", "best", "keep"):
        raise HTTPException(status_code=400, detail="apply must be baseline, best, or keep")
    try:
        return getAutoTuner().stop(apply)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/api/tuning/feeder-pulse-perception/autotune/background")
def set_pulse_perception_autotune_background(body: dict[str, Any] | None = None) -> dict[str, Any]:
    from subsystems.feeder.pulse_perception.autotune import getAutoTuner

    body = body or {}
    enabled = bool(body.get("enabled"))
    try:
        tuner = getAutoTuner()
        if enabled:
            return tuner.enableBackground(body)
        apply = body.get("apply", "baseline")
        if apply not in ("baseline", "best", "keep"):
            raise HTTPException(status_code=400, detail="apply must be baseline, best, or keep")
        return tuner.disableBackground(apply)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/api/tuning/feeder-pulse-perception/autotune/dataset")
def get_pulse_perception_autotune_dataset(limit: int = 5000) -> dict[str, Any]:
    import feeder_autotune_records

    return {"trials": feeder_autotune_records.listFeederAutotuneDataset(limit=limit)}


@router.get("/api/tuning/classification-providers")
def get_classification_providers() -> dict[str, Any]:
    active = getClassificationProviders()
    return {
        "active": active,
        "color_providers": [
            {"id": s.id, "label": s.label, "description": s.description}
            for s in COLOR_PROVIDER_SPECS.values()
        ],
        "mold_providers": [
            {"id": s.id, "label": s.label, "description": s.description}
            for s in MOLD_PROVIDER_SPECS.values()
        ],
    }


@router.post("/api/tuning/classification-providers")
def set_classification_providers(body: dict[str, Any]) -> dict[str, Any]:
    try:
        if "color_provider" in body and body["color_provider"] not in COLOR_PROVIDER_SPECS:
            raise ValueError(f"unknown color provider: {body['color_provider']}")
        if "mold_provider" in body and body["mold_provider"] not in MOLD_PROVIDER_SPECS:
            raise ValueError(f"unknown mold provider: {body['mold_provider']}")
        setClassificationProviders(body)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return get_classification_providers()


@router.get("/api/tuning/object-tracker")
def get_object_tracker_config() -> dict[str, Any]:
    # All trackers up front so the UI can switch between them client-side; the
    # active one is flagged separately.
    return {
        "active_type": getActiveTrackerType(),
        "trackers": [
            {
                "type": t,
                "label": spec.label,
                "description": spec.description,
                "fields": spec.field_meta,
                "config": getTrackerConfig(t),
            }
            for t, spec in TRACKER_SPECS.items()
        ],
    }


@router.post("/api/tuning/object-tracker")
def set_object_tracker_config(body: dict[str, Any]) -> dict[str, Any]:
    # Body may carry {type, config} to save one tracker's params and/or
    # {active_type} to switch the active tracker. The page sends both on Save.
    cfg_type = body.get("type")
    config = body.get("config")
    active_type = body.get("active_type")
    try:
        if cfg_type is not None and isinstance(config, dict):
            if cfg_type not in TRACKER_SPECS:
                raise ValueError(f"unknown tracker type: {cfg_type}")
            setTrackerConfig(cfg_type, config)
        if active_type is not None:
            if active_type not in TRACKER_SPECS:
                raise ValueError(f"unknown tracker type: {active_type}")
            setActiveTrackerType(active_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return get_object_tracker_config()


@router.get("/api/tuning/link-matching")
def get_link_matching() -> dict[str, Any]:
    import link_matcher
    import server.hive_models as hive_models

    installed = [
        {
            "local_id": e.get("local_id"),
            "name": e.get("name"),
            "model_id": e.get("model_id"),
            "downloaded_at": e.get("downloaded_at"),
        }
        for e in hive_models.list_installed_models()
        if e.get("purpose") == hive_models.PURPOSE_PIECE_LINK
    ]
    return {
        "config": getLinkMatchingConfig(),
        "installed": installed,
        "meta_features": link_matcher.META_FEATURES,
    }


@router.post("/api/tuning/link-matching")
def set_link_matching(body: dict[str, Any]) -> dict[str, Any]:
    import link_matcher

    try:
        updated = setLinkMatchingConfig(body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # Drop cached sessions so switching models (or re-enabling after a failed
    # load) takes effect without a restart.
    link_matcher.invalidateCache()
    return {"config": updated}


# The last reading of each camera's counters, so each GET can say how many
# frames a second were captured and decoded since the one before.
_last_counts: dict[str, tuple[float, int, int]] = {}


def _cameraRates(timing: dict[str, Any]) -> dict[str, dict[str, Any]]:
    import time

    from vision.camera import captureCounts

    now = time.monotonic()
    decoded = {
        c["camera"]: c["software"]["count"] + c["hardware"]["count"]
        for c in timing["cameras"]
    }
    rates: dict[str, dict[str, Any]] = {}
    for name, counts in captureCounts().items():
        captured, done = counts["captured"], decoded.get(name, 0)
        captured_fps = decoded_fps = None
        last = _last_counts.get(name)
        if last is not None and now - last[0] >= 0.5:
            seconds = now - last[0]
            # A counter going backwards means it was reset: no rate this time.
            if captured >= last[1]:
                captured_fps = round((captured - last[1]) / seconds, 1)
            if done >= last[2]:
                decoded_fps = round((done - last[2]) / seconds, 1)
        if last is None or now - last[0] >= 0.5:
            _last_counts[name] = (now, captured, done)
        rates[name] = {
            "captured_fps": captured_fps,
            "decoded_fps": decoded_fps,
            "ahead_dropped": counts["ahead_dropped"],
        }
    return rates


@router.get("/api/tuning/camera-decode")
def get_camera_decode() -> dict[str, Any]:
    # The settings, whether the hardware path can run here (checked the first
    # time it is asked for), and how long decodes take each way.
    from vision import hw_jpeg

    config = getCameraDecodeConfig()
    if config["hardware"]:
        hw_jpeg.available()
    timing = hw_jpeg.timingReport()
    return {
        "config": config,
        "hardware": hw_jpeg.status(),
        "timing": timing,
        "rates": _cameraRates(timing),
    }


@router.post("/api/tuning/camera-decode/reset-timing")
def reset_camera_decode_timing() -> dict[str, Any]:
    # Start the averages again, e.g. after turning a setting on or off.
    from vision import hw_jpeg

    hw_jpeg.resetTiming()
    return get_camera_decode()


@router.post("/api/tuning/camera-decode")
def set_camera_decode(body: dict[str, Any]) -> dict[str, Any]:
    # Takes effect on the next frame each camera reads: no restart.
    from vision.camera import setDecodeAhead, setDecodeHardware, setDecodeOnDemand

    try:
        updated = setCameraDecodeConfig(body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    setDecodeOnDemand(updated["on_demand"])
    setDecodeHardware(updated["hardware"])
    setDecodeAhead(updated["decode_ahead"])
    return get_camera_decode()
