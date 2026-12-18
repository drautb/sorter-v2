"""Settings > Performance's Cameras panel: frame rates and decode times."""

import cv2
import numpy as np

import vision.camera as camera
from server.routers import system
from vision import decode_timing


def _jpeg(w: int = 64, h: int = 48) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 90, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_decodes_are_timed_per_camera() -> None:
    decode_timing.resetTiming()
    for _ in range(3):
        assert camera._decode_jpeg(_jpeg(), camera="c_channel_2").shape == (48, 64, 3)
    assert camera._decode_jpeg(b"\xff\xd8broken", camera="c_channel_2") is None
    (row,) = [r for r in decode_timing.report() if r["camera"] == "c_channel_2"]
    assert row["decodes"] == 3 and row["failures"] == 1 and row["size"] == "64x48"
    assert row["decode_ms"] is not None and row["decode_ms"] >= 0


def test_rates_are_frames_a_second_since_the_last_request(monkeypatch) -> None:
    decode_timing.resetTiming()
    clock = [100.0]
    captured = [0]
    monkeypatch.setattr(decode_timing.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        camera, "captureCounts", lambda: {"carousel": {"captured": captured[0], "ahead_dropped": 2}}
    )
    (first,) = system.get_system_cameras()["cameras"]
    assert first["captured_fps"] is None  # nothing to compare with yet
    captured[0] = 60
    for _ in range(40):
        decode_timing.recordDecode("carousel", 50.0, (3840, 2160))
    clock[0] += 2.0
    (row,) = system.get_system_cameras()["cameras"]
    assert row["captured_fps"] == 30.0 and row["decoded_fps"] == 20.0
    assert row["decode_ms"] == 50.0 and row["size"] == "3840x2160" and row["ahead_dropped"] == 2
    clock[0] += 0.2  # too soon for a new rate: the last one again
    (again,) = system.get_system_cameras()["cameras"]
    assert again["captured_fps"] == 30.0
    decode_timing.resetTiming()


def test_the_performance_history_keeps_each_cameras_counts(monkeypatch) -> None:
    from server import perf_history

    decode_timing.resetTiming()
    monkeypatch.setattr(
        camera, "captureCounts", lambda: {"carousel": {"captured": 90, "ahead_dropped": 0}}
    )
    decode_timing.recordDecode("carousel", 50.0, (3840, 2160))
    monkeypatch.setattr(perf_history, "_history", perf_history.deque(maxlen=10))
    monkeypatch.setattr(perf_history, "_last_recorded_updated_at", None)
    perf_history.record({"updated_at": 1.0}, 1000.0)
    (row,) = perf_history._history
    assert row["counts"]["capture.carousel"] == 90
    assert row["counts"]["decoded.carousel"] >= 1
    decode_timing.resetTiming()
