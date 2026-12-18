"""camera_decode.on_demand: frames kept as JPEG, decoded when read."""

import time
from unittest.mock import patch

import cv2
import numpy as np

import vision.camera as camera
from irl.config import CameraConfig, CameraPictureSettings
from vision.types import LazyCameraFrame


def _jpeg(w: int, h: int, value: int = 90) -> bytes:
    img = np.full((h, w, 3), value, dtype=np.uint8)
    img[: h // 2, : w // 2] = (255, 0, 0)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_jpeg_size_reads_the_frame_header() -> None:
    assert camera._jpeg_size(_jpeg(64, 48)) == (64, 48)
    assert camera._jpeg_size(b"\xff\xd8\xff\xd9") is None
    assert camera._jpeg_size(b"not a jpeg") is None
    assert camera._jpeg_size(_jpeg(64, 48)[:20]) is None  # cut short


def test_lazy_frame_decodes_once_and_again_after_forget() -> None:
    calls = []

    def decode() -> np.ndarray:
        calls.append(1)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    f = LazyCameraFrame(decode=decode, timestamp=1.0, raw_jpeg=b"x", size=(2, 2))
    assert not f.decoded
    a = f.raw
    assert f.raw is a and len(calls) == 1 and f.decoded
    f.forget()
    assert not f.decoded
    _ = f.raw
    assert len(calls) == 2
    assert getattr(f, "raw", None) is not None  # how some readers ask


def test_a_retired_frame_decodes_but_keeps_nothing() -> None:
    calls = []

    def decode() -> np.ndarray:
        calls.append(1)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    f = LazyCameraFrame(decode=decode, timestamp=1.0, raw_jpeg=b"x", size=(2, 2))
    f.forget()
    assert f.retired
    assert f.raw.shape == (2, 2, 3)
    assert not f.decoded  # a late read can't fill the ring with pictures
    _ = f.raw
    assert len(calls) == 2


def test_decode_ahead_decodes_new_frames_and_skips_retired_ones() -> None:
    calls = []

    def decode() -> np.ndarray:
        calls.append(1)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    ahead = camera._DecodeAhead("test", threads=2)
    fresh = LazyCameraFrame(decode=decode, timestamp=1.0, raw_jpeg=b"x", size=(2, 2))
    old = LazyCameraFrame(decode=decode, timestamp=1.0, raw_jpeg=b"x", size=(2, 2))
    old.forget()
    ahead.offer(old)
    ahead.offer(fresh)
    deadline = time.time() + 2
    while not fresh.decoded and time.time() < deadline:
        time.sleep(0.01)
    assert fresh.decoded
    time.sleep(0.05)
    assert len(calls) == 1  # the retired one was skipped


def test_decode_ahead_leaves_frames_when_busy() -> None:
    import threading

    gate = threading.Event()

    def decode() -> np.ndarray:
        gate.wait(2)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    ahead = camera._DecodeAhead("test", threads=1)
    for _ in range(6):
        ahead.offer(LazyCameraFrame(decode=decode, timestamp=1.0, raw_jpeg=b"x", size=(2, 2)))
    gate.set()
    # One taken by the thread at most, two queued; the rest left.
    assert ahead.dropped >= 3


def test_lazy_decoder_applies_the_picture_settings_of_capture_time() -> None:
    jpeg = _jpeg(64, 48)
    plain = camera._lazy_decoder(jpeg, (64, 48), CameraPictureSettings())()
    assert plain.shape == (48, 64, 3)
    rotated = camera._lazy_decoder(jpeg, (64, 48), CameraPictureSettings(rotation=90))()
    assert rotated.shape == (64, 48, 3)
    grey = camera._lazy_decoder(b"\xff\xd8broken", (8, 4), CameraPictureSettings())()
    assert grey.shape == (4, 8, 3) and int(grey[0, 0, 0]) == 128


class _FakeCap:
    """A V4L2 capture with CONVERT_RGB off: each read is the camera's JPEG."""

    def __init__(self, jpeg: bytes) -> None:
        self._buf = np.frombuffer(jpeg, dtype=np.uint8).reshape(1, -1)

    def isOpened(self) -> bool:
        return True

    def read(self):
        time.sleep(0.002)
        return True, self._buf.copy()

    def set(self, *_a) -> bool:
        return True

    def release(self) -> None:
        pass


def _run_capture(
    on_demand: bool, frames: int = 12, ahead: bool = False
) -> camera.CaptureThread:
    config = CameraConfig()
    config.device_index = 0
    config.width, config.height, config.fps = 64, 48, 30
    config.picture_settings = CameraPictureSettings()
    config.device_settings = {}
    thread = camera.CaptureThread("test", config)
    jpeg = _jpeg(64, 48)
    camera.setDecodeOnDemand(on_demand)
    camera.setDecodeAhead(["test"] if ahead else [])
    try:
        with patch("vision.camera.platform.system", return_value="Linux"), patch(
            "vision.camera._open_capture_source", return_value=_FakeCap(jpeg)
        ), patch("vision.camera._enable_raw_mjpeg_read", return_value=True), patch(
            "vision.camera.apply_camera_device_settings", return_value={}
        ), patch("vision.camera._is_macos_camera_index_available", return_value=True):
            thread.start()
            deadline = time.time() + 5
            while thread.frames_captured < frames and time.time() < deadline:
                time.sleep(0.01)
            thread.stop()
    finally:
        camera.setDecodeOnDemand(False)
        camera.setDecodeAhead([])
    assert thread.frames_captured >= frames
    return thread


def test_capture_loop_keeps_frames_as_jpeg_when_on_demand() -> None:
    thread = _run_capture(on_demand=True)
    ring = list(thread._ring_buffer)
    assert all(isinstance(f, LazyCameraFrame) for f in ring)
    assert not any(f.decoded for f in ring)  # nobody has read one yet
    latest = thread.latest_frame
    assert latest.raw.shape == (48, 64, 3)
    assert latest.raw_jpeg is not None
    # Only the newest few may hold a decoded picture, however many are read.
    for f in ring:
        assert f.raw.shape == (48, 64, 3)
    assert sum(f.decoded for f in ring) <= camera.ON_DEMAND_KEEP_DECODED
    assert len(thread._keep_decoded) <= camera.ON_DEMAND_KEEP_DECODED


def test_capture_loop_decodes_ahead_when_asked() -> None:
    thread = _run_capture(on_demand=True, ahead=True)
    assert thread._decode_ahead is not None
    deadline = time.time() + 2
    while not thread.latest_frame.decoded and time.time() < deadline:
        time.sleep(0.01)
    assert thread.latest_frame.decoded  # ready before anyone read it
    assert sum(f.decoded for f in thread._ring_buffer) <= camera.ON_DEMAND_KEEP_DECODED
    assert camera.captureCounts()["test"]["captured"] >= 12


def test_capture_loop_decodes_every_frame_when_off() -> None:
    thread = _run_capture(on_demand=False)
    assert not any(isinstance(f, LazyCameraFrame) for f in thread._ring_buffer)
    assert thread.latest_frame.raw.shape == (48, 64, 3)


def test_decode_ahead_config_is_a_list_of_roles(tmp_path, monkeypatch) -> None:
    import machine_toml
    import pytest

    from toml_config import getCameraDecodeConfig, setCameraDecodeConfig

    monkeypatch.setenv(machine_toml.ENV_VAR, str(tmp_path / "machine.toml"))
    assert getCameraDecodeConfig()["decode_ahead"] == []
    got = setCameraDecodeConfig({"decode_ahead": ["carousel", "carousel", "c_channel_2"]})
    assert got["decode_ahead"] == ["c_channel_2", "carousel"]
    assert got["on_demand"] is False
    with pytest.raises(ValueError):
        setCameraDecodeConfig({"decode_ahead": "carousel"})
    assert getCameraDecodeConfig()["decode_ahead"] == ["c_channel_2", "carousel"]
