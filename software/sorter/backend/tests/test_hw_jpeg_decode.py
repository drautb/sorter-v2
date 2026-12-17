"""camera_decode.hardware: the parts that do not need the Orange Pi."""

import cv2
import numpy as np
import pytest

import vision.camera as camera
from vision import hw_jpeg


@pytest.fixture(autouse=True)
def _clean():
    hw_jpeg.reset()
    hw_jpeg.resetTiming()
    yield
    camera.setDecodeHardware(False)
    hw_jpeg.reset()


def _jpeg(w: int = 64, h: int = 48) -> bytes:
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_bgr_rows_with_padding_are_trimmed() -> None:
    w, h, stride = 5, 3, 16  # 15 bytes of picture, 1 of padding per row
    img = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    data = np.zeros(h * stride, dtype=np.uint8).reshape(h, stride)
    data[:, : w * 3] = img.reshape(h, w * 3)
    out, mode = hw_jpeg._toBgr(data.reshape(-1), "BGR", w, h, [stride], [0])
    assert np.array_equal(out, img) and mode == "BGR via RGA"
    out, _ = hw_jpeg._toBgr(data.reshape(-1), "RGB", w, h, [stride], [0])
    assert np.array_equal(out, img[:, :, ::-1])


def test_nv12_with_padded_planes_converts() -> None:
    w, h, stride = 4, 4, 8
    y = np.full((h, stride), 128, dtype=np.uint8)
    uv = np.full((h // 2, stride), 128, dtype=np.uint8)
    data = np.concatenate([y.reshape(-1), uv.reshape(-1)])
    out, mode = hw_jpeg._toBgr(data, "NV12", w, h, [stride, stride], [0, h * stride])
    assert out.shape == (h, w, 3) and "CPU" in mode
    assert abs(int(out[0, 0, 0]) - 128) <= 2  # mid grey


def test_unavailable_says_why_and_software_decodes() -> None:
    camera.setDecodeHardware(True)
    out = camera._decode_jpeg(_jpeg())
    assert out is not None and out.shape == (48, 64, 3)
    status = hw_jpeg.status()
    assert status["checked"] and not status["available"] and status["reason"]
    assert hw_jpeg.software_timing.count == 1


class _FakeDecoder:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.closed = False

    def decode(self, jpeg: bytes, size):
        if self.fail:
            raise RuntimeError("driver busy")
        out = np.zeros((size[1], size[0], 3), dtype=np.uint8) + 7
        return out, "BGR via RGA", {"decode": 4.0, "copy": 6.0}

    def close(self) -> None:
        self.closed = True


def _pretendAvailable(monkeypatch, fail: bool = False) -> None:
    monkeypatch.setattr(hw_jpeg, "_available", True)
    monkeypatch.setattr(hw_jpeg, "_reason", "mppjpegdec")
    monkeypatch.setattr(hw_jpeg, "_newDecoder", lambda: _FakeDecoder(fail))


def test_hardware_output_is_used_and_timed(monkeypatch) -> None:
    _pretendAvailable(monkeypatch)
    camera.setDecodeHardware(True)
    hw_jpeg._available = True  # setDecodeHardware reset the check
    out = camera._decode_jpeg(_jpeg(), camera="classification_channel")
    assert out.shape == (48, 64, 3) and int(out[0, 0, 0]) == 7
    assert hw_jpeg.hardware_timing.count == 1 and hw_jpeg.software_timing.count == 0
    report = hw_jpeg.timingReport()
    (cam,) = report["cameras"]
    assert cam["camera"] == "classification_channel" and cam["size"] == "64x48"
    stages = cam["hardware"]["stages_ms"]
    assert stages["decode"] == 4.0 and stages["copy"] == 6.0 and stages["wait"] >= 0
    assert hw_jpeg._created == 1 and hw_jpeg._pool.qsize() == 1  # handed back


def test_failures_fall_back_and_then_stand_down(monkeypatch) -> None:
    _pretendAvailable(monkeypatch, fail=True)
    camera.setDecodeHardware(True)
    hw_jpeg._available = True
    for _ in range(hw_jpeg._GIVE_UP_AFTER):
        assert camera._decode_jpeg(_jpeg()) is not None  # software stepped in
    assert hw_jpeg.hardware_timing.failures == hw_jpeg._GIVE_UP_AFTER
    assert not hw_jpeg.status()["available"] and "stood down" in hw_jpeg.status()["reason"]
    assert hw_jpeg._created == 0
    before = hw_jpeg.hardware_timing.failures
    camera._decode_jpeg(_jpeg())
    assert hw_jpeg.hardware_timing.failures == before  # no longer tried


def test_software_decodes_are_kept_per_camera() -> None:
    camera._decode_jpeg(_jpeg(64, 48), camera="c_channel_2")
    camera._decode_jpeg(_jpeg(64, 48), camera="c_channel_2")
    camera._decode_jpeg(_jpeg(128, 96), camera="classification_channel")
    camera._decode_jpeg(b"\xff\xd8broken", camera="classification_channel")
    by = {c["camera"]: c for c in hw_jpeg.timingReport()["cameras"]}
    assert by["c_channel_2"]["software"]["frames"] == 2 and by["c_channel_2"]["size"] == "64x48"
    assert by["classification_channel"]["software"]["frames"] == 1
    assert by["classification_channel"]["software"]["failures"] == 1
    assert hw_jpeg.timingReport()["software"]["frames"] == 3
    hw_jpeg.resetTiming()
    assert hw_jpeg.timingReport() == {
        "software": hw_jpeg.software_timing.asDict(),
        "hardware": hw_jpeg.hardware_timing.asDict(),
        "cameras": [],
    }
