"""JPEG decode on the RK3588's video unit (camera_decode.hardware, experimental).

A drop-in for ``cv2.imdecode`` on the camera's MJPEG frames: hand it one JPEG,
get back a BGR picture. The capture loop keeps reading the camera with OpenCV
(so the recording tee and on-demand decoding work unchanged) and only the
decode moves. Each decode pushes the JPEG through a small GStreamer pipeline,

    appsrc (image/jpeg) -> mppjpegdec -> appsink

asking mppjpegdec for BGR, which it produces with the RGA (the chip's 2D
unit), so the CPU does not convert. A decoder whose mppjpegdec cannot give BGR
falls back to NV12 and a CPU conversion; ``status()`` says which one runs, and
the decode times are kept for software and hardware alike so the two can be
compared on the Camera decoding page.

The first try at this (June 2026, removed in 6056b3307) converted NV12 to BGR
on the CPU for every frame and came out slower than plain OpenCV; this one
measures instead of assuming.

Needs, on the Orange Pi: the Rockchip MPP GStreamer plugin and PyGObject,
which ``software/scripts/install-hw-decode.sh`` installs. PyGObject goes into
``HW_SITE_DIR`` rather than the backend's environment, which ``uv sync``
keeps exactly to the lock file. Anything missing leaves ``available()`` False
with the reason, and every caller falls back to software.
"""

from __future__ import annotations

import logging
import platform
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Where install-hw-decode.sh puts PyGObject, beside the backend's .venv.
HW_SITE_DIR = Path(__file__).resolve().parents[1] / ".hw_decode_site"

# One decoder per camera is plenty; decodes beyond that wait their turn.
MAX_DECODERS = 3
_PULL_TIMEOUT_NS = 1_000_000_000
# Bringing several MPP decoders up at once races the driver ("client N driver
# is not ready!"): create them one at a time, retrying.
_CREATE_ATTEMPTS = 3
_CREATE_RETRY_S = 0.4
# This many failures in a row and the hardware path stands down until the
# setting is turned off and on again.
_GIVE_UP_AFTER = 20


class _Timing:
    """Decodes one way: how many, how long on average, and for the hardware
    where the time goes (``stages``: waiting for a free decoder, the decode
    itself, copying the picture out of the decoder's memory)."""

    __slots__ = ("count", "total_ms", "failures", "stages", "size")

    def __init__(self) -> None:
        self.count = 0
        self.total_ms = 0.0
        self.failures = 0
        self.stages: dict[str, float] = {}
        self.size: Optional[tuple[int, int]] = None

    def add(
        self,
        ms: float,
        stages: Optional[dict[str, float]] = None,
        size: Optional[tuple[int, int]] = None,
    ) -> None:
        self.count += 1
        self.total_ms += ms
        for k, v in (stages or {}).items():
            self.stages[k] = self.stages.get(k, 0.0) + v
        if size is not None:
            self.size = size

    def asDict(self) -> dict[str, Any]:
        n = self.count
        return {
            "frames": n,
            "average_ms": round(self.total_ms / n, 2) if n else None,
            "failures": self.failures,
            "stages_ms": {k: round(v / n, 2) for k, v in self.stages.items()} if n else {},
        }


# All cameras together, and each camera on its own (by capture thread name).
software_timing = _Timing()
hardware_timing = _Timing()
_camera_timing: dict[tuple[str, str], _Timing] = {}
_timing_lock = threading.Lock()


def _cameraTiming(camera: str, kind: str) -> _Timing:
    with _timing_lock:
        t = _camera_timing.get((camera, kind))
        if t is None:
            t = _camera_timing[(camera, kind)] = _Timing()
        return t


def recordDecode(
    kind: str,
    camera: str,
    ms: Optional[float],
    *,
    stages: Optional[dict[str, float]] = None,
    size: Optional[tuple[int, int]] = None,
) -> None:
    """One decode (``kind`` "software" or "hardware"); ``ms`` None when it failed."""
    total = software_timing if kind == "software" else hardware_timing
    per = _cameraTiming(camera or "?", kind)
    for t in (total, per):
        if ms is None:
            t.failures += 1
        else:
            t.add(ms, stages, size)


def timingReport() -> dict[str, Any]:
    with _timing_lock:
        names = sorted({c for c, _ in _camera_timing})
    cameras = []
    for name in names:
        sw, hw = _cameraTiming(name, "software"), _cameraTiming(name, "hardware")
        size = hw.size or sw.size
        cameras.append(
            {
                "camera": name,
                "size": f"{size[0]}x{size[1]}" if size else None,
                "software": sw.asDict(),
                "hardware": hw.asDict(),
            }
        )
    return {
        "software": software_timing.asDict(),
        "hardware": hardware_timing.asDict(),
        "cameras": cameras,
    }


def resetTiming() -> None:
    software_timing.__init__()
    hardware_timing.__init__()
    with _timing_lock:
        _camera_timing.clear()

_lock = threading.Lock()
_gst: Optional[tuple[Any, Any, Any]] = None  # (Gst, GstApp, GstVideo)
_available: Optional[bool] = None
_reason = "not checked yet"
_mode: Optional[str] = None  # "BGR via RGA" or "NV12, converted on the CPU"
# Idle decoders, by the frame size each was made for. A decoder never changes
# size: switching one between a 720p and a 4K camera made mppjpegdec
# reallocate its buffers ("mpp_buffer: check buffer found NULL pointer") and
# could hand back a picture of the old size.
_pools: dict[tuple[int, int], "queue.Queue[_Decoder]"] = {}
_created = 0
# Decoders in existence (idle or busy) for each frame size.
_per_size: dict[tuple[int, int], int] = {}
_create_lock = threading.Lock()
_consecutive_failures = 0


def _importGst() -> tuple[Any, Any, Any]:
    if HW_SITE_DIR.is_dir() and str(HW_SITE_DIR) not in sys.path:
        sys.path.append(str(HW_SITE_DIR))
    import gi

    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    gi.require_version("GstVideo", "1.0")
    from gi.repository import Gst, GstApp, GstVideo

    Gst.init(None)
    return Gst, GstApp, GstVideo


# The size of the JPEG a new decoder is tried on: a real camera mode. A tiny
# one (64x64) fails the RGA's conversion to BGR (its RGA3 core has a minimum
# width), which would leave every camera on the slower NV12 path.
_TEST_SIZE = (1280, 720)


def _testJpeg(size: tuple[int, int] = _TEST_SIZE) -> tuple[bytes, tuple[int, int]]:
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2, : w // 2] = (255, 0, 0)
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("could not make a test JPEG")
    return buf.tobytes(), (w, h)


class _Decoder:
    """One appsrc -> mppjpegdec -> appsink pipeline, used by one decode at a time."""

    def __init__(self, gst: tuple[Any, Any, Any], ask_bgr: bool) -> None:
        Gst, _, _ = gst
        self._gst = gst
        dec = "mppjpegdec format=BGR" if ask_bgr else "mppjpegdec"
        self._pipeline = Gst.parse_launch(
            "appsrc name=src is-live=false do-timestamp=true format=time "
            f"! {dec} "
            "! appsink name=sink sync=false emit-signals=false max-buffers=2"
        )
        self._src = self._pipeline.get_by_name("src")
        self._sink = self._pipeline.get_by_name("sink")
        self._size: Optional[tuple[int, int]] = None
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("the decode pipeline would not start")

    def close(self) -> None:
        try:
            self._pipeline.set_state(self._gst[0].State.NULL)
        except Exception:
            pass

    def decode(self, jpeg: bytes, size: tuple[int, int]) -> tuple[np.ndarray, str, dict[str, float]]:
        """(BGR, mode, stage times in ms: "decode", push to pull, and "copy",
        reading the picture out and making it BGR)."""
        Gst, _, GstVideo = self._gst
        t0 = time.perf_counter()
        if size != self._size:
            self._src.set_property(
                "caps",
                Gst.Caps.from_string(
                    f"image/jpeg,width={size[0]},height={size[1]},framerate=0/1,parsed=true"
                ),
            )
            self._size = size
        if self._src.emit("push-buffer", Gst.Buffer.new_wrapped(jpeg)) != Gst.FlowReturn.OK:
            raise RuntimeError("the decoder refused the frame")
        sample = self._sink.emit("try-pull-sample", _PULL_TIMEOUT_NS)
        if sample is None:
            raise RuntimeError("the decoder gave nothing back")
        t1 = time.perf_counter()
        info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        fmt = info.finfo.name if info.finfo is not None else "?"
        buffer = sample.get_buffer()
        ok, mapped = buffer.map(Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("could not read the decoded frame")
        try:
            data = np.frombuffer(mapped.data, dtype=np.uint8)
            out, mode = _toBgr(
                data, fmt, info.width, info.height, list(info.stride), list(info.offset)
            )
            t2 = time.perf_counter()
            return out, mode, {"decode": (t1 - t0) * 1000.0, "copy": (t2 - t1) * 1000.0}
        finally:
            buffer.unmap(mapped)


def _toBgr(
    data: np.ndarray, fmt: str, w: int, h: int, stride: list[int], offset: list[int]
) -> tuple[np.ndarray, str]:
    """A BGR picture from a decoded frame's bytes, whose rows may be padded
    (``stride`` per plane, in bytes, and where each plane starts)."""
    if fmt in ("BGR", "RGB"):
        rows = data[offset[0] : offset[0] + h * stride[0]].reshape(h, stride[0])
        out = rows[:, : w * 3].reshape(h, w, 3).copy()
        if fmt == "RGB":
            return cv2.cvtColor(out, cv2.COLOR_RGB2BGR), "RGB via RGA, swapped on the CPU"
        return out, "BGR via RGA"
    if fmt == "NV12":
        y = data[offset[0] : offset[0] + h * stride[0]].reshape(h, stride[0])[:, :w]
        uv = data[offset[1] : offset[1] + (h // 2) * stride[1]].reshape(h // 2, stride[1])[:, :w]
        uv = np.ascontiguousarray(uv).reshape(h // 2, w // 2, 2)  # U,V pairs
        return cv2.cvtColorTwoPlane(y, uv, cv2.COLOR_YUV2BGR_NV12), "NV12, converted on the CPU"
    raise RuntimeError(f"the decoder gave {fmt}, which this does not read")


def _newDecoder(size: tuple[int, int] = _TEST_SIZE, attempts: int = _CREATE_ATTEMPTS) -> "_Decoder":
    """A working decoder for frames of ``size``, BGR from the RGA if this
    mppjpegdec offers it. It is tried on a frame of that size, so it never
    has to change size afterwards."""
    global _mode
    assert _gst is not None
    jpeg, size = _testJpeg(size)
    last: Optional[Exception] = None
    with _create_lock:
        for attempt in range(attempts):
            for ask_bgr in (True, False):
                decoder: Optional[_Decoder] = None
                try:
                    decoder = _Decoder(_gst, ask_bgr)
                    out, mode, _ = decoder.decode(jpeg, size)
                    if out.shape != (size[1], size[0], 3):
                        raise RuntimeError(f"test frame came back {out.shape}")
                    _mode = mode
                    return decoder
                except Exception as exc:  # property missing, driver busy, ...
                    last = exc
                    if decoder is not None:
                        decoder.close()
            if attempt + 1 < attempts:
                time.sleep(_CREATE_RETRY_S * (attempt + 1))
    raise RuntimeError(f"no working mppjpegdec decoder: {last}")


def available() -> bool:
    """Whether the hardware path can run here. Checked once, then remembered
    (``reset()`` checks again)."""
    global _available, _reason, _gst, _created
    with _lock:
        if _available is not None:
            return _available
        if platform.system() != "Linux":
            _available, _reason = False, "only on Linux (the Orange Pi)"
            return False
        try:
            _gst = _importGst()
        except Exception as exc:
            _available = False
            _reason = (
                "PyGObject or GStreamer is not installed "
                f"(run software/scripts/install-hw-decode.sh): {exc}"
            )
            return False
        if _gst[0].ElementFactory.find("mppjpegdec") is None:
            _available, _reason = False, "the Rockchip MPP GStreamer plugin (mppjpegdec) is not installed"
            return False
        try:
            _pools.setdefault(_TEST_SIZE, queue.Queue()).put(_newDecoder())
            _created = 1
            _per_size[_TEST_SIZE] = 1
        except Exception as exc:
            _available, _reason = False, str(exc)
            return False
        _available, _reason = True, "mppjpegdec"
        log.warning("hardware JPEG decode ready (%s)", _mode)
        return True


def reset() -> None:
    """Forget the availability check and the decoders, so turning the setting
    on again tries afresh."""
    global _available, _reason, _created, _consecutive_failures
    idle: list[_Decoder] = []
    with _lock:
        for pool in _pools.values():
            while True:
                try:
                    idle.append(pool.get_nowait())
                except queue.Empty:
                    break
        _pools.clear()
        _per_size.clear()
        _available, _reason, _created, _consecutive_failures = None, "not checked yet", 0, 0
    for decoder in idle:  # outside the lock: stopping a pipeline can be slow
        decoder.close()


def status() -> dict[str, Any]:
    return {
        "checked": _available is not None,
        "available": bool(_available),
        "reason": _reason,
        "mode": _mode,
        "decoders": _created,
    }


def _pool(size: tuple[int, int]) -> "queue.Queue[_Decoder]":
    with _lock:
        return _pools.setdefault(size, queue.Queue())


def _idleOtherSize(size: tuple[int, int]) -> Optional[tuple[tuple[int, int], _Decoder]]:
    with _lock:
        others = [(s, q) for s, q in _pools.items() if s != size]
    for other, q in others:
        try:
            return other, q.get_nowait()
        except queue.Empty:
            continue
    return None


def _forget(size: tuple[int, int]) -> None:
    """A decoder of ``size`` closed: free its place."""
    global _created
    with _lock:
        _created -= 1
        _per_size[size] = max(0, _per_size.get(size, 0) - 1)


def _acquire(size: tuple[int, int]) -> Optional[_Decoder]:
    """A decoder made for ``size``, or None at once when there is none free,
    so the caller decodes this frame on the CPU instead of waiting.

    Takes an idle one; makes one while there are fewer than MAX_DECODERS;
    and only for a size that has no decoder at all does it close an idle
    decoder of another size to make room. (Doing that whenever this size's
    were busy closed and remade decoders on nearly every frame, and every
    decode waited behind the remaking.)"""
    global _created
    pool = _pool(size)
    try:
        return pool.get_nowait()
    except queue.Empty:
        pass
    with _lock:
        make = _created < MAX_DECODERS
        none_of_this_size = _per_size.get(size, 0) == 0
        if make:
            _created += 1
            _per_size[size] = _per_size.get(size, 0) + 1
    if not make and none_of_this_size:
        spare = _idleOtherSize(size)
        if spare is not None:
            other, decoder = spare
            _forget(other)
            decoder.close()
            with _lock:
                _created += 1
                _per_size[size] = _per_size.get(size, 0) + 1
            make = True
    if not make:
        return None
    # While a frame is waiting, one try and no queueing behind another
    # decoder being made: the CPU takes the frame instead.
    if _create_lock.locked():
        _forget(size)
        return None
    try:
        return _newDecoder(size, attempts=1)
    except Exception:
        _forget(size)
        raise


def decode(jpeg: bytes, size: tuple[int, int], camera: str = "") -> Optional[np.ndarray]:
    """BGR for one JPEG of ``size`` (width, height), or None when the hardware
    path is not there or this frame failed: the caller decodes in software.
    ``camera`` names whose frame it is, for the timings."""
    global _created, _consecutive_failures, _available, _reason
    if not available():
        return None
    t0 = time.perf_counter()
    decoder: Optional[_Decoder] = None
    try:
        decoder = _acquire(size)
        if decoder is None:
            return None  # every decoder busy: software takes this one
        waited = (time.perf_counter() - t0) * 1000.0
        out, _, stages = decoder.decode(jpeg, size)
        if out.shape != (size[1], size[0], 3):
            raise RuntimeError(f"a {size[0]}x{size[1]} frame came back {out.shape}")
    except Exception as exc:
        recordDecode("hardware", camera, None)
        _consecutive_failures += 1
        if decoder is not None:
            decoder.close()
            _forget(size)
            decoder = None
        if _consecutive_failures == 1:
            log.warning("hardware JPEG decode failed, decoding in software: %s", exc)
        if _consecutive_failures >= _GIVE_UP_AFTER:
            with _lock:
                _available = False
                _reason = f"stood down after {_GIVE_UP_AFTER} failures in a row: {exc}"
            log.warning("hardware JPEG decode %s", _reason)
        return None
    finally:
        if decoder is not None:
            _pool(size).put(decoder)
    _consecutive_failures = 0
    recordDecode(
        "hardware",
        camera,
        (time.perf_counter() - t0) * 1000.0,
        stages={"wait": waited, **stages},
        size=size,
    )
    return out
