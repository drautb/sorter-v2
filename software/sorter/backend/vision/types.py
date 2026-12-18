from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, List
import threading
import time
import numpy as np


@dataclass
class VisionResult:
    class_id: Optional[int]
    class_name: Optional[str]
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    timestamp: float
    from_cache: bool = False
    created_at: float = field(default_factory=time.time)


@dataclass
class CameraFrame:
    raw: np.ndarray
    annotated: Optional[np.ndarray]
    results: List[VisionResult]
    timestamp: float
    segmentation_map: Optional[np.ndarray] = field(default=None)
    # The camera's own JPEG for this frame, untouched (no rotation, flip or
    # colour profile applied): what the recording tee ships. None when the
    # capture path could not hand us the compressed buffer (non-MJPEG source,
    # URL source, or a driver that ignores CAP_PROP_CONVERT_RGB).
    raw_jpeg: Optional[bytes] = field(default=None, repr=False)


class LazyCameraFrame(CameraFrame):
    """A camera frame kept as the camera's JPEG and decoded the first time
    something reads ``raw`` (camera_decode.on_demand). The decode runs once
    and is kept until ``forget()``, which the capture loop calls when the
    frame is a few frames old, so the ring buffer holds JPEGs, not pictures;
    reading ``raw`` after that decodes again, each time, without keeping the
    picture (a late reader cannot fill the ring buffer with pictures)."""

    def __init__(
        self,
        *,
        decode: Callable[[], np.ndarray],
        timestamp: float,
        raw_jpeg: bytes,
        size: Tuple[int, int],
    ) -> None:
        self._decode = decode
        self._raw: Optional[np.ndarray] = None
        self._retired = False
        self._lock = threading.Lock()
        self.annotated = None
        self.results = []
        self.timestamp = timestamp
        self.segmentation_map = None
        self.raw_jpeg = raw_jpeg
        # (width, height) of the JPEG, before any rotation the picture
        # settings apply.
        self.jpeg_size = size

    @property  # type: ignore[override]
    def raw(self) -> np.ndarray:
        raw = self._raw
        if raw is not None:
            return raw
        with self._lock:
            if self._raw is not None:
                return self._raw
            if self._retired:
                return self._decode()
            self._raw = self._decode()
            return self._raw

    @raw.setter
    def raw(self, value: np.ndarray) -> None:
        self._raw = value

    @property
    def decoded(self) -> bool:
        return self._raw is not None

    @property
    def retired(self) -> bool:
        return self._retired

    def forget(self) -> None:
        self._retired = True
        self._raw = None
