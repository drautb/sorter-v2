"""Shadow recording: beside every piece photo C4 takes, how the strip's tiles
and the piece read in that same frame, kept in colour_strip_readings for
comparing later with the colour the machine chose.

The capture path (the classification flow) only copies the small patches the
readings need and hands them over; a worker thread reads them and writes the
row. The queue is bounded and drops when full, so recording can never hold
the machine up. The strip and the recording switch are kept in memory, told
of every change by the store, so the capture path never reads the database.

The worker also watches the readings. When most tiles read missing or far
from their reference for a while (a knocked camera, a moved strip), or the
camera's picture size changes, it searches for the strip again. A search that
fails waits longer before the next (1 minute, doubling to 30), and after
three in a row the settings page shows a warning with the last problem.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

import numpy as np

from . import correct, readings, store
from .finder import FindResult, find, readPixels, readQuad, tileFlags
from .frames import NoFrames, recentFrames
from .model import Detection

QUEUE_SIZE = 32
# A photo is "off" when this many tiles read missing or blocked...
OFF_TILES = 5
# ...and the strip is searched for again when that many of the last WINDOW
# photos were, over at least WINDOW_MIN_S.
WINDOW = 20
WINDOW_OFF = 16
WINDOW_MIN_S = 30.0
COOLDOWN_FIRST_S = 60.0
COOLDOWN_MAX_S = 1800.0
WARN_AFTER_FAILURES = 3


def cooldown(failures: int) -> float:
    if failures <= 0:
        return 0.0
    return min(COOLDOWN_MAX_S, COOLDOWN_FIRST_S * 2 ** (failures - 1))


def _patch(frame: np.ndarray, quad) -> tuple[np.ndarray, np.ndarray] | None:
    """The smallest piece of ``frame`` holding ``quad``, copied, and the quad
    moved onto it."""
    h, w = frame.shape[:2]
    pts = np.array(quad, dtype=np.float64)
    x0, y0 = max(0, int(math.floor(pts[:, 0].min()))), max(0, int(math.floor(pts[:, 1].min())))
    x1, y1 = min(w, int(math.ceil(pts[:, 0].max())) + 1), min(h, int(math.ceil(pts[:, 1].max())) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return frame[y0:y1, x0:x1].copy(), pts - [x0, y0]


def readPiece(crop: np.ndarray) -> tuple[Any, float]:
    """The piece's reading from its photo, over the pixels told apart from the
    background, and their share of the photo. A grey or white piece on a
    similar background may give few pixels or none; the row is kept anyway."""
    from subsystems.classification_channel import crop_quality

    mask = crop_quality.pieceMask(crop)
    if mask is None:
        return None, 0.0
    px = crop[mask.astype(bool)]
    share = len(px) / float(max(1, crop.shape[0] * crop.shape[1]))
    return readPixels(px, "piece"), share


class Recorder:
    def __init__(
        self,
        *,
        frames: Callable[[int], list] = recentFrames,
        clock: Callable[[], float] = time.time,
        start_worker: bool = True,
    ) -> None:
        self._frames = frames
        self._clock = clock
        self._start_worker = start_worker
        self._queue: "queue.Queue[tuple]" = queue.Queue(maxsize=QUEUE_SIZE)
        self._lock = threading.Lock()
        self._search_lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._loaded = False
        self._detection: Optional[Detection] = None
        self._enabled = True
        self._searches: list[dict[str, Any]] = []
        self._window: deque[tuple[float, bool]] = deque(maxlen=WINDOW)
        self._unsubscribe: Optional[Callable[[], None]] = None
        self.recorded = 0
        self.dropped = 0
        self.errors = 0
        self.last_error: Optional[str] = None
        self.last_mismatch: Optional[tuple[int, int]] = None
        self._colours: list[dict[str, Any]] = []
        self.rescored = 0

    # ------------------------------------------------------------ the strip

    def _reload(self) -> None:
        if self._unsubscribe is None:
            self._unsubscribe = store.subscribe(self._reload)
        detection = store.loadDetection()
        with self._lock:
            if self._detection is None or detection is None or detection.found_at != self._detection.found_at:
                self._window.clear()
            self._detection = detection
            self._enabled = store.recordingEnabled()
            self._searches = store.searches()
            self._loaded = True

    def _ensure(self) -> None:
        if not self._loaded:
            self._reload()

    def close(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    # ------------------------------------------------------- capture path

    def capture(self, *, piece_uuid: str, seq: int, frame: np.ndarray, crop: np.ndarray, frame_ts: Optional[float]) -> None:
        """Hand one photo's frame over for recording. Cheap, never raises."""
        try:
            self._ensure()
            detection, enabled = self._detection, self._enabled
            if detection is None or not enabled or frame is None or crop is None:
                return
            h, w = frame.shape[:2]
            if (w, h) != tuple(detection.frame):
                self._put(("mismatch", (w, h)))
                return
            patches = [_patch(frame, tile.read) for tile in detection.tiles]
            self._put(("photo", piece_uuid, int(seq), frame_ts, detection, patches, crop.copy()))
        except Exception as exc:  # recording must never break the flow
            self._fail(exc)

    def _put(self, item: tuple) -> None:
        if self._start_worker:
            self._startWorker()
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def _startWorker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._loop, name="colour-strip-recorder", daemon=True)
                self._worker.start()
                threading.Thread(target=self.rescoreIfNeeded, name="colour-strip-rescore", daemon=True).start()

    def rescoreIfNeeded(self) -> int:
        """Guess the stored readings again when they were guessed another way
        than correct.METHOD. Waits for a palette: without one nothing can be
        guessed, and it tries again the next time the recorder starts."""
        try:
            if store.scoredWith() == correct.METHOD:
                return 0
            colours = correct.palette()
            if not colours:
                return 0
            targets = correct.tileTargets(colours)
            started = self._clock()
            n = readings.rescore(lambda tiles, piece: self._score(tiles, piece, colours, targets), colours, started)
            store.setScoredWith(correct.METHOD)
            self.rescored = n
            return n
        except Exception as exc:
            self._fail(exc)
            return 0

    def _fail(self, exc: BaseException) -> None:
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"

    # -------------------------------------------------------------- worker

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                self._handle(item)
            except Exception as exc:
                self._fail(exc)

    def processPending(self) -> None:
        """Handle what is queued, on the calling thread (tests)."""
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            self._handle(item)

    def _handle(self, item: tuple) -> None:
        if item[0] == "mismatch":
            w, h = item[1]
            self.last_mismatch = (w, h)
            self._autoSearch(f"The camera's picture changed size to {w} x {h}.")
            return
        _kind, piece_uuid, seq, frame_ts, detection, patches, crop = item
        tiles = []
        for tile, patch, ref in zip(detection.tiles, patches, detection.reference):
            reading = readQuad(patch[0], patch[1], tile.name) if patch is not None else None
            tiles.append((reading, tileFlags(reading, detection.settings, ref)))
        piece, share = readPiece(crop)
        correction, made, note = self._guess(tiles, piece)
        readings.insert(
            readings.Row(
                piece_uuid=piece_uuid,
                seq=seq,
                created_at=self._clock(),
                frame_ts=frame_ts,
                found_at=detection.found_at,
                tiles=tiles,
                piece=piece,
                piece_share=share,
                correction=correction,
                guess=made,
                note=note,
            )
        )
        if made is not None:
            readings.updatePiece(piece_uuid, self._colours, self._clock())
        self.recorded += 1
        off = sum(1 for _r, flags in tiles if "missing" in flags or "blocked" in flags) >= OFF_TILES
        self._watch(off)

    def _guess(self, tiles, piece):
        """The frame's correction, the piece's guess, and why there is none."""
        self._colours = correct.palette()
        if not self._colours:
            return None, None, "No colour palette saved yet: it is saved the first time Hive answers."
        return self._score(tiles, piece, self._colours, correct.tileTargets(self._colours))

    @staticmethod
    def _score(tiles, piece, colours, targets):
        correction, why = correct.fit([r for r, _f in tiles], [f for _r, f in tiles], targets)
        if correction is None:
            return None, None, why
        if piece is None or piece.pixels < correct.MIN_PIECE_PIXELS:
            n = piece.pixels if piece is not None else 0
            return correction, None, f"Only {n} piece pixels told from the background."
        return correction, correct.guess(piece.rgb, correction, colours), None

    def _watch(self, off: bool) -> None:
        now = self._clock()
        self._window.append((now, off))
        if len(self._window) < WINDOW:
            return
        if sum(1 for _t, o in self._window if o) >= WINDOW_OFF and now - self._window[0][0] >= WINDOW_MIN_S:
            self._autoSearch(f"Most tiles read missing or blocked in {WINDOW_OFF} of the last {WINDOW} photos.")

    # ------------------------------------------------------------- searches

    def failures(self) -> int:
        """Searches failed in a row, newest back; any success ends the run."""
        n = 0
        for entry in self._searches:
            if entry.get("ok"):
                break
            n += 1
        return n

    def nextTryAt(self) -> float:
        failures = self.failures()
        if failures == 0:
            return 0.0
        return float(self._searches[0].get("at") or 0.0) + cooldown(failures)

    def _autoSearch(self, reason: str) -> None:
        if self._clock() < self.nextTryAt():
            return
        self._window.clear()
        self.search(reason)

    def search(self, trigger: str) -> FindResult:
        """Search the newest frames for the strip and log it. A success
        replaces the saved strip; a failure leaves it."""
        with self._search_lock:
            settings = store.loadSettings()
            try:
                result = find(self._frames(settings.frames), settings)
            except NoFrames as exc:
                result = FindResult(detection=None, problems=[str(exc)], candidates={}, seconds=0.0)
            if result.detection is not None:
                store.saveDetection(result.detection)
            store.logSearch(trigger, result.detection is not None, result.problems[0] if result.problems else None)
            self._reload()
            return result

    # --------------------------------------------------------------- status

    def status(self) -> dict[str, Any]:
        self._ensure()
        failures = self.failures()
        last = self._searches[0] if self._searches else None
        warning = None
        if failures >= WARN_AFTER_FAILURES and last is not None:
            warning = {
                "failures": failures,
                "problem": last.get("problem"),
                "next_try_at": self.nextTryAt(),
            }
        try:
            count = readings.count()
            agreement = readings.agreement()
        except Exception as exc:
            self._fail(exc)
            count, agreement = None, None
        return {
            "enabled": self._enabled,
            "recording": self._enabled and self._detection is not None,
            "readings": count,
            "agreement": agreement,
            "palette": len(correct.palette()),
            "recorded": self.recorded,
            "rescored": self.rescored,
            "dropped": self.dropped,
            "errors": self.errors,
            "last_error": self.last_error,
            "failures": failures,
            "next_try_at": self.nextTryAt() if failures else None,
            "warning": warning,
            "searches": self._searches,
        }


_recorder: Optional[Recorder] = None
_recorder_lock = threading.Lock()


def get() -> Recorder:
    global _recorder
    with _recorder_lock:
        if _recorder is None:
            _recorder = Recorder()
        return _recorder


def capture(**kwargs: Any) -> None:
    get().capture(**kwargs)
