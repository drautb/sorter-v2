"""Following a camera that has moved: Re-align on a channel's zones.

When zones are saved, a small still picture of the channel is kept beside them
(the reference). If the machine is bumped and the camera now looks a little to
one side, or turned, Re-align measures how the picture has moved since the
reference and moves the saved zones the same way, as they are: no part is
fitted again, so what was drawn by hand stays as it was drawn.

The movement is measured only where nothing moves: outside the rotor's edge
(the walls, the frame, the machine around the channel). The disc turns and
pieces ride it, so it is left out, and each picture is the median of several,
so a piece passing outside the rim does not count either. Edges are compared,
not brightness, so a change in the light does not read as a movement.

The movement is a shift and a turn (OpenCV's ECC, Euclidean), started from
phase correlation's shift so a bump of tens of pixels is followed too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

import db

from .model import ChannelZones, Ring, normalizeAngle

WORK_W = 640
# Left out of the measuring: inside this share of the rotor's edge radius.
DISC_MARGIN = 1.04
# How well the pictures must agree once moved (ECC's correlation, 0 to 1)
# for the movement to be trusted.
MIN_AGREEMENT = 0.6
# Smaller than this is no movement worth moving the zones for.
STILL_PX = 0.5
STILL_DEG = 0.05


def referencesDir() -> Path:
    return db.local_state_db_path().parent / "zone_references"


def referencePath(channel: int) -> Path:
    return referencesDir() / f"channel{int(channel)}.png"


def stillPicture(frames: Sequence[np.ndarray]) -> np.ndarray:
    """One grey picture WORK_W wide: the median of ``frames``."""
    if not frames:
        raise ValueError("no pictures")
    h, w = frames[0].shape[:2]
    size = (WORK_W, max(1, int(round(h * WORK_W / w))))
    greys = []
    for f in frames:
        if f.shape[:2] != (h, w):
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        greys.append(cv2.resize(g, size, interpolation=cv2.INTER_AREA))
    return np.median(np.stack(greys), axis=0).astype(np.uint8)


def saveReference(channel: int, frames: Sequence[np.ndarray]) -> Path:
    path = referencePath(channel)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    if not cv2.imwrite(str(tmp), stillPicture(frames)):
        raise OSError(f"could not write {tmp}")
    tmp.replace(path)
    return path


def loadReference(channel: int) -> np.ndarray | None:
    path = referencePath(channel)
    if not path.is_file():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


@dataclass(frozen=True)
class Movement:
    """How the picture moved from the reference to now, in the zones' pixels:
    a point at ``p`` in the reference is at ``R(turn_deg) p + (dx, dy)`` now."""

    dx: float
    dy: float
    turn_deg: float
    agreement: float

    @property
    def still(self) -> bool:
        return math.hypot(self.dx, self.dy) < STILL_PX and abs(self.turn_deg) < STILL_DEG

    def apply(self, point: tuple[float, float]) -> tuple[float, float]:
        c, s = math.cos(math.radians(self.turn_deg)), math.sin(math.radians(self.turn_deg))
        x, y = point
        return (c * x - s * y + self.dx, s * x + c * y + self.dy)


def _edges(grey: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    peak = float(np.percentile(mag, 99)) or 1.0
    return np.clip(mag / peak, 0.0, 1.0)


def _stillMask(shape: tuple[int, int], ring: Ring, scale: float) -> np.ndarray:
    """255 where nothing moves: outside the rotor's edge, inside the picture."""
    h, w = shape
    mask = np.full((h, w), 255, np.uint8)
    cx, cy = ring.center[0] * scale, ring.center[1] * scale
    cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(ring.exit_radius * scale * DISC_MARGIN)), 0, -1)
    return mask


def measure(reference: np.ndarray, current: np.ndarray, zones: ChannelZones) -> Movement:
    """How ``current`` moved from ``reference`` (both stillPicture), in
    ``zones``' frame's pixels. Raises ValueError when it cannot be told."""
    if reference.shape != current.shape:
        raise ValueError(
            f"the reference picture is {reference.shape[1]}x{reference.shape[0]} and the camera's is "
            f"{current.shape[1]}x{current.shape[0]} at working size: the camera's shape changed"
        )
    scale = WORK_W / float(zones.frame[0])
    mask = _stillMask(reference.shape, zones.ring, scale)
    if int(np.count_nonzero(mask)) < 0.1 * mask.size:
        raise ValueError("too little of the picture stands still outside the channel to measure from")
    ref, cur = _edges(reference), _edges(current)
    # A start for the shift: phase correlation over the still parts.
    still = mask.astype(np.float32) / 255.0
    window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(ref * still, cur * still, window)
    warp = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        agreement, warp = cv2.findTransformECC(ref, cur, warp, cv2.MOTION_EUCLIDEAN, criteria, mask, 5)
    except cv2.error as exc:
        raise ValueError(f"the pictures could not be matched ({exc.err})") from exc
    if agreement < MIN_AGREEMENT:
        raise ValueError(
            f"the picture changed too much to follow (agreement {agreement:.2f}, needs {MIN_AGREEMENT}): "
            "something may block the camera, or it moved a long way"
        )
    turn = math.degrees(math.atan2(float(warp[1, 0]), float(warp[0, 0])))
    return Movement(
        dx=float(warp[0, 2]) / scale,
        dy=float(warp[1, 2]) / scale,
        turn_deg=turn,
        agreement=float(agreement),
    )


def moved(zones: ChannelZones, movement: Movement) -> ChannelZones:
    """``zones`` moved with the picture: the centers carried along, every
    angle turned with it, radii and widths as they were."""
    ring = zones.ring
    new_ring = Ring(
        center=movement.apply(ring.center),
        inner_radius=ring.inner_radius,
        outer_radius=ring.outer_radius,
        exit_radius=ring.exit_radius,
        inner_center=None if ring.inner_center is None else movement.apply(ring.inner_center),
    )
    turn = movement.turn_deg
    return replace(
        zones,
        ring=new_ring,
        drop=zones.drop.moved(turn),
        exit=zones.exit.moved(turn),
        reference_angle=normalizeAngle(zones.reference_angle + turn),
    )


def realign(zones: ChannelZones, frames: Sequence[np.ndarray]) -> tuple[ChannelZones, Movement]:
    """The saved ``zones`` moved to follow the camera, from its pictures now."""
    reference = loadReference(zones.channel)
    if reference is None:
        raise LookupError(
            "there is no reference picture for this channel yet: it is kept when the zones are saved. "
            "If the zones line up now, keep this picture as the reference"
        )
    h, w = frames[0].shape[:2]
    zones = zones.scaledTo((w, h))
    movement = measure(reference, stillPicture(frames), zones)
    return (zones if movement.still else moved(zones, movement)), movement
