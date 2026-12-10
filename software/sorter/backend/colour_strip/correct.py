"""A piece's colour, corrected by the strip read in the same frame, and the
BrickLink colours nearest it.

The eight tiles are known colours. Where the camera saw them, against what
they are, gives a correction for that frame's light and camera: a 3 x 4
affine map in linear RGB (each output channel a mix of the three inputs plus
an offset), fitted by least squares over the tiles that read cleanly. Tiles
missing, saturated (their true value is past the ceiling), uneven or blocked
are left out. Mixing channels needs colours to learn from: with fewer than
three coloured tiles left the map is a gain and an offset per channel,
fitted to what is left, which still takes out the light's colour and level.
With fewer than two grey tiles there is no correction and no guess.

The corrected colour is matched against the solid BrickLink colours with
color_rank's distance, the one the machine ranks colours with elsewhere.
Transparent, pearl, metallic and glitter colours are left to Brickognize.

The palette is the copy saved the last time Hive answered; nothing here asks
Hive for anything. Without a saved palette there is no guess.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

import color_rank

from .finder import srgbToLab
from .model import TILES, Reading

# What each tile is, as BrickLink gives it, for when the saved palette lacks one.
TILE_RGB = {
    5: "C91A09", 3: "F2CD37", 6: "237841", 7: "0055BF",
    1: "FFFFFF", 86: "A0A5A9", 85: "6C6E68", 11: "212121",
}
UNUSABLE = ("missing", "saturated", "uneven", "blocked")
MIN_NEUTRALS = 2
# Coloured tiles needed to fit the channels' mixing too.
MIN_CHROMATIC_FOR_MIX = 3
# How hard the full fit is pulled towards the plain map (inputs as they
# are), against noise. Linear values are small: more than this bends dark tiles.
RIDGE = 1e-4
# Fewer piece pixels than this and the piece's colour is not trusted.
MIN_PIECE_PIXELS = 150
TOP = 3
PALETTE_TTL_S = 600.0


def toLinear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def toSrgb(linear: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return 255.0 * np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hexRgb(text: str) -> np.ndarray:
    return np.array([int(text[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def rgbHex(rgb: Sequence[float]) -> str:
    return "".join(f"{max(0, min(255, int(round(v)))):02X}" for v in rgb)


# --- the palette ---------------------------------------------------------------

_palette_lock = threading.Lock()
_palette: tuple[float, list[dict[str, Any]]] | None = None


def solidPalette(colours: Sequence[Any] | None) -> list[dict[str, Any]]:
    out = []
    for c in colours or []:
        if not isinstance(c, dict) or c.get("id") is None or color_rank.hex_to_lab(c.get("rgb")) is None:
            continue
        if color_rank.finish(c.get("name"), c.get("is_trans")) != "solid":
            continue
        out.append({"id": int(c["id"]), "name": str(c.get("name") or ""), "rgb": str(c["rgb"]).lstrip("#").upper(), "is_trans": False})
    return out


def palette() -> list[dict[str, Any]]:
    """The solid colours of the saved palette, re-read every PALETTE_TTL_S."""
    global _palette
    with _palette_lock:
        if _palette is not None and time.time() - _palette[0] < PALETTE_TTL_S:
            return _palette[1]
    from hive_metadata_cache import get_cached_palette

    colours = solidPalette(get_cached_palette())
    with _palette_lock:
        _palette = (time.time(), colours)
    return colours


def tileTargets(colours: Sequence[dict[str, Any]]) -> list[np.ndarray]:
    by_id = {c["id"]: c["rgb"] for c in colours}
    return [hexRgb(by_id.get(t.bricklink_id) or TILE_RGB[t.bricklink_id]) for t in TILES]


# --- the correction ----------------------------------------------------------


@dataclass(frozen=True)
class Correction:
    matrix: np.ndarray  # 4 x 3: [r, g, b, 1] (linear) -> r, g, b (linear)
    tiles: tuple[str, ...]  # the tiles it was fitted to
    kind: str  # "mix" (3 x 4) or "gain" (a gain and an offset per channel)
    error: float  # mean delta E of those tiles, corrected, from what they are

    def apply(self, rgb: Sequence[float]) -> np.ndarray:
        x = np.append(toLinear(np.asarray(rgb, dtype=np.float64)), 1.0)
        return toSrgb(x @ self.matrix)


def fit(
    readings: Sequence[Optional[Reading]],
    flags: Sequence[Sequence[str]],
    targets: Sequence[np.ndarray],
) -> tuple[Optional[Correction], Optional[str]]:
    """The correction from one frame's tiles, or None and why not."""
    use = [
        i for i, (r, f) in enumerate(zip(readings, flags))
        if r is not None and not any(flag in f for flag in UNUSABLE)
    ]
    neutrals = [i for i in use if not TILES[i].chromatic]
    if len(neutrals) < MIN_NEUTRALS:
        return None, f"Only {len(neutrals)} grey tiles read cleanly; {MIN_NEUTRALS} are needed."
    x = np.array([np.append(toLinear(np.array(readings[i].rgb)), 1.0) for i in use])
    y = np.array([toLinear(targets[i]) for i in use])
    if len(use) - len(neutrals) >= MIN_CHROMATIC_FOR_MIX:
        kind = "mix"
        plain = np.vstack([np.eye(3), np.zeros((1, 3))])
        ridge = RIDGE * len(use) * np.eye(4)
        matrix = np.linalg.solve(x.T @ x + ridge, x.T @ y + ridge @ plain)
    else:
        kind = "gain"
        matrix = np.zeros((4, 3))
        for ch in range(3):
            (gain, offset), *_ = np.linalg.lstsq(x[:, [ch, 3]], y[:, ch], rcond=None)
            matrix[ch, ch], matrix[3, ch] = gain, offset
    corrected = toSrgb(x @ matrix)
    error = float(np.mean([math.dist(srgbToLab(c), srgbToLab(targets[i])) for c, i in zip(corrected, use)]))
    return Correction(matrix=matrix, tiles=tuple(TILES[i].name for i in use), kind=kind, error=error), None


# --- the guess -----------------------------------------------------------------


@dataclass(frozen=True)
class Guess:
    rgb: tuple[float, float, float]  # the piece's colour, corrected
    lab: tuple[float, float, float]
    top: list[dict[str, Any]]  # nearest solid colours: id, name, rgb, distance, score


def nearest(rgb: Sequence[float], colours: Sequence[dict[str, Any]], top: int = TOP) -> list[dict[str, Any]]:
    """The colours nearest ``rgb`` by color_rank's distance, nearest first;
    score is exp(-distance / color_rank.KERNEL_SCALE)."""
    probe = {"rgb": rgbHex(rgb), "name": "", "is_trans": False}
    ranked = []
    for c in colours:
        d = color_rank.color_distance(probe, c)
        if d is not None:
            ranked.append((d[0], c))
    ranked.sort(key=lambda p: p[0])
    return [
        {"id": c["id"], "name": c["name"], "rgb": c["rgb"], "distance": round(d, 2),
         "score": round(math.exp(-d / color_rank.KERNEL_SCALE), 4)}
        for d, c in ranked[:top]
    ]


def guess(rgb: Sequence[float], correction: Correction, colours: Sequence[dict[str, Any]]) -> Guess:
    corrected = correction.apply(rgb)
    lab = srgbToLab(corrected)
    return Guess(
        rgb=tuple(round(float(v), 2) for v in corrected),
        lab=tuple(round(float(v), 2) for v in lab),
        top=nearest(corrected, colours),
    )
