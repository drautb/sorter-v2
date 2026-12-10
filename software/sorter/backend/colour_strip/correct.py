"""A piece's colour, corrected by the strip read in the same frame, and the
BrickLink colours nearest it.

The strip's grey tiles (White, the two bluish greys, Black) are known
colours. Where the camera saw them, against what they are, gives a
correction for that frame's light and camera: per channel, in linear light,
a line from zero through each grey as seen to the grey as it is, carried on
past the lightest at its last slope. It takes out the light's colour and the
camera's tone, and never mixes channels. Greys missing, saturated (their
true value is past the ceiling), uneven or blocked are left out; with fewer
than two left there is no correction and no guess.

A 3 x 4 mix of the channels fitted to all eight tiles was tried first. On a
machine's real readings it turned black pieces brown and dark greys purple
(the fit trades the dark tiles off against the bright ones), and agreed with
the machine's colour less often than this curve (48% of pieces against 56%).
The coloured tiles are now the correction's check: how far they land from
their colours, corrected, is its error.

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
# Which way guesses are made. Readings guessed another way (or not at all)
# are guessed again from their stored tiles when the recorder starts.
METHOD = "grey-curve-1"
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
    # Per channel, the curve's knots in linear light: seen -> true, from 0 up.
    knots: tuple[tuple[np.ndarray, np.ndarray], ...]
    tiles: tuple[str, ...]  # the greys it was fitted to
    kind: str  # "curve"
    # Mean delta E of the clean coloured tiles, corrected, from their colours
    # (of the greys when no coloured tile read cleanly). None without either.
    error: Optional[float]

    def applyLinear(self, linear: np.ndarray) -> np.ndarray:
        out = np.empty(3)
        for ch, (xs, ys) in enumerate(self.knots):
            v = float(linear[ch])
            if v > xs[-1]:
                slope = (ys[-1] - ys[-2]) / max(1e-9, xs[-1] - xs[-2])
                out[ch] = ys[-1] + (v - xs[-1]) * slope
            else:
                out[ch] = float(np.interp(v, xs, ys))
        return out

    def apply(self, rgb: Sequence[float]) -> np.ndarray:
        return toSrgb(self.applyLinear(toLinear(np.asarray(rgb, dtype=np.float64))))


def fit(
    readings: Sequence[Optional[Reading]],
    flags: Sequence[Sequence[str]],
    targets: Sequence[np.ndarray],
) -> tuple[Optional[Correction], Optional[str]]:
    """The correction from one frame's tiles, or None and why not."""
    clean = [
        i for i, (r, f) in enumerate(zip(readings, flags))
        if r is not None and not any(flag in f for flag in UNUSABLE)
    ]
    greys = [i for i in clean if not TILES[i].chromatic]
    if len(greys) < MIN_NEUTRALS:
        return None, f"Only {len(greys)} grey tiles read cleanly; {MIN_NEUTRALS} are needed."
    seen = np.array([toLinear(np.array(readings[i].rgb)) for i in greys])
    true = np.array([toLinear(targets[i]) for i in greys])
    knots = []
    for ch in range(3):
        order = np.argsort(seen[:, ch])
        xs, ys = [0.0], [0.0]
        for k in order:
            # Equal readings (two greys clipped alike) would make the curve a cliff.
            if seen[k, ch] > xs[-1] + 1e-6:
                xs.append(float(seen[k, ch]))
                ys.append(float(max(true[k, ch], ys[-1])))  # never darker for brighter
        if len(xs) < 2:
            return None, "The grey tiles read alike; the correction cannot be fitted."
        knots.append((np.array(xs), np.array(ys)))
    correction = Correction(knots=tuple(knots), tiles=tuple(TILES[i].name for i in greys), kind="curve", error=None)
    check = [i for i in clean if TILES[i].chromatic] or greys
    error = float(np.mean([math.dist(srgbToLab(correction.apply(readings[i].rgb)), srgbToLab(targets[i])) for i in check]))
    return Correction(knots=correction.knots, tiles=correction.tiles, kind="curve", error=error), None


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
