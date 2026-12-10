"""Finds the colour strip in classification-camera frames and reads its tiles.

No model: the strip is a small, fixed thing to look for. Eight tiles of equal
size in a known order, on the wall at the edge of the view.

1. The frames are shrunk to SEARCH_LONG_SIDE pixels on their long side and
   combined into one picture (the per-pixel median), so a piece moving over a
   tile in one frame does not hide it.
2. Each coloured tile (Red, Yellow, Green, Blue) gives candidates: patches
   colourful enough (``min_chroma``), in its hue window, of a tile's size and
   roughly solid.
3. One candidate of each forms the chain Red, Yellow, Green, Blue: evenly
   spaced, of one size, turning little from step to step. The best-fitting
   chain is the strip's coloured half. A loose piece or two is not a chain.
4. The neutral four (White, Light Bluish Gray, Dark Bluish Gray, Black) are
   not looked for on their own: next to a grey wall they would be lost. They
   are stepped to from Blue, one pitch at a time, carrying the chain's turn,
   and each step settles on the most even patch near where it lands.
5. The neutrals must read light to dark, in that order. If they do not, a step
   landed on the wall and the search fails rather than keep a wrong strip.

Readings are always taken from full-resolution pixels: the median colour of
each tile's read area, its CIELAB, the spread of its brightness, and the share
of pixels piled at a channel's ceiling.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np

from .model import (
    CHROMATIC,
    HUE_WINDOWS,
    NEUTRALS,
    TILES,
    Detection,
    Point,
    Reading,
    Settings,
    TileBox,
)

SEARCH_LONG_SIDE = 960
CANDIDATES_PER_COLOUR = 16  # a wooden table or a red bin gives many red and yellow patches
MIN_FILL = 0.45  # a candidate's share of its bounding box: a tile seen at an angle is still mostly solid
MAX_ASPECT = 3.0
MAX_PITCH_SPREAD = 0.25  # each step of the chain within this share of the mean step
PITCH_PER_SIZE = (0.8, 2.4)  # the mean step over the mean tile size: tiles sit side by side
MAX_SIZE_RATIO = 1.8
MAX_TURN_DEG = 25.0  # between neighbouring steps of the coloured chain
MAX_CARRIED_TURN_DEG = 12.0  # the turn carried on past Blue, per step
NEUTRAL_ALONG = 0.30  # how far (in pitches) a neutral may settle from where its step landed, along the strip
NEUTRAL_ACROSS = 0.25  # and across it
TURN_FADE = 0.5  # the share of the carried turn kept at each neutral step
MIN_NEUTRAL_GAP_L = 4.0  # each neutral this much lighter (CIELAB L) than the next
SATURATED_SHARE = 0.10  # a tile with this share piled at a ceiling is saturated
SATURATION_FLOOR = 200
LUMA = np.array([0.299, 0.587, 0.114])  # sRGB R, G, B to brightness, 0..255  # a pile-up below this value is a flat colour, not the camera's ceiling


@dataclass(frozen=True)
class Candidate:
    center: Point  # search-scale pixels
    area: float
    along: float  # extent along and across the strip, set once the chain is known
    across: float
    pixels: np.ndarray = field(repr=False, compare=False)  # (n, 2) x, y


@dataclass
class FindResult:
    detection: Detection | None
    problems: list[str]
    candidates: dict[str, int]
    seconds: float


# --- colour --------------------------------------------------------------------


def srgbToLab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0..255, last axis R, G, B) to CIELAB (D65), the conversion
    color_rank.hex_to_lab uses, so readings compare with the catalog's colours."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883
    t = np.stack([x, y, z], -1)
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def deltaE(a: Sequence[float], b: Sequence[float]) -> float:
    return float(math.dist(a, b))


def _inHue(hue: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    start, end = window
    return (hue >= start) & (hue < end) if start <= end else (hue >= start) | (hue < end)


# --- the search picture --------------------------------------------------------


def _searchPicture(frames: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    h, w = frames[0].shape[:2]
    scale = min(1.0, SEARCH_LONG_SIDE / float(max(h, w)))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    small = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames if f.shape[:2] == (h, w)]
    combined = small[0] if len(small) == 1 else np.median(np.stack(small), axis=0).astype(np.uint8)
    return cv2.GaussianBlur(combined, (3, 3), 0), scale


def _candidates(lab: np.ndarray, settings: Settings, width: int) -> dict[str, list[Candidate]]:
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    colourful = chroma >= settings.min_chroma
    min_side = width * settings.tile_min_pct / 100.0
    max_side = width * settings.tile_max_pct / 100.0
    kernel = np.ones((3, 3), np.uint8)
    out: dict[str, list[Candidate]] = {}
    for tile in CHROMATIC:
        mask = (colourful & _inHue(hue, HUE_WINDOWS[tile.name])).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found: list[Candidate] = []
        for i in range(1, count):
            bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
            side = math.sqrt(area)
            if not (min_side <= side <= max_side):
                continue
            if area / float(bw * bh) < MIN_FILL or max(bw, bh) / float(max(1, min(bw, bh))) > MAX_ASPECT:
                continue
            ys, xs = np.nonzero(labels == i)
            found.append(
                Candidate(
                    center=(float(centroids[i][0]), float(centroids[i][1])),
                    area=float(area),
                    along=side,
                    across=side,
                    pixels=np.stack([xs, ys], -1).astype(np.float64),
                )
            )
        found.sort(key=lambda c: -c.area)
        out[tile.name] = found[:CANDIDATES_PER_COLOUR]
    return out


# --- the chain -----------------------------------------------------------------


def _turn(u: np.ndarray, v: np.ndarray) -> float:
    """Signed angle in radians from u to v."""
    return math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])


def _rotate(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _neighbours(a: Candidate, b: Candidate) -> bool:
    """Whether two candidates could be neighbouring tiles: of a size, and one
    step apart. Loose on purpose; the whole chain is judged after."""
    sa, sb = math.sqrt(a.area), math.sqrt(b.area)
    if max(sa, sb) / min(sa, sb) > MAX_SIZE_RATIO:
        return False
    step = math.dist(a.center, b.center) / ((sa + sb) / 2.0)
    return PITCH_PER_SIZE[0] * (1 - MAX_PITCH_SPREAD) <= step <= PITCH_PER_SIZE[1] * (1 + MAX_PITCH_SPREAD)


def _plausibleChains(lists: list[list[Candidate]]) -> Iterable[tuple[Candidate, ...]]:
    """Every chain of one candidate per list in which each pair in turn could
    be neighbours: far fewer than every combination."""

    def extend(chain: tuple[Candidate, ...]) -> Iterable[tuple[Candidate, ...]]:
        if len(chain) == len(lists):
            yield chain
            return
        for c in lists[len(chain)]:
            if not chain or _neighbours(chain[-1], c):
                yield from extend(chain + (c,))

    yield from extend(())


def _bestChain(cands: dict[str, list[Candidate]]) -> tuple[list[Candidate], float] | None:
    lists = [cands[t.name] for t in CHROMATIC]
    best: tuple[float, list[Candidate]] | None = None
    for combo in _plausibleChains(lists):
        pts = np.array([c.center for c in combo])
        steps = np.diff(pts, axis=0)
        dists = np.hypot(steps[:, 0], steps[:, 1])
        pitch = float(dists.mean())
        if pitch <= 0 or np.max(np.abs(dists - pitch)) / pitch > MAX_PITCH_SPREAD:
            continue
        sizes = np.array([math.sqrt(c.area) for c in combo])
        if sizes.max() / sizes.min() > MAX_SIZE_RATIO:
            continue
        if not (PITCH_PER_SIZE[0] <= pitch / sizes.mean() <= PITCH_PER_SIZE[1]):
            continue
        turns = [_turn(steps[i], steps[i + 1]) for i in range(len(steps) - 1)]
        if max(abs(t) for t in turns) > math.radians(MAX_TURN_DEG):
            continue
        score = float(np.sum(((dists - pitch) / pitch) ** 2) + np.sum(np.square(turns)) + np.var(sizes / sizes.mean()))
        if best is None or score < best[0]:
            best = (score, list(combo))
    return None if best is None else (best[1], best[0])


def _extent(pixels: np.ndarray, center: Point, direction: np.ndarray) -> tuple[float, float]:
    """A patch's length along ``direction`` and across it (5th to 95th percentile)."""
    rel = pixels - np.array(center)
    perp = np.array([-direction[1], direction[0]])
    a, b = rel @ direction, rel @ perp
    return (float(np.percentile(a, 95) - np.percentile(a, 5)), float(np.percentile(b, 95) - np.percentile(b, 5)))


def _settle(luma: np.ndarray, guess: np.ndarray, direction: np.ndarray, pitch: float, half: float) -> tuple[np.ndarray, float]:
    """Where a neutral tile is near ``guess`` (within NEUTRAL_ALONG pitches
    along the strip and NEUTRAL_ACROSS across it), and how even it is there
    (standard deviation of sRGB luma, 0..255).

    Inside an even tile every position of a square of side 2 * half is as
    even as the next, so the tile is the middle of the positions about as even
    as the best one and about as light: the second rule keeps an even stretch
    of wall beside the tile from pulling it over."""
    h, w = luma.shape
    perp = np.array([-direction[1], direction[0]])
    r = max(1, int(round(half)))
    scored: list[tuple[float, float, np.ndarray]] = []
    for da in np.linspace(-NEUTRAL_ALONG, NEUTRAL_ALONG, 13) * pitch:
        for dc in np.linspace(-NEUTRAL_ACROSS, NEUTRAL_ACROSS, 7) * pitch:
            p = guess + da * direction + dc * perp
            x, y = int(round(p[0])), int(round(p[1]))
            if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
                continue
            patch = luma[y - r : y + r + 1, x - r : x + r + 1]
            scored.append((float(patch.std()), float(patch.mean()), p))
    if not scored:
        return guess, math.inf
    best_std, best_mean, _ = min(scored, key=lambda s: s[0])
    near = [p for std, mean, p in scored if std <= best_std * 1.3 + 0.3 and abs(mean - best_mean) <= 8.0]
    return np.mean(near, axis=0), best_std


def _quad(center: np.ndarray, direction: np.ndarray, along: float, across: float) -> tuple[Point, ...]:
    perp = np.array([-direction[1], direction[0]])
    a, c = direction * along / 2.0, perp * across / 2.0
    corners = [center - a - c, center + a - c, center + a + c, center - a + c]
    return tuple((float(p[0]), float(p[1])) for p in corners)


# --- reading -------------------------------------------------------------------


def readQuad(frame: np.ndarray, quad: Sequence[Point], name: str) -> Reading | None:
    """One tile's reading from a BGR frame, over the pixels inside ``quad``."""
    h, w = frame.shape[:2]
    pts = np.array(quad, dtype=np.float64)
    x0, y0 = max(0, int(math.floor(pts[:, 0].min()))), max(0, int(math.floor(pts[:, 1].min())))
    x1, y1 = min(w, int(math.ceil(pts[:, 0].max())) + 1), min(h, int(math.ceil(pts[:, 1].max())) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = frame[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(pts - [x0, y0]).astype(np.int32), 1)
    return readPixels(crop[mask.astype(bool)], name)


def readPixels(px: np.ndarray, name: str) -> Reading | None:
    """A reading of BGR pixels (n x 3): their median colour, its CIELAB, the
    spread of their brightness, and the share piled at a channel's ceiling.
    Tiles and pieces are read with this, so their readings compare."""
    if len(px) < 4:
        return None
    rgb = px[:, ::-1].astype(np.float64)
    median = np.median(rgb, axis=0)
    luma = rgb @ LUMA
    piled = np.zeros(len(rgb), bool)
    for ch in range(3):
        top = rgb[:, ch].max()
        if top >= SATURATION_FLOOR:
            at_top = rgb[:, ch] >= top
            if at_top.mean() >= SATURATED_SHARE:
                piled |= at_top
    lab = srgbToLab(median)
    return Reading(
        name=name,
        rgb=(float(median[0]), float(median[1]), float(median[2])),
        lab=(float(lab[0]), float(lab[1]), float(lab[2])),
        spread=float(luma.std()),
        saturated=float(piled.mean()),
        pixels=int(len(px)),
    )


def readTiles(frame: np.ndarray, tiles: Iterable[TileBox]) -> list[Reading | None]:
    return [readQuad(frame, t.read, t.name) for t in tiles]


def _medianReading(readings: list[Reading]) -> Reading:
    rgb = np.median(np.array([r.rgb for r in readings]), axis=0)
    lab = srgbToLab(rgb)
    return Reading(
        name=readings[0].name,
        rgb=(float(rgb[0]), float(rgb[1]), float(rgb[2])),
        lab=(float(lab[0]), float(lab[1]), float(lab[2])),
        spread=float(np.median([r.spread for r in readings])),
        saturated=float(np.median([r.saturated for r in readings])),
        pixels=int(np.median([r.pixels for r in readings])),
    )


# --- the search ----------------------------------------------------------------


def find(frames: Sequence[np.ndarray], settings: Settings) -> FindResult:
    """Look for the strip in ``frames`` (BGR, the newest last). Problems say,
    in words a person can act on, why there is no detection."""
    started = time.monotonic()
    if not frames:
        return FindResult(None, ["No frames from the classification camera."], {}, 0.0)
    full_h, full_w = frames[-1].shape[:2]
    picture, scale = _searchPicture(frames)
    lab = srgbToLab(picture[..., ::-1])
    cands = _candidates(lab, settings, picture.shape[1])
    counts = {name: len(c) for name, c in cands.items()}

    def failed(*problems: str) -> FindResult:
        return FindResult(None, list(problems), counts, time.monotonic() - started)

    missing = [t.name for t in CHROMATIC if not cands[t.name]]
    if missing:
        return failed(
            f"No {' or '.join(missing)} tile found. Check the strip is in view and lit, "
            "or lower the colour threshold or the smallest tile size."
        )
    chain = _bestChain(cands)
    if chain is None:
        return failed(
            "Red, Yellow, Green and Blue patches were found, but not side by side and evenly spaced "
            "as the strip's tiles are. Check the tile size range."
        )
    coloured, _score = chain
    pts = [np.array(c.center) for c in coloured]
    steps = [pts[i + 1] - pts[i] for i in range(3)]
    pitch = float(np.mean([np.hypot(*s) for s in steps]))
    turn = float(np.clip(np.mean([_turn(steps[i], steps[i + 1]) for i in range(2)]), -math.radians(MAX_CARRIED_TURN_DEG), math.radians(MAX_CARRIED_TURN_DEG)))

    # Each tile's size along and across the strip, from the coloured four.
    alongs, acrosses = [], []
    for i, c in enumerate(coloured):
        d = steps[min(i, 2)] / np.hypot(*steps[min(i, 2)])
        a, b = _extent(c.pixels, c.center, d)
        alongs.append(a)
        acrosses.append(b)
    along, across = float(np.median(alongs)), float(np.median(acrosses))

    centers = list(pts)
    directions = [steps[0] / np.hypot(*steps[0])] + [s / np.hypot(*s) for s in steps]
    direction = directions[-1]
    luma_small = picture[..., ::-1].astype(np.float64) @ LUMA
    half = 0.5 * min(along, across) * settings.read_pct / 100.0
    steps_taken = 0
    for tile in NEUTRALS:
        direction = _rotate(direction, turn)
        guess = centers[-1] + direction * pitch
        settled, unevenness = _settle(luma_small, guess, direction, pitch, half)
        if unevenness > settings.max_unevenness:
            return failed(
                f"No even patch where the {tile.name} tile should be (brightness spread {unevenness:.1f}, "
                f"most allowed {settings.max_unevenness:.1f}). Is it missing, in glare, or covered?"
            )
        step = settled - centers[-1]
        length = float(np.hypot(*step))
        if length > 0:
            # Where the tile really was says where the strip goes next. The
            # coloured four's turn is only an estimate (a patch can take in a
            # tile's side and sit off its face), so it fades with each step
            # instead of piling up, and the pitch learns from the real steps.
            direction = step / length
            turn *= TURN_FADE
            steps_taken += 1
            pitch += (length - pitch) / (steps_taken + 3)
        centers.append(settled)
        directions.append(direction)

    # Red ends the strip, so its side face is in view too and its patch's
    # middle sits off its face: it is placed as the neutrals are, one pitch
    # back from Yellow, and settled there.
    back = centers[1] - centers[2]
    if np.hypot(*back) > 0:
        back = back / np.hypot(*back)
        settled, unevenness = _settle(luma_small, centers[1] + back * pitch, back, pitch, half)
        if unevenness <= settings.max_unevenness:
            centers[0] = settled
            directions[0] = -back

    read_frac = settings.read_pct / 100.0
    tiles: list[TileBox] = []
    for tile, c, d in zip(TILES, centers, directions):
        center = c / scale
        box = _quad(center, d, along / scale, across / scale)
        read = _quad(center, d, along * read_frac / scale, across * read_frac / scale)
        if any(not (0 <= x < full_w and 0 <= y < full_h) for x, y in box):
            return failed(f"The {tile.name} tile would be outside the picture. Is the whole strip in view?")
        tiles.append(TileBox(tile.name, tile.bricklink_id, (float(center[0]), float(center[1])), box, read))

    per_frame = [readTiles(f, tiles) for f in frames if f.shape[:2] == (full_h, full_w)]
    reference: list[Reading] = []
    for i, tile in enumerate(TILES):
        got = [r[i] for r in per_frame if r[i] is not None]
        if not got:
            return failed(f"The {tile.name} tile's area holds no pixels to read.")
        reference.append(_medianReading(got))

    neutral_l = [r.lab[0] for r in reference[len(CHROMATIC) :]]
    for upper, lower, a, b in zip(NEUTRALS, NEUTRALS[1:], neutral_l, neutral_l[1:]):
        if a - b < MIN_NEUTRAL_GAP_L:
            clipped = [r.name for r in reference[len(CHROMATIC) :] if r.saturated >= SATURATED_SHARE]
            if clipped:
                return failed(
                    f"{' and '.join(clipped)} {'is' if len(clipped) == 1 else 'are'} saturated, so the grey tiles "
                    "cannot be told apart. Lower the camera's exposure or the lamp."
                )
            return failed(
                f"{upper.name} did not read lighter than {lower.name} "
                f"(L {a:.0f} against {b:.0f}), so the grey tiles were not where the search stepped. "
                "Check none is missing, out of order, or in shadow."
            )

    detection = Detection(
        frame=(full_w, full_h),
        tiles=tuple(tiles),
        reference=tuple(reference),
        settings=settings,
        found_at=round(time.time(), 3),
        frames_used=len(per_frame),
    )
    return FindResult(detection, [], counts, time.monotonic() - started)


# --- checks --------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    key: str
    ok: bool
    message: str


def tileFlags(reading: Reading | None, settings: Settings, reference: Reading | None = None) -> list[str]:
    """What might make one tile's reading untrustworthy: "missing", "saturated",
    "uneven", "blocked" (far from its reference)."""
    if reading is None:
        return ["missing"]
    flags = []
    if reading.saturated >= SATURATED_SHARE:
        flags.append("saturated")
    if reading.spread > settings.max_unevenness:
        flags.append("uneven")
    if reference is not None and deltaE(reading.lab, reference.lab) > settings.blocked_delta_e:
        flags.append("blocked")
    return flags


def checks(readings: Sequence[Reading | None], settings: Settings, reference: Sequence[Reading] | None = None) -> list[Check]:
    """The strip's checks over one set of readings, in the order the page lists them."""
    out: list[Check] = []
    flags = [tileFlags(r, settings, reference[i] if reference else None) for i, r in enumerate(readings)]
    missing = [TILES[i].name for i, f in enumerate(flags) if "missing" in f]
    out.append(Check("all_tiles", not missing, "All eight tiles read." if not missing else f"No pixels for {', '.join(missing)}."))
    neutral = [r.lab[0] if r is not None else None for r in readings[len(CHROMATIC) :]]
    ordered = all(a is not None and b is not None and a - b >= MIN_NEUTRAL_GAP_L for a, b in zip(neutral, neutral[1:]))
    out.append(
        Check(
            "neutral_order",
            ordered,
            "White, the greys and Black read light to dark."
            if ordered
            else "The neutral tiles do not read light to dark: one is blocked, missing or in shadow.",
        )
    )
    for key, word, advice in (
        ("saturated", "saturated", "lower the exposure or the lamp"),
        ("uneven", "uneven", "a glare, shadow or edge is in the read area"),
        ("blocked", "far from its reference", "a piece may be over it, or the light changed"),
    ):
        bad = [TILES[i].name for i, f in enumerate(flags) if key in f]
        if key == "blocked" and reference is None:
            continue
        out.append(Check(key, not bad, f"No tile {word}." if not bad else f"{', '.join(bad)} {'is' if len(bad) == 1 else 'are'} {word}: {advice}."))
    return out
