"""The colour strip on the classification channel: its tiles, the settings its
search takes, and where the search found each tile.

The strip is eight 1 x 1 LEGO tiles on C4's stator wall, in the classification
camera's view (docs: hardware/assembly/feeder/c-channels/classification-channel,
step 5). Built from one end: Black, Dark Bluish Gray, Light Bluish Gray, White,
Blue, Green, Yellow, Red. ``TILES`` lists them from the other end, Red first,
because the search starts at the coloured four (they stand out from the wall)
and steps on from Blue to the neutrals. Either way round on the wall is fine:
the search follows the tiles, not the screen.

A tile's ``box`` is the quadrilateral the search took as its face, and ``read``
the smaller one inside it whose pixels are read, so no edge, gap or wall gets in.
Points are (x, y) in the full-resolution frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping


@dataclass(frozen=True)
class Tile:
    name: str
    bricklink_id: int
    chromatic: bool


TILES: tuple[Tile, ...] = (
    Tile("Red", 5, True),
    Tile("Yellow", 3, True),
    Tile("Green", 6, True),
    Tile("Blue", 7, True),
    Tile("White", 1, False),
    Tile("Light Bluish Gray", 86, False),
    Tile("Dark Bluish Gray", 85, False),
    Tile("Black", 11, False),
)
CHROMATIC: tuple[Tile, ...] = tuple(t for t in TILES if t.chromatic)
NEUTRALS: tuple[Tile, ...] = tuple(t for t in TILES if not t.chromatic)

# Each coloured tile's hue window, in degrees of CIELAB hue (atan2(b, a)),
# start to end going up through 0 where start > end. Wide on purpose: the
# camera's white balance moves hues, and the chain the four must form (evenly
# spaced, in this order) is what rules out a stray piece, not the hue.
HUE_WINDOWS: dict[str, tuple[float, float]] = {
    "Red": (335.0, 60.0),
    "Yellow": (60.0, 115.0),
    "Green": (115.0, 210.0),
    "Blue": (210.0, 325.0),
}


@dataclass(frozen=True)
class SettingSpec:
    default: float
    low: float
    high: float
    integer: bool = False


# What the search and the checks take. Each one's bounds keep a typo from
# making the search meaningless; the defaults fit a standard build.
SETTING_SPECS: dict[str, SettingSpec] = {
    # How colourful (CIELAB chroma) a patch must be to count as Red, Yellow,
    # Green or Blue.
    "min_chroma": SettingSpec(18.0, 4.0, 60.0),
    # A tile's size, as the square root of its area, in percent of the
    # frame's width.
    "tile_min_pct": SettingSpec(0.8, 0.1, 10.0),
    "tile_max_pct": SettingSpec(6.0, 0.5, 20.0),
    # The share of each tile's face (along and across) that is read.
    "read_pct": SettingSpec(50.0, 15.0, 90.0),
    # The spread of brightness (standard deviation of sRGB luma, 0..255)
    # inside a tile's read area past which it is called uneven. Brightness,
    # not CIELAB L: L stretches the small differences near black, so Black
    # would read uneven whenever the picture is a little brighter.
    "max_unevenness": SettingSpec(12.0, 1.0, 60.0),
    # How far (delta E 1976) a tile's live reading may be from its reference
    # before it is called blocked: a piece over it, or the light changed a lot.
    "blocked_delta_e": SettingSpec(12.0, 1.0, 60.0),
    # How many recent frames the search combines. More frames let a moving
    # piece over a tile average out.
    "frames": SettingSpec(8, 1, 30, integer=True),
}


@dataclass(frozen=True)
class Settings:
    min_chroma: float = SETTING_SPECS["min_chroma"].default
    tile_min_pct: float = SETTING_SPECS["tile_min_pct"].default
    tile_max_pct: float = SETTING_SPECS["tile_max_pct"].default
    read_pct: float = SETTING_SPECS["read_pct"].default
    max_unevenness: float = SETTING_SPECS["max_unevenness"].default
    blocked_delta_e: float = SETTING_SPECS["blocked_delta_e"].default
    frames: int = int(SETTING_SPECS["frames"].default)


def settingsFromDict(raw: Any, base: Settings | None = None) -> Settings:
    """Settings from a stored or posted dict: unknown keys are ignored, missing
    ones come from ``base`` (else the defaults), and every value is clamped to
    its bounds. The tile size range is kept in order."""
    base = base or Settings()
    values = asdict(base)
    if isinstance(raw, Mapping):
        for key, spec in SETTING_SPECS.items():
            value = raw.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            value = min(spec.high, max(spec.low, float(value)))
            values[key] = int(round(value)) if spec.integer else value
    if values["tile_min_pct"] > values["tile_max_pct"]:
        values["tile_min_pct"], values["tile_max_pct"] = values["tile_max_pct"], values["tile_min_pct"]
    return Settings(**values)


def settingsToDict(settings: Settings) -> dict[str, Any]:
    return asdict(settings)


def settingSpecsPayload() -> dict[str, Any]:
    return {
        f.name: {
            "default": SETTING_SPECS[f.name].default,
            "low": SETTING_SPECS[f.name].low,
            "high": SETTING_SPECS[f.name].high,
            "integer": SETTING_SPECS[f.name].integer,
        }
        for f in fields(Settings)
    }


Point = tuple[float, float]


@dataclass(frozen=True)
class TileBox:
    name: str
    bricklink_id: int
    center: Point
    box: tuple[Point, ...]
    read: tuple[Point, ...]


@dataclass(frozen=True)
class Reading:
    """One tile's pixels in one frame: median sRGB (0..255), its CIELAB, the
    spread of brightness (standard deviation of sRGB luma, 0..255), and the
    share of pixels piled up at a channel's ceiling (the camera saturating)."""

    name: str
    rgb: tuple[float, float, float]
    lab: tuple[float, float, float]
    spread: float
    saturated: float
    pixels: int


@dataclass(frozen=True)
class Detection:
    """Where the strip was found and what each tile read then: ``reference``
    is the reading later frames are compared with (and, later, corrected
    towards)."""

    frame: tuple[int, int]
    tiles: tuple[TileBox, ...]
    reference: tuple[Reading, ...]
    settings: Settings
    found_at: float
    frames_used: int
    notes: tuple[str, ...] = field(default_factory=tuple)


def _point(raw: Any) -> Point | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(v, (int, float)) for v in raw):
        return (float(raw[0]), float(raw[1]))
    return None


def _points(raw: Any) -> tuple[Point, ...] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return None
    out = [_point(p) for p in raw]
    return None if any(p is None for p in out) else tuple(out)  # type: ignore[arg-type]


def _triple(raw: Any) -> tuple[float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 3 and all(isinstance(v, (int, float)) for v in raw):
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return None


def readingToDict(reading: Reading) -> dict[str, Any]:
    return {
        "name": reading.name,
        "rgb": [round(v, 2) for v in reading.rgb],
        "lab": [round(v, 2) for v in reading.lab],
        "spread": round(reading.spread, 3),
        "saturated": round(reading.saturated, 4),
        "pixels": reading.pixels,
    }


def readingFromDict(raw: Any) -> Reading | None:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("name"), str):
        return None
    rgb, lab = _triple(raw.get("rgb")), _triple(raw.get("lab"))
    if rgb is None or lab is None:
        return None
    return Reading(
        name=raw["name"],
        rgb=rgb,
        lab=lab,
        spread=float(raw.get("spread") or 0.0),
        saturated=float(raw.get("saturated") or 0.0),
        pixels=int(raw.get("pixels") or 0),
    )


def detectionToDict(detection: Detection) -> dict[str, Any]:
    def pts(points: tuple[Point, ...]) -> list[list[float]]:
        return [[round(x, 2), round(y, 2)] for x, y in points]

    return {
        "frame": list(detection.frame),
        "tiles": [
            {
                "name": t.name,
                "bricklink_id": t.bricklink_id,
                "center": [round(t.center[0], 2), round(t.center[1], 2)],
                "box": pts(t.box),
                "read": pts(t.read),
            }
            for t in detection.tiles
        ],
        "reference": [readingToDict(r) for r in detection.reference],
        "settings": settingsToDict(detection.settings),
        "found_at": detection.found_at,
        "frames_used": detection.frames_used,
        "notes": list(detection.notes),
    }


def detectionFromDict(raw: Any) -> Detection | None:
    """A stored detection, or None when anything it needs is missing: a
    detection that does not have all eight tiles is not one."""
    if not isinstance(raw, Mapping):
        return None
    frame = raw.get("frame")
    if not (isinstance(frame, (list, tuple)) and len(frame) == 2):
        return None
    tiles: list[TileBox] = []
    for entry in raw.get("tiles") or []:
        if not isinstance(entry, Mapping):
            return None
        center, box, read = _point(entry.get("center")), _points(entry.get("box")), _points(entry.get("read"))
        if center is None or box is None or read is None or not isinstance(entry.get("name"), str):
            return None
        tiles.append(TileBox(entry["name"], int(entry.get("bricklink_id") or 0), center, box, read))
    if [t.name for t in tiles] != [t.name for t in TILES]:
        return None
    reference = [readingFromDict(r) for r in raw.get("reference") or []]
    if len(reference) != len(TILES) or any(r is None for r in reference):
        return None
    return Detection(
        frame=(int(frame[0]), int(frame[1])),
        tiles=tuple(tiles),
        reference=tuple(reference),  # type: ignore[arg-type]
        settings=settingsFromDict(raw.get("settings")),
        found_at=float(raw.get("found_at") or 0.0),
        frames_used=int(raw.get("frames_used") or 0),
        notes=tuple(str(n) for n in raw.get("notes") or []),
    )
