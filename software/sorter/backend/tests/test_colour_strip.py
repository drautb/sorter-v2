from __future__ import annotations

import math
import os

import cv2
import numpy as np
import pytest

from colour_strip import store
from colour_strip.finder import checks, deltaE, find, readTiles, srgbToLab, tileFlags
from colour_strip.model import (
    TILES,
    Settings,
    detectionFromDict,
    detectionToDict,
    settingsFromDict,
)
from color_rank import hex_to_lab

W, H = 1920, 1080
# How each tile might look on the camera (sRGB), a little warm.
LOOK = {
    "Red": (178, 32, 28),
    "Yellow": (232, 186, 40),
    "Green": (34, 112, 62),
    "Blue": (24, 72, 168),
    "White": (232, 230, 222),
    "Light Bluish Gray": (162, 164, 162),
    "Dark Bluish Gray": (98, 100, 100),
    "Black": (30, 30, 32),
}
WALL = (128, 130, 132)
SIDE = 56.0
PITCH = 62.0


def stripCenters(reverse: bool = False) -> list[tuple[float, float, float]]:
    """Tile centres and the strip's direction there, on an arc around a centre
    below the frame, as C4's wall curves."""
    cx, cy, radius = W / 2, 2400.0, 1800.0
    step = PITCH / radius
    out = []
    for i in range(len(TILES)):
        k = (i - 3.5) * step * (-1 if reverse else 1)
        angle = -math.pi / 2 + k
        x, y = cx + radius * math.cos(angle), cy + radius * math.sin(angle)
        out.append((x, y, angle + math.pi / 2))
    return out


def drawTile(img: np.ndarray, x: float, y: float, direction: float, rgb: tuple[int, int, int]) -> None:
    rect = ((x, y), (SIDE, SIDE * 0.85), math.degrees(direction))
    pts = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillConvexPoly(img, pts, tuple(int(c) for c in rgb[::-1]))


def frame(
    *,
    reverse: bool = False,
    skip: tuple[str, ...] = (),
    studs: tuple[str, ...] = (),
    looks: dict | None = None,
    seed: int = 0,
    extra: list[tuple[float, float, tuple[int, int, int]]] = (),
) -> np.ndarray:
    looks = {**LOOK, **(looks or {})}
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = WALL[::-1]
    # The rotor: a darker disc in the middle of the view.
    cv2.circle(img, (W // 2, H // 2 - 100), 380, (70, 72, 74), -1)
    for tile, (x, y, d) in zip(TILES, stripCenters(reverse)):
        if tile.name in studs:
            # A tile missing from its stud: the bare stud, lit from one side.
            cv2.circle(img, (int(x), int(y)), int(SIDE * 0.3), (150, 150, 150), -1)
            cv2.circle(img, (int(x - 6), int(y - 6)), int(SIDE * 0.12), (235, 235, 235), -1)
            cv2.circle(img, (int(x), int(y)), int(SIDE * 0.3), (40, 40, 40), 3)
        elif tile.name not in skip:
            drawTile(img, x, y, d, looks[tile.name])
    for x, y, rgb in extra:
        cv2.circle(img, (int(x), int(y)), 30, tuple(int(c) for c in rgb[::-1]), -1)
    noise = rng.normal(0, 2.0, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def assertFound(result, reverse: bool = False) -> None:
    assert result.detection is not None, result.problems
    truth = stripCenters(reverse)
    for tile, box, (x, y, _d) in zip(TILES, result.detection.tiles, truth):
        assert box.name == tile.name
        assert math.dist(box.center, (x, y)) < SIDE * 0.25, (tile.name, box.center, (x, y))


def test_finds_the_strip_in_order() -> None:
    result = find([frame()], Settings())
    assertFound(result)
    ref = {r.name: r for r in result.detection.reference}
    for name, rgb in LOOK.items():
        assert deltaE(ref[name].lab, srgbToLab(np.array(rgb, float))) < 3.0, name


def test_finds_the_strip_either_way_round() -> None:
    assertFound(find([frame(reverse=True)], Settings()), reverse=True)


def test_finds_it_at_full_resolution() -> None:
    big = cv2.resize(frame(), (3840, 2160), interpolation=cv2.INTER_LINEAR)
    result = find([big], Settings())
    assert result.detection is not None, result.problems
    assert result.detection.frame == (3840, 2160)
    for box, (x, y, _d) in zip(result.detection.tiles, stripCenters()):
        assert math.dist(box.center, (2 * x, 2 * y)) < SIDE * 0.5


def test_a_loose_piece_is_not_the_strip() -> None:
    pieces = [(700, 380, LOOK["Red"]), (900, 450, LOOK["Blue"]), (1200, 400, LOOK["Yellow"]), (1000, 300, LOOK["Green"])]
    assertFound(find([frame(extra=pieces)], Settings()))


def test_a_piece_over_a_tile_in_one_frame_averages_out() -> None:
    x, y, _d = stripCenters()[2]
    frames = [frame(seed=i) for i in range(4)] + [frame(seed=9, extra=[(x, y, (200, 120, 40))])]
    assertFound(find(frames, Settings()))


def test_a_missing_coloured_tile_is_named() -> None:
    result = find([frame(skip=("Yellow",))], Settings())
    assert result.detection is None
    assert "No Yellow tile found" in result.problems[0]


def test_greys_out_of_order_fail_the_search() -> None:
    swapped = {"Light Bluish Gray": LOOK["Dark Bluish Gray"], "Dark Bluish Gray": LOOK["Light Bluish Gray"]}
    result = find([frame(looks=swapped)], Settings())
    assert result.detection is None
    assert "did not read lighter" in result.problems[0]


def test_a_grey_missing_from_its_stud_fails_the_search() -> None:
    result = find([frame(studs=("Dark Bluish Gray",))], Settings())
    assert result.detection is None
    assert "Dark Bluish Gray" in result.problems[0]


def test_tile_sizes_outside_the_range_find_nothing() -> None:
    result = find([frame()], Settings(tile_min_pct=8.0, tile_max_pct=12.0))
    assert result.detection is None
    assert result.candidates["Red"] == 0


def test_checks_flag_a_saturated_white_and_a_blocked_tile() -> None:
    result = find([frame()], Settings())
    detection = result.detection
    assert detection is not None
    assert all(c.ok for c in checks(list(detection.reference), detection.settings))

    live = frame(looks={"White": (255, 255, 255)}, seed=3)
    x, y, _d = stripCenters()[0]
    cv2.circle(live, (int(x), int(y)), 40, (200, 200, 200), -1)  # a grey piece over Red
    readings = readTiles(live, detection.tiles)
    assert "saturated" in tileFlags(readings[4], detection.settings)
    assert "blocked" in tileFlags(readings[0], detection.settings, detection.reference[0])
    by_key = {c.key: c for c in checks(readings, detection.settings, list(detection.reference))}
    assert not by_key["saturated"].ok and "White" in by_key["saturated"].message
    assert not by_key["blocked"].ok and "Red" in by_key["blocked"].message


def test_lab_matches_color_rank() -> None:
    for hex_ in ("FE8A18", "05131D", "FFFFFF", "A0A5A9"):
        rgb = np.array([int(hex_[i : i + 2], 16) for i in (0, 2, 4)], float)
        assert np.allclose(srgbToLab(rgb), hex_to_lab(hex_), atol=1e-6)


def test_settings_are_clamped_and_ordered() -> None:
    s = settingsFromDict({"min_chroma": 999, "tile_min_pct": 5, "tile_max_pct": 2, "frames": 3.6, "bogus": 1, "read_pct": True})
    assert s.min_chroma == 60.0
    assert (s.tile_min_pct, s.tile_max_pct) == (2.0, 5.0)
    assert s.frames == 4
    assert s.read_pct == Settings().read_pct


def test_detection_round_trips_and_a_partial_one_is_refused() -> None:
    detection = find([frame()], Settings()).detection
    raw = detectionToDict(detection)
    again = detectionFromDict(raw)
    assert again is not None and [t.name for t in again.tiles] == [t.name for t in TILES]
    assert detectionFromDict({**raw, "tiles": raw["tiles"][:7]}) is None


def test_store_keeps_settings_and_the_last_good_detection(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_STATE_DB_PATH", str(tmp_path / "local_state.sqlite"))
    assert store.loadDetection() is None
    assert store.loadSettings() == Settings()
    detection = find([frame()], Settings()).detection
    store.saveDetection(detection)
    store.saveSettings({"min_chroma": 25})
    assert store.loadSettings().min_chroma == 25
    kept = store.loadDetection()
    assert kept is not None
    for a, b in zip(kept.tiles, detection.tiles):
        assert a.name == b.name and math.dist(a.center, b.center) < 0.01


class _Frame:
    def __init__(self, raw: np.ndarray, ts: float) -> None:
        self.raw, self.timestamp = raw, ts


class _Thread:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = [_Frame(f, float(i)) for i, f in enumerate(frames)]

    def drain_ring_buffer(self, n: int) -> list[_Frame]:
        return self.frames[-n:]

    @property
    def latest_frame(self) -> _Frame:
        return self.frames[-1]


class _Cameras:
    def __init__(self, thread: _Thread) -> None:
        self.thread = thread

    def get_capture_thread_for_role(self, role: str) -> _Thread | None:
        return self.thread if role == "carousel" else None


def test_the_api_detects_keeps_and_reads_live(tmp_path, monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server import shared_state
    from server.routers.colour_strip import router

    monkeypatch.setenv("LOCAL_STATE_DB_PATH", str(tmp_path / "local_state.sqlite"))
    thread = _Thread([frame(seed=i) for i in range(30)])
    monkeypatch.setattr(shared_state, "camera_service", _Cameras(thread), raising=False)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    assert client.get("/api/colour-strip").json()["detection"] is None
    assert client.get("/api/colour-strip/live").json() == {"detection": False}

    found = client.post("/api/colour-strip/detect").json()
    assert found["ok"], found["problems"]
    assert [t["name"] for t in found["detection"]["tiles"]] == [t.name for t in TILES]
    assert all(c["ok"] for c in found["detection"]["checks"])

    live = client.get("/api/colour-strip/live").json()
    assert [t["flags"] for t in live["tiles"]] == [[] for _ in TILES]

    # A failed search keeps the strip found before it.
    thread.frames = [_Frame(frame(skip=("Blue",)), 99.0)]
    again = client.post("/api/colour-strip/detect").json()
    assert not again["ok"] and "Blue" in again["problems"][0]
    assert again["detection"] is not None

    assert client.put("/api/colour-strip/settings", json={"min_chroma": 30}).json()["settings"]["min_chroma"] == 30


def test_red_is_placed_on_its_face_when_its_side_shows() -> None:
    # Red ends the strip, so the camera sees its side too: a darker red face
    # beside it that pulls the red patch's middle off the tile.
    img = frame()
    x, y, d = stripCenters()[0]
    back = (-math.cos(d), -math.sin(d))
    drawTile(img, x + back[0] * SIDE * 0.6, y + back[1] * SIDE * 0.6, d, (110, 10, 12))
    drawTile(img, x, y, d, LOOK["Red"])
    result = find([img], Settings())
    assertFound(result)


def test_a_brighter_picture_keeps_black_even() -> None:
    # Brightness spread, not CIELAB L: L would call a noisy black uneven.
    looks = {name: tuple(min(255, int(c * 1.2)) for c in rgb) for name, rgb in LOOK.items()}
    result = find([frame(looks=looks)], Settings())
    assertFound(result)
    assert result.detection.reference[-1].spread < Settings().max_unevenness


def test_clipped_greys_are_called_saturated() -> None:
    clipped = {"White": (255, 255, 255), "Light Bluish Gray": (255, 255, 255)}
    result = find([frame(looks=clipped)], Settings())
    assert result.detection is None
    assert "saturated" in result.problems[0]


@pytest.mark.skipif(not os.environ.get("SORTER_TEST_STRIP_FRAME"), reason="set SORTER_TEST_STRIP_FRAME to a C4 frame")
def test_a_real_frame() -> None:
    # A classification-camera frame with the strip in view, from a machine.
    # Not committed (no binaries in the repo): point the variable at one.
    img = cv2.imread(os.environ["SORTER_TEST_STRIP_FRAME"])
    assert img is not None
    result = find([img], Settings())
    assert result.detection is not None, result.problems
    lightness = [r.lab[0] for r in result.detection.reference[4:]]
    assert lightness == sorted(lightness, reverse=True)
