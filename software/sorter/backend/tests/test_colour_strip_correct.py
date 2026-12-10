from __future__ import annotations

import math

import numpy as np
import pytest

import db
import piece_records
from colour_strip import correct, readings, recorder, store
from colour_strip.finder import find, srgbToLab
from colour_strip.model import TILES, Reading, Settings
from test_colour_strip import LOOK, frame
from test_colour_strip_recorder import Clock, _photo, _withPiece

PALETTE = [
    {"id": 1, "name": "White", "rgb": "FFFFFF", "is_trans": False},
    {"id": 2, "name": "Tan", "rgb": "E4CD9E", "is_trans": False},
    {"id": 3, "name": "Yellow", "rgb": "F2CD37", "is_trans": False},
    {"id": 4, "name": "Orange", "rgb": "FE8A18", "is_trans": False},
    {"id": 5, "name": "Red", "rgb": "C91A09", "is_trans": False},
    {"id": 6, "name": "Green", "rgb": "237841", "is_trans": False},
    {"id": 7, "name": "Blue", "rgb": "0055BF", "is_trans": False},
    {"id": 11, "name": "Black", "rgb": "212121", "is_trans": False},
    {"id": 34, "name": "Lime", "rgb": "BBE90B", "is_trans": False},
    {"id": 59, "name": "Dark Red", "rgb": "720E0F", "is_trans": False},
    {"id": 85, "name": "Dark Bluish Gray", "rgb": "6C6E68", "is_trans": False},
    {"id": 86, "name": "Light Bluish Gray", "rgb": "A0A5A9", "is_trans": False},
    {"id": 88, "name": "Reddish Brown", "rgb": "582A12", "is_trans": False},
    {"id": 156, "name": "Medium Azure", "rgb": "36AEBF", "is_trans": False},
    {"id": 12, "name": "Trans-Clear", "rgb": "FCFCFC", "is_trans": True},
    {"id": 115, "name": "Pearl Gold", "rgb": "AA7F2E", "is_trans": False},
]
SOLID = correct.solidPalette(PALETTE)

# A camera's look: warm light (a gain per channel), its own tone curve (a
# power per channel), a raised black.
GAIN = np.array([0.95, 0.80, 0.62])
POWER = np.array([0.85, 0.9, 0.8])
BLACK = np.array([0.010, 0.012, 0.015])


def seen(hex_: str) -> tuple[float, float, float]:
    linear = correct.toLinear(correct.hexRgb(hex_))
    return tuple(float(v) for v in correct.toSrgb(BLACK + (1 - BLACK) * (GAIN * linear) ** POWER))


def reading(name: str, rgb) -> Reading:
    lab = srgbToLab(np.array(rgb))
    return Reading(name=name, rgb=tuple(rgb), lab=tuple(float(v) for v in lab), spread=1.0, saturated=0.0, pixels=500)


def tileReadings() -> list[Reading]:
    return [reading(t.name, seen(correct.TILE_RGB[t.bricklink_id])) for t in TILES]


def test_the_correction_undoes_a_cast_and_finds_the_colour() -> None:
    targets = correct.tileTargets(SOLID)
    correction, why = correct.fit(tileReadings(), [[] for _ in TILES], targets)
    assert correction is not None, why
    assert correction.kind == "curve" and len(correction.tiles) == 4
    # The greys land on their colours; the coloured tiles are its check.
    for t in TILES[4:]:
        got = correction.apply(seen(correct.TILE_RGB[t.bricklink_id]))
        assert math.dist(srgbToLab(got), srgbToLab(correct.hexRgb(correct.TILE_RGB[t.bricklink_id]))) < 0.5
    assert correction.error < 6.0
    for hex_, expected in (("FE8A18", 4), ("E4CD9E", 2), ("582A12", 88), ("36AEBF", 156), ("BBE90B", 34)):
        made = correct.guess(seen(hex_), correction, SOLID)
        assert made.top[0]["id"] == expected, (hex_, made.top)
        truth = srgbToLab(correct.hexRgb(hex_))
        # Far closer than the colour as the camera saw it.
        assert math.dist(made.lab, truth) < 0.5 * math.dist(srgbToLab(np.array(seen(hex_))), truth)


def test_dark_pieces_stay_dark_and_neutral() -> None:
    # What the 3 x 4 mix got wrong on a real machine: a black piece turned
    # brown, a dark grey purple.
    correction, _ = correct.fit(tileReadings(), [[] for _ in TILES], correct.tileTargets(SOLID))
    for hex_, expected in (("212121", 11), ("6C6E68", 85), ("A0A5A9", 86)):
        made = correct.guess(seen(hex_), correction, SOLID)
        assert made.top[0]["id"] == expected
        assert math.hypot(made.lab[1], made.lab[2]) < 5.0


def test_without_white_the_curve_carries_on_past_the_lightest_grey() -> None:
    flags = [[] for _ in TILES]
    flags[4] = ["saturated"]
    correction, _ = correct.fit(tileReadings(), flags, correct.tileTargets(SOLID))
    assert "White" not in correction.tiles
    assert correct.guess(seen("FFFFFF"), correction, SOLID).top[0]["id"] == 1


def test_unusable_tiles_are_left_out_and_too_few_give_no_correction() -> None:
    tiles = tileReadings()
    flags = [[] for _ in TILES]
    flags[4] = ["saturated"]
    tiles[0] = reading("Red", (40, 200, 40))  # a piece over Red...
    flags[0] = ["blocked"]  # ...flagged, so it cannot bend the fit
    flags[6] = ["blocked"]
    tiles[6] = reading("Dark Bluish Gray", (200, 40, 40))
    correction, _ = correct.fit(tiles, flags, correct.tileTargets(SOLID))
    assert correction is not None and correction.tiles == ("Light Bluish Gray", "Black")
    # Red's reading is a piece, not Red: it is left out of the check too.
    assert correction.error < 6.0
    assert correct.guess(seen("6C6E68"), correction, SOLID).top[0]["id"] == 85

    none, why = correct.fit(tiles, [[]] * 4 + [["uneven"]] * 3 + [[]], correct.tileTargets(SOLID))
    assert none is None and "Only 1 grey" in why


def test_only_solid_colours_are_guessed() -> None:
    ids = {c["id"] for c in SOLID}
    assert 12 not in ids and 115 not in ids and 4 in ids


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_STATE_DB_PATH", str(tmp_path / "local_state.sqlite"))
    monkeypatch.setattr(correct, "_palette", None)
    clock = Clock()
    rec = recorder.Recorder(frames=lambda n: [frame()], clock=clock, start_worker=False)
    store.saveDetection(find([frame()], Settings()).detection)
    yield rec
    rec.close()


def _savePalette() -> None:
    from hive_metadata_cache import put_cached_palette

    put_cached_palette(PALETTE)


def test_photos_get_a_guess_and_the_piece_one_over_them(machine) -> None:
    _savePalette()
    img = _withPiece()
    for seq in range(3):
        machine.capture(piece_uuid="p1", seq=seq, frame=img, crop=_photo(img), frame_ts=1.0)
    machine.processPending()
    rows = list(readings.iterExport())
    assert len(rows) == 3
    for row in rows:
        assert (row["fit_tiles"], row["fit_kind"]) == (4, "curve") and row["fit_error"] is not None
        assert row["guess_id"] == 5 and row["guess_note"] is None
        assert row["guess_top"][0]["name"] == "Red"
        assert (row["piece_guess_id"], row["piece_guess_photos"]) == (5, 3)

    with db.connect(piece_records._createTables) as conn:
        conn.execute("INSERT INTO piece_records (uuid, color_id, color_corrected_id) VALUES ('p1', '5', '5')")
        conn.commit()
    assert readings.agreement() == {"guessed": 1, "compared": 1, "agree": 1, "corrected": 1, "agree_corrected": 1}
    assert machine.status()["agreement"]["agree"] == 1


def test_no_saved_palette_means_no_guess_and_says_why(machine) -> None:
    img = _withPiece()
    machine.capture(piece_uuid="p1", seq=0, frame=img, crop=_photo(img), frame_ts=1.0)
    machine.processPending()
    row = next(readings.iterExport())
    assert row["guess_id"] is None and "palette" in row["guess_note"]
    assert machine.status()["palette"] == 0


def test_a_strip_mostly_covered_gives_no_guess(machine) -> None:
    _savePalette()
    covered = {t.name: (200, 40, 200) for t in TILES[:7]}
    img = frame(extra=[(700, 380, LOOK["Red"])], looks=covered)
    machine.capture(piece_uuid="p1", seq=0, frame=img, crop=_photo(img), frame_ts=1.0)
    machine.processPending()
    row = next(readings.iterExport())
    assert row["guess_id"] is None and row["fit_tiles"] == 0 and "grey tiles read cleanly" in row["guess_note"]
    assert readings.agreement()["guessed"] == 0


def test_the_csv_carries_the_guess(machine) -> None:
    import csv
    import io

    _savePalette()
    img = _withPiece()
    machine.capture(piece_uuid="p1", seq=0, frame=img, crop=_photo(img), frame_ts=1.0)
    machine.processPending()
    table = list(csv.reader(io.StringIO("".join(readings.csvLines(readings.iterExport())))))
    row = dict(zip(table[0], table[1]))
    assert row["guess_name"] == "Red" and row["piece_guess_id"] == "5" and row["fit_tiles"] == "4"


def _twoRedPieces(machine) -> None:
    _savePalette()
    img = _withPiece()
    for uuid in ("p1", "p2", "p3"):
        machine.capture(piece_uuid=uuid, seq=0, frame=img, crop=_photo(img), frame_ts=1.0)
    machine.processPending()
    with db.connect(piece_records._createTables) as conn:
        conn.execute("INSERT INTO piece_records (uuid, color_id) VALUES ('p1', '5')")
        conn.execute("INSERT INTO piece_records (uuid, color_id) VALUES ('p2', '59')")
        conn.execute("INSERT INTO piece_records (uuid, color_id) VALUES ('p4', '5')")  # never read by the strip
        conn.commit()


def _listed(strip: str) -> set[str]:
    return {p["uuid"] for p in piece_records.listPieces(None, strip=strip)["items"]}


def test_the_records_list_filters_by_the_strip(machine) -> None:
    _twoRedPieces(machine)
    assert _listed("agrees") == {"p1"}
    assert _listed("disagrees") == {"p2"}
    assert _listed("guessed") == {"p1", "p2"}
    by_uuid = {p["uuid"]: p for p in piece_records.listPieces(None)["items"]}
    assert (by_uuid["p2"]["strip_guess_id"], by_uuid["p2"]["strip_guess_name"]) == (5, "Red")
    assert by_uuid["p4"]["strip_guess_id"] is None

    # A person's correction is the piece's colour.
    with db.connect(piece_records._createTables) as conn:
        conn.execute("UPDATE piece_records SET color_corrected_id = '5' WHERE uuid = 'p2'")
        conn.commit()
    assert _listed("agrees") == {"p1", "p2"} and _listed("disagrees") == set()


def test_a_pieces_page_shows_what_the_strip_made_of_it(machine, monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server import shared_state
    from server.routers.pieces import router

    _twoRedPieces(machine)
    monkeypatch.setattr(shared_state, "gc_ref", None, raising=False)
    client = TestClient(FastAPI())
    client.app.include_router(router)

    strip = client.get("/api/pieces/p2").json()["colour_strip"]
    assert strip["guess"]["top"][0]["name"] == "Red" and strip["guess"]["photos"] == 1
    photo = strip["photos"][0]
    assert photo["seq"] == 0 and photo["fit"]["kind"] == "curve" and photo["note"] is None
    assert photo["seen"] is not None and photo["corrected"] is not None
    assert client.get("/api/pieces/p4").json()["colour_strip"] is None

    listed = client.get("/api/pieces", params={"strip": "disagrees"}).json()["items"]
    assert [p["uuid"] for p in listed] == ["p2"] and listed[0]["strip_guess_name"] == "Red"
    assert client.get("/api/pieces", params={"strip": "bogus"}).status_code == 400


def test_stored_readings_are_guessed_again_once_per_method(machine, monkeypatch) -> None:
    img = _withPiece()
    for seq in range(2):
        machine.capture(piece_uuid="p1", seq=seq, frame=img, crop=_photo(img), frame_ts=1.0)
    machine.processPending()
    assert machine.rescoreIfNeeded() == 0  # no palette yet: nothing to guess with, try again later
    assert all(r["guess_id"] is None for r in readings.iterExport())

    _savePalette()
    monkeypatch.setattr(correct, "_palette", None)
    assert machine.rescoreIfNeeded() == 2
    rows = list(readings.iterExport())
    assert all(r["guess_id"] == 5 and r["fit_kind"] == "curve" and r["guess_note"] is None for r in rows)
    assert (rows[0]["piece_guess_id"], rows[0]["piece_guess_photos"]) == (5, 2)
    assert store.scoredWith() == correct.METHOD
    assert machine.rescoreIfNeeded() == 0  # done for this method

    monkeypatch.setattr(correct, "METHOD", "next")
    assert machine.rescoreIfNeeded() == 2
