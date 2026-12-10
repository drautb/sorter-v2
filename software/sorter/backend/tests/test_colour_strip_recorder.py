from __future__ import annotations

import csv
import io
import json

import cv2
import numpy as np
import pytest

import db
import piece_records
from colour_strip import readings, recorder, store
from colour_strip.finder import find
from colour_strip.model import TILES, Settings
from test_colour_strip import LOOK, _Cameras, _Frame, _Thread, frame

# Every tile painted far from its colour: the strip is not where it was.
COVERED = {t.name: (200, 40, 200) for t in TILES}
PIECE_AT = (700, 380)


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_STATE_DB_PATH", str(tmp_path / "local_state.sqlite"))
    monkeypatch.setattr(store.time, "time", lambda: clock.t)
    clock = Clock()
    pictures = {"frames": [frame()]}
    rec = recorder.Recorder(frames=lambda n: pictures["frames"], clock=clock, start_worker=False)
    yield rec, clock, pictures
    rec.close()


def _photo(img: np.ndarray) -> np.ndarray:
    x, y = PIECE_AT
    return img[y - 60 : y + 60, x - 60 : x + 60]


def _withPiece(**kw) -> np.ndarray:
    return frame(extra=[(*PIECE_AT, LOOK["Red"])], **kw)


def _capture(rec, img: np.ndarray, uuid: str = "p1", seq: int = 0) -> None:
    rec.capture(piece_uuid=uuid, seq=seq, frame=img, crop=_photo(img), frame_ts=1.0)
    rec.processPending()


def _found() -> None:
    store.saveDetection(find([frame()], Settings()).detection)


def test_a_photo_is_recorded_with_the_strip_and_the_piece(machine) -> None:
    rec, _clock, _p = machine
    _found()
    _capture(rec, _withPiece())
    rows = list(readings.iterExport())
    assert len(rows) == 1
    row = rows[0]
    assert (row["piece_uuid"], row["seq"], row["bad_tiles"]) == ("p1", 0, 0)
    assert [t["name"] for t in row["tiles"]] == [t.name for t in TILES]
    assert all(t["flags"] == [] for t in row["tiles"])
    assert abs(row["piece_r"] - LOOK["Red"][0]) < 6 and abs(row["piece_b"] - LOOK["Red"][2]) < 6
    assert 0.1 < row["piece_share"] < 0.9


def test_nothing_is_recorded_without_a_strip_or_when_switched_off(machine) -> None:
    rec, _clock, _p = machine
    _capture(rec, _withPiece())
    assert readings.count() == 0
    _found()
    store.setRecording(False)
    _capture(rec, _withPiece())
    assert readings.count() == 0
    assert rec.status()["enabled"] is False
    store.setRecording(True)
    _capture(rec, _withPiece())
    assert readings.count() == 1


def test_capture_never_raises(machine) -> None:
    rec, _clock, _p = machine
    _found()
    rec.capture(piece_uuid="p", seq=0, frame=np.zeros((5, 5)), crop="not an image", frame_ts=None)
    rec.processPending()
    assert readings.count() == 0


def test_a_full_queue_drops(machine) -> None:
    rec, _clock, _p = machine
    _found()
    img = _withPiece()
    for i in range(recorder.QUEUE_SIZE + 3):
        rec.capture(piece_uuid="p", seq=i, frame=img, crop=_photo(img), frame_ts=1.0)
    assert rec.dropped == 3


def test_a_new_picture_size_searches_again(machine) -> None:
    rec, _clock, pictures = machine
    _found()
    big = cv2.resize(frame(), (3840, 2160), interpolation=cv2.INTER_LINEAR)
    pictures["frames"] = [big]
    _capture(rec, cv2.resize(_withPiece(), (3840, 2160)))
    assert store.loadDetection().frame == (3840, 2160)
    entry = store.searches()[0]
    assert entry["ok"] and "3840 x 2160" in entry["trigger"]
    assert readings.count() == 0  # that photo was taken at the old size


def _offPhotos(rec, clock, n: int, step: float = 2.0) -> None:
    for i in range(n):
        clock.t += step
        _capture(rec, _withPiece(looks=COVERED), seq=i)


def test_a_strip_that_reads_off_is_searched_for_with_a_growing_wait(machine) -> None:
    rec, clock, pictures = machine
    _found()
    pictures["frames"] = [frame(skip=("Blue",))]

    _offPhotos(rec, clock, recorder.WINDOW - 1)
    assert store.searches() == []  # not yet a full window
    _offPhotos(rec, clock, 1)
    assert len(store.searches()) == 1 and not store.searches()[0]["ok"]
    assert rec.failures() == 1 and rec.nextTryAt() == pytest.approx(clock.t + 60)

    # Within the wait, a window of off photos does not search.
    _offPhotos(rec, clock, recorder.WINDOW, step=1.0)
    assert len(store.searches()) == 1

    for expected_wait in (120, 240):
        clock.t = rec.nextTryAt()
        _offPhotos(rec, clock, recorder.WINDOW)
        assert rec.nextTryAt() == pytest.approx(store.searches()[0]["at"] + expected_wait)

    status = rec.status()
    assert status["failures"] == 3
    assert "Blue" in status["warning"]["problem"]
    assert store.loadDetection() is not None  # the strip found before is kept

    # A search that finds it ends the run and the warning.
    pictures["frames"] = [frame()]
    rec.search("manual")
    assert rec.failures() == 0 and rec.status()["warning"] is None


def test_off_photos_need_a_while_before_a_search(machine) -> None:
    rec, clock, pictures = machine
    _found()
    _offPhotos(rec, clock, recorder.WINDOW * 2, step=0.5)  # 20 photos span under 30 s
    assert store.searches() == []


def test_the_cooldown_doubles_up_to_half_an_hour() -> None:
    assert [recorder.cooldown(n) for n in range(7)] == [0, 60, 120, 240, 480, 960, 1800]


def test_the_export_joins_what_the_machine_chose(machine) -> None:
    rec, _clock, _p = machine
    _found()
    _capture(rec, _withPiece(), uuid="p1")
    _capture(rec, _withPiece(), uuid="p2")
    with db.connect(piece_records._createTables) as conn:
        conn.execute("INSERT INTO piece_records (uuid, color_id, color_name) VALUES ('p1', '5', 'Red')")
        conn.execute(
            "INSERT INTO piece_prediction_requests (piece_uuid, source, request, provider, created_at) "
            "VALUES ('p1', 'live', 'combined', 'brickognize', 1)"
        )
        conn.execute(
            "INSERT INTO piece_predictions (request_id, piece_uuid, kind, rank, value_id, value_name, score, created_at) "
            "VALUES (last_insert_rowid(), 'p1', 'color', 0, '5', 'Red', 0.9, 1)"
        )
        conn.commit()
    rows = {r["piece_uuid"]: r for r in readings.iterExport()}
    assert rows["p1"]["color_id"] == "5"
    assert rows["p1"]["brickognize_color"] == {"id": "5", "name": "Red", "score": 0.9}
    assert rows["p2"]["color_id"] is None and rows["p2"]["hosted_color"] is None

    table = list(csv.reader(io.StringIO("".join(readings.csvLines(readings.iterExport())))))
    header = table[0]
    assert len(table) == 3 and all(len(r) == len(header) for r in table)
    first = dict(zip(header, table[1]))
    assert first["brickognize_color_id"] == "5" and first["red_flags"] == ""
    assert float(first["black_l"]) < 20


def test_readings_of_pieces_never_recorded_are_pruned(machine) -> None:
    import storage_maintenance

    rec, clock, _p = machine
    _found()
    _capture(rec, _withPiece(), uuid="kept")
    _capture(rec, _withPiece(), uuid="orphan")
    with db.connect(piece_records._createTables) as conn:
        conn.execute("INSERT INTO piece_records (uuid) VALUES ('kept')")
        conn.commit()
    storage_maintenance.pruneUnrecorded(clock.t + 1, None)
    assert [r["piece_uuid"] for r in readings.iterExport()] == ["kept"]


def test_the_api_switches_recording_and_exports(tmp_path, monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server import shared_state
    from server.routers.colour_strip import router

    monkeypatch.setenv("LOCAL_STATE_DB_PATH", str(tmp_path / "local_state.sqlite"))
    monkeypatch.setattr(recorder, "_recorder", None)
    thread = _Thread([frame(seed=i) for i in range(30)])
    monkeypatch.setattr(shared_state, "camera_service", _Cameras(thread), raising=False)
    client = TestClient(FastAPI())
    client.app.include_router(router)

    found = client.post("/api/colour-strip/detect").json()
    assert found["ok"] and found["recording"]["recording"] is True
    assert found["recording"]["searches"][0]["trigger"] == "manual"

    rec = recorder.get()
    rec._start_worker = False
    img = _withPiece()
    rec.capture(piece_uuid="p1", seq=0, frame=img, crop=_photo(img), frame_ts=1.0)
    rec.processPending()

    assert client.get("/api/colour-strip/recording").json()["readings"] == 1
    off = client.put("/api/colour-strip/recording", json={"enabled": False}).json()
    assert off["enabled"] is False and off["recording"] is False
    assert client.put("/api/colour-strip/recording", json={"enabled": "no"}).status_code == 400

    text = client.get("/api/colour-strip/readings.csv").text
    assert text.splitlines()[0].startswith("id,piece_uuid,seq")
    assert len(text.splitlines()) == 2
    lines = client.get("/api/colour-strip/readings.jsonl").text.splitlines()
    assert json.loads(lines[0])["piece_uuid"] == "p1"

    thread.frames = [_Frame(frame(skip=("Blue",)), 99.0)]
    failed = client.post("/api/colour-strip/detect").json()
    assert not failed["ok"] and failed["recording"]["failures"] == 1
    rec.close()
