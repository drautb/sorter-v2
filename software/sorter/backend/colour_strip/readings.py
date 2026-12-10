"""The strip's readings beside each piece photo: how the eight tiles and the
piece read in the frame the photo was cut from, one row per photo, with the
piece's colour corrected by that frame's tiles and the solid colours nearest
it (colour_strip.correct). colour_strip_guesses holds each piece's guess over
all its photos: the median of their corrected colours, matched again.

Both tables live with the piece tables (created by piece_records' schema) and
go with their piece when retention removes it. Nothing here is sent to Hive;
the readings are exported from the settings page.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import db
import numpy as np

from .model import TILES, Reading, readingToDict

TABLE = "colour_strip_readings"
GUESSES = "colour_strip_guesses"
# Short names for the export's column headings.
SHORT = {
    "Red": "red", "Yellow": "yellow", "Green": "green", "Blue": "blue", "White": "white",
    "Light Bluish Gray": "lbg", "Dark Bluish Gray": "dbg", "Black": "black",
}


def createTables(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "piece_uuid TEXT NOT NULL, "
        # The photo's index in the piece's recognition images (piece_images.seq).
        "seq INTEGER NOT NULL, "
        "created_at REAL NOT NULL, "
        "frame_ts REAL, "
        # Which detection the tiles were read at (its found_at).
        "found_at REAL, "
        # JSON list, in strip order: each tile's reading (or null) and flags.
        "tiles TEXT NOT NULL, "
        # Tiles missing or blocked: many means the strip was not seen.
        "bad_tiles INTEGER NOT NULL, "
        "piece_r REAL, piece_g REAL, piece_b REAL, "
        "piece_l REAL, piece_a REAL, piece_lab_b REAL, "
        "piece_spread REAL, piece_saturated REAL, "
        # Pixels told from the background, and their share of the crop.
        "piece_pixels INTEGER NOT NULL DEFAULT 0, "
        "piece_share REAL NOT NULL DEFAULT 0, "
        "UNIQUE(piece_uuid, seq)"
        ")"
    )
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_uuid ON {TABLE}(piece_uuid)")
    db.add_columns(conn, TABLE, {
        # The correction: how many tiles it was fitted to, and how far the
        # coloured tiles still were from their colours (mean delta E) once corrected.
        "fit_tiles": "INTEGER NOT NULL DEFAULT 0",
        # "curve" (per channel, through the greys); readings recorded
        # before it say "mix" (3 x 4) or "gain".
        "fit_kind": "TEXT",
        "fit_error": "REAL",
        "corrected_r": "REAL", "corrected_g": "REAL", "corrected_b": "REAL",
        "guess_id": "INTEGER", "guess_name": "TEXT", "guess_distance": "REAL",
        # JSON: the nearest few, nearest first.
        "guess_top": "TEXT",
        # Why there is no guess, when there is none.
        "guess_note": "TEXT",
    })
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {GUESSES} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "piece_uuid TEXT NOT NULL UNIQUE, "
        "created_at REAL NOT NULL, "
        "updated_at REAL NOT NULL, "
        # Photos with a guess that went into it.
        "photos INTEGER NOT NULL, "
        "corrected_r REAL, corrected_g REAL, corrected_b REAL, "
        "guess_id INTEGER, guess_name TEXT, guess_distance REAL, guess_top TEXT"
        ")"
    )


def _connection():
    import piece_records

    return db.connect(piece_records._createTables)


@dataclass(frozen=True)
class Row:
    piece_uuid: str
    seq: int
    created_at: float
    frame_ts: Optional[float]
    found_at: float
    tiles: list[tuple[Optional[Reading], list[str]]]
    piece: Optional[Reading]
    piece_share: float
    correction: Any = None  # correct.Correction
    guess: Any = None  # correct.Guess
    note: Optional[str] = None


def _r(v: float) -> float:
    return round(float(v), 3)


def insert(row: Row) -> None:
    tiles = [
        {"name": t.name, "reading": readingToDict(r) if r is not None else None, "flags": flags}
        for t, (r, flags) in zip(TILES, row.tiles)
    ]
    bad = sum(1 for _r_, flags in row.tiles if "missing" in flags or "blocked" in flags)
    p, c, g = row.piece, row.correction, row.guess
    best = g.top[0] if g is not None and g.top else None
    extra = (
        len(c.tiles) if c is not None else 0,
        c.kind if c is not None else None,
        _r(c.error) if c is not None else None,
        *(g.rgb if g is not None else (None, None, None)),
        best["id"] if best else None, best["name"] if best else None, best["distance"] if best else None,
        json.dumps(g.top, separators=(",", ":")) if g is not None else None,
        row.note,
    )
    values = (
        row.piece_uuid, int(row.seq), float(row.created_at), row.frame_ts, float(row.found_at),
        json.dumps(tiles, separators=(",", ":")), bad,
        *((_r(p.rgb[0]), _r(p.rgb[1]), _r(p.rgb[2]), _r(p.lab[0]), _r(p.lab[1]), _r(p.lab[2]),
           _r(p.spread), _r(p.saturated)) if p is not None else (None,) * 8),
        p.pixels if p is not None else 0, _r(row.piece_share), *extra,
    )
    with _connection() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO {TABLE} (piece_uuid, seq, created_at, frame_ts, found_at, tiles, bad_tiles, "
            "piece_r, piece_g, piece_b, piece_l, piece_a, piece_lab_b, piece_spread, piece_saturated, "
            "piece_pixels, piece_share, fit_tiles, fit_kind, fit_error, corrected_r, corrected_g, corrected_b, "
            "guess_id, guess_name, guess_distance, guess_top, guess_note) "
            f"VALUES ({', '.join('?' for _ in values)})",
            values,
        )
        conn.commit()


def rescore(score: Callable[[list, Optional[Reading]], tuple[Any, Any, Optional[str]]], colours: list[dict[str, Any]],
            now: float, batch: int = 500) -> int:
    """Guess every stored reading again from its stored tiles and piece, with
    ``score`` (tiles as (reading, flags), the piece's reading) -> (correction,
    guess, note), then each piece's guess over its photos. Returns the rows
    guessed again."""
    from .model import readingFromDict

    done, after, pieces = 0, 0, set()
    while True:
        with _connection() as conn:
            rows = conn.execute(
                f"SELECT id, piece_uuid, tiles, piece_r, piece_g, piece_b, piece_l, piece_a, piece_lab_b, "
                f"piece_spread, piece_saturated, piece_pixels FROM {TABLE} WHERE id > ? ORDER BY id LIMIT ?",
                (after, batch),
            ).fetchall()
        if not rows:
            break
        updates = []
        for r in rows:
            tiles = [(readingFromDict(t.get("reading")), list(t.get("flags") or [])) for t in json.loads(r["tiles"])]
            piece = None
            if r["piece_r"] is not None:
                piece = Reading(
                    name="piece",
                    rgb=(r["piece_r"], r["piece_g"], r["piece_b"]),
                    lab=(r["piece_l"], r["piece_a"], r["piece_lab_b"]),
                    spread=r["piece_spread"] or 0.0,
                    saturated=r["piece_saturated"] or 0.0,
                    pixels=int(r["piece_pixels"] or 0),
                )
            c, g, note = score(tiles, piece)
            best = g.top[0] if g is not None and g.top else None
            updates.append((
                len(c.tiles) if c is not None else 0,
                c.kind if c is not None else None,
                _r(c.error) if c is not None and c.error is not None else None,
                *(g.rgb if g is not None else (None, None, None)),
                best["id"] if best else None, best["name"] if best else None, best["distance"] if best else None,
                json.dumps(g.top, separators=(",", ":")) if g is not None else None,
                note,
                int(r["id"]),
            ))
            pieces.add(str(r["piece_uuid"]))
        with _connection() as conn:
            conn.executemany(
                f"UPDATE {TABLE} SET fit_tiles = ?, fit_kind = ?, fit_error = ?, corrected_r = ?, corrected_g = ?, "
                "corrected_b = ?, guess_id = ?, guess_name = ?, guess_distance = ?, guess_top = ?, guess_note = ? "
                "WHERE id = ?",
                updates,
            )
            conn.commit()
        done += len(rows)
        after = int(rows[-1]["id"])
        if len(rows) < batch:
            break
    for uuid in pieces:
        with _connection() as conn:
            has = conn.execute(
                f"SELECT 1 FROM {TABLE} WHERE piece_uuid = ? AND corrected_r IS NOT NULL LIMIT 1", (uuid,)
            ).fetchone()
            if has is None:
                conn.execute(f"DELETE FROM {GUESSES} WHERE piece_uuid = ?", (uuid,))
                conn.commit()
        if has is not None:
            updatePiece(uuid, colours, now)
    return done


def updatePiece(piece_uuid: str, colours: list[dict[str, Any]], now: float) -> None:
    """The piece's guess over every photo of it with one: the median of their
    corrected colours, matched again."""
    from .correct import nearest

    with _connection() as conn:
        rows = conn.execute(
            f"SELECT corrected_r, corrected_g, corrected_b FROM {TABLE} "
            "WHERE piece_uuid = ? AND corrected_r IS NOT NULL",
            (piece_uuid,),
        ).fetchall()
        if not rows:
            return
        rgb = [float(v) for v in np.median(np.array([tuple(r) for r in rows], dtype=float), axis=0)]
        top = nearest(rgb, colours)
        best = top[0] if top else {}
        conn.execute(
            f"INSERT INTO {GUESSES} (piece_uuid, created_at, updated_at, photos, corrected_r, corrected_g, "
            "corrected_b, guess_id, guess_name, guess_distance, guess_top) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(piece_uuid) DO UPDATE SET updated_at = excluded.updated_at, photos = excluded.photos, "
            "corrected_r = excluded.corrected_r, corrected_g = excluded.corrected_g, corrected_b = excluded.corrected_b, "
            "guess_id = excluded.guess_id, guess_name = excluded.guess_name, "
            "guess_distance = excluded.guess_distance, guess_top = excluded.guess_top",
            (piece_uuid, now, now, len(rows), *(round(v, 2) for v in rgb), best.get("id"), best.get("name"),
             best.get("distance"), json.dumps(top, separators=(",", ":"))),
        )
        conn.commit()


def forPiece(piece_uuid: str) -> Optional[dict[str, Any]]:
    """What the strip made of one piece, for its page: the guess over its
    photos, and per photo the piece's colour as seen and as corrected, the
    guess, how the correction was fitted, and why there was no guess. None
    when nothing was recorded for the piece."""
    with _connection() as conn:
        rows = conn.execute(
            f"SELECT seq, frame_ts, bad_tiles, piece_r, piece_g, piece_b, piece_pixels, piece_share, "
            "fit_tiles, fit_kind, fit_error, corrected_r, corrected_g, corrected_b, guess_id, guess_name, "
            f"guess_distance, guess_top, guess_note FROM {TABLE} WHERE piece_uuid = ? ORDER BY seq",
            (piece_uuid,),
        ).fetchall()
        if not rows:
            return None
        g = conn.execute(
            f"SELECT photos, corrected_r, corrected_g, corrected_b, guess_id, guess_name, guess_distance, guess_top "
            f"FROM {GUESSES} WHERE piece_uuid = ?",
            (piece_uuid,),
        ).fetchone()

    def rgb(*values: Any) -> Optional[list[float]]:
        return [float(v) for v in values] if all(v is not None for v in values) else None

    photos = [
        {
            "seq": int(r["seq"]),
            "frame_ts": r["frame_ts"],
            "bad_tiles": int(r["bad_tiles"]),
            "seen": rgb(r["piece_r"], r["piece_g"], r["piece_b"]),
            "pixels": int(r["piece_pixels"]),
            "share": float(r["piece_share"]),
            "fit": {"tiles": int(r["fit_tiles"]), "kind": r["fit_kind"], "error": r["fit_error"]}
            if r["fit_tiles"] else None,
            "corrected": rgb(r["corrected_r"], r["corrected_g"], r["corrected_b"]),
            "top": json.loads(r["guess_top"]) if r["guess_top"] else [],
            "note": r["guess_note"],
        }
        for r in rows
    ]
    guess = None
    if g is not None and g["guess_id"] is not None:
        guess = {
            "photos": int(g["photos"]),
            "corrected": rgb(g["corrected_r"], g["corrected_g"], g["corrected_b"]),
            "top": json.loads(g["guess_top"]) if g["guess_top"] else [],
        }
    return {"guess": guess, "photos": photos}


def agreement() -> dict[str, int]:
    """How the pieces' guesses compare with what the machine chose: pieces
    with a guess and a record, how many match its colour, and of those a
    person corrected, how many match the correction."""
    with _connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*), "
            "COALESCE(SUM(CAST(g.guess_id AS TEXT) = r.color_id), 0), "
            "COALESCE(SUM(r.color_corrected_id IS NOT NULL), 0), "
            "COALESCE(SUM(CAST(g.guess_id AS TEXT) = CAST(r.color_corrected_id AS TEXT)), 0) "
            f"FROM {GUESSES} g JOIN piece_records r ON r.uuid = g.piece_uuid "
            "WHERE g.guess_id IS NOT NULL AND r.color_id IS NOT NULL"
        ).fetchone()
        guessed = int(conn.execute(f"SELECT COUNT(*) FROM {GUESSES} WHERE guess_id IS NOT NULL").fetchone()[0])
    return {
        "guessed": guessed,
        "compared": int(row[0]),
        "agree": int(row[1]),
        "corrected": int(row[2]),
        "agree_corrected": int(row[3]),
    }


def count() -> int:
    with _connection() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0])


def _topColour(conn: sqlite3.Connection, uuid: str, provider: str) -> Optional[dict[str, Any]]:
    row = conn.execute(
        "SELECT a.value_id, a.value_name, a.score FROM piece_predictions a "
        "JOIN piece_prediction_requests q ON q.id = a.request_id "
        "WHERE q.piece_uuid = ? AND q.source = 'live' AND q.provider = ? AND a.kind = 'color' AND a.rank = 0 "
        "ORDER BY q.created_at DESC LIMIT 1",
        (uuid, provider),
    ).fetchone()
    if row is None:
        return None
    return {"id": row[0], "name": row[1], "score": row[2]}


def iterExport(after_id: int = 0, batch: int = 500) -> Iterator[dict[str, Any]]:
    """Every reading, oldest first, with what the machine made of its piece:
    the colour it took, a person's correction, the photo's use, and the top
    colour Brickognize and the hosted model gave."""
    while True:
        with _connection() as conn:
            rows = conn.execute(
                f"SELECT c.*, r.color_id, r.color_name, r.color_provider, r.color_corrected_id, r.part_id, "
                "i.used AS image_used, g.photos AS piece_guess_photos, g.guess_id AS piece_guess_id, "
                "g.guess_name AS piece_guess_name, g.guess_distance AS piece_guess_distance "
                f"FROM {TABLE} c "
                f"LEFT JOIN {GUESSES} g ON g.piece_uuid = c.piece_uuid "
                "LEFT JOIN piece_records r ON r.uuid = c.piece_uuid "
                "LEFT JOIN piece_images i ON i.piece_uuid = c.piece_uuid AND i.seq = c.seq "
                "WHERE c.id > ? ORDER BY c.id LIMIT ?",
                (after_id, batch),
            ).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                item["tiles"] = json.loads(item["tiles"])
                item["guess_top"] = json.loads(item["guess_top"]) if item.get("guess_top") else None
                item["brickognize_color"] = _topColour(conn, item["piece_uuid"], "brickognize")
                item["hosted_color"] = _topColour(conn, item["piece_uuid"], "hive_basically")
                out.append(item)
        yield from out
        if len(rows) < batch:
            return
        after_id = int(rows[-1]["id"])


def jsonLine(item: dict[str, Any]) -> str:
    return json.dumps(item, separators=(",", ":")) + "\n"


_PIECE = ["piece_r", "piece_g", "piece_b", "piece_l", "piece_a", "piece_lab_b", "piece_spread",
          "piece_saturated", "piece_pixels", "piece_share"]
_HEAD = ["id", "piece_uuid", "seq", "created_at", "frame_ts", "found_at", "bad_tiles"]
_GUESS = ["fit_tiles", "fit_kind", "fit_error", "corrected_r", "corrected_g", "corrected_b", "guess_id", "guess_name",
          "guess_distance", "guess_note", "piece_guess_photos", "piece_guess_id", "piece_guess_name",
          "piece_guess_distance"]
_TAIL = ["color_id", "color_name", "color_provider", "color_corrected_id", "part_id", "image_used"]


def csvHeader() -> list[str]:
    tiles = [f"{SHORT[t.name]}_{k}" for t in TILES for k in ("r", "g", "b", "l", "a", "lab_b", "spread", "saturated", "flags")]
    return _HEAD + _PIECE + _GUESS + tiles + _TAIL + ["brickognize_color_id", "brickognize_color_score", "hosted_color_id", "hosted_color_score"]


def csvRow(item: dict[str, Any]) -> list[Any]:
    tiles: list[Any] = []
    for tile in item["tiles"]:
        reading = tile.get("reading")
        if reading:
            tiles += [*reading["rgb"], *reading["lab"], reading["spread"], reading["saturated"]]
        else:
            tiles += [""] * 8
        tiles.append(" ".join(tile.get("flags") or []))
    b, h = item.get("brickognize_color") or {}, item.get("hosted_color") or {}
    return (
        [item.get(k) for k in _HEAD + _PIECE + _GUESS]
        + tiles
        + [item.get(k) for k in _TAIL]
        + [b.get("id"), b.get("score"), h.get("id"), h.get("score")]
    )


def csvLines(items: Iterator[dict[str, Any]]) -> Iterator[str]:
    buf = io.StringIO()
    writer = csv.writer(buf)

    def take(values: list[Any]) -> str:
        writer.writerow(["" if v is None else v for v in values])
        text = buf.getvalue()
        buf.seek(0)
        buf.truncate()
        return text

    yield take(csvHeader())
    for item in items:
        yield take(csvRow(item))
