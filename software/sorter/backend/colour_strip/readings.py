"""The strip's readings beside each piece photo: how the eight tiles and the
piece read in the frame the photo was cut from, one row per photo.

The table lives with the piece tables (created by piece_records' schema) and
goes with its piece when retention removes it. Nothing here is sent to Hive;
the readings are exported from the settings page.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import db

from .model import TILES, Reading, readingToDict

TABLE = "colour_strip_readings"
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


def _r(v: float) -> float:
    return round(float(v), 3)


def insert(row: Row) -> None:
    tiles = [
        {"name": t.name, "reading": readingToDict(r) if r is not None else None, "flags": flags}
        for t, (r, flags) in zip(TILES, row.tiles)
    ]
    bad = sum(1 for _r_, flags in row.tiles if "missing" in flags or "blocked" in flags)
    p = row.piece
    values = (
        row.piece_uuid, int(row.seq), float(row.created_at), row.frame_ts, float(row.found_at),
        json.dumps(tiles, separators=(",", ":")), bad,
        *((_r(p.rgb[0]), _r(p.rgb[1]), _r(p.rgb[2]), _r(p.lab[0]), _r(p.lab[1]), _r(p.lab[2]),
           _r(p.spread), _r(p.saturated)) if p is not None else (None,) * 8),
        p.pixels if p is not None else 0, _r(row.piece_share),
    )
    with _connection() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO {TABLE} (piece_uuid, seq, created_at, frame_ts, found_at, tiles, bad_tiles, "
            "piece_r, piece_g, piece_b, piece_l, piece_a, piece_lab_b, piece_spread, piece_saturated, "
            "piece_pixels, piece_share) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            values,
        )
        conn.commit()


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
                "i.used AS image_used "
                f"FROM {TABLE} c "
                "LEFT JOIN piece_records r ON r.uuid = c.piece_uuid "
                "LEFT JOIN piece_images i ON i.piece_uuid = c.piece_uuid AND i.seq = c.seq "
                "WHERE c.id > ? ORDER BY c.id LIMIT ?",
                (after_id, batch),
            ).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                item["tiles"] = json.loads(item["tiles"])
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
_TAIL = ["color_id", "color_name", "color_provider", "color_corrected_id", "part_id", "image_used"]


def csvHeader() -> list[str]:
    tiles = [f"{SHORT[t.name]}_{k}" for t in TILES for k in ("r", "g", "b", "l", "a", "lab_b", "spread", "saturated", "flags")]
    return _HEAD + _PIECE + tiles + _TAIL + ["brickognize_color_id", "brickognize_color_score", "hosted_color_id", "hosted_color_score"]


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
        [item.get(k) for k in _HEAD + _PIECE]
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
