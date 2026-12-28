"""Set progress carries each part's picture, for the dashboard's checklists."""

import pytest

import set_progress
from set_progress import SetProgressTracker


@pytest.fixture(autouse=True)
def _no_saved_progress(monkeypatch):
    monkeypatch.setattr(set_progress, "get_set_progress_state", lambda: None)
    monkeypatch.setattr(set_progress, "set_set_progress_state", lambda state: None)


def test_each_part_has_its_own_picture_not_the_sets() -> None:
    tracker = SetProgressTracker(
        {
            "set_10696-1": {
                "set_num": "10696-1",
                "name": "Medium Creative Brick Box",
                "img_url": "https://img/set.jpg",
                "parts": [
                    {"part_num": "3001", "color_id": "5", "quantity": 2, "img_url": "https://img/3001-5.jpg"},
                    # The same part and color again, the first without a picture.
                    {"part_num": "3020", "color_id": "7", "quantity": 1},
                    {"part_num": "3020", "color_id": "7", "quantity": 1, "img_url": "https://img/3020-7.jpg"},
                ],
            }
        },
        artifact_hash="h",
    )
    (kit,) = tracker.get_progress()["sets"]
    assert kit["img_url"] == "https://img/set.jpg"
    pictures = {p["part_num"]: p["img_url"] for p in kit["parts"]}
    assert pictures == {"3001": "https://img/3001-5.jpg", "3020": "https://img/3020-7.jpg"}
