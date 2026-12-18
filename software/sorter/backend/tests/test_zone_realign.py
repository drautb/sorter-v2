"""Re-align: the saved zones follow a camera that has moved."""

import math

import cv2
import numpy as np
import pytest

from zones import align
from zones.model import ChannelZones, Ring, Span

W, H = 1280, 720
CENTER = (640.0, 360.0)
RIM = 250.0


def _scene(seed: int = 1) -> np.ndarray:
    """A machine seen from above: still clutter all round, a channel in the middle."""
    rng = np.random.default_rng(seed)
    img = np.full((H + 400, W + 400, 3), 70, np.uint8)
    for _ in range(260):
        x, y = rng.integers(0, W + 400), rng.integers(0, H + 400)
        color = tuple(int(c) for c in rng.integers(20, 230, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(8, 60)), int(y + rng.integers(8, 60))), color, -1)
        else:
            cv2.circle(img, (int(x), int(y)), int(rng.integers(4, 30)), color, -1)
    c = (int(CENTER[0] + 200), int(CENTER[1] + 200))
    cv2.circle(img, c, int(RIM * 1.25), (150, 150, 150), 18)  # the wall
    return img


def _view(scene: np.ndarray, dx: float, dy: float, turn_deg: float, disc_seed: int) -> np.ndarray:
    """What the camera sees: the scene moved, and the disc (turning, with
    pieces on it) different every time."""
    m = cv2.getRotationMatrix2D((CENTER[0] + 200, CENTER[1] + 200), -turn_deg, 1.0)
    m[0, 2] += dx - 200
    m[1, 2] += dy - 200
    view = cv2.warpAffine(scene, m, (W, H), flags=cv2.INTER_LINEAR)
    rng = np.random.default_rng(disc_seed)
    cx, cy = CENTER[0] + dx, CENTER[1] + dy
    cv2.circle(view, (int(cx), int(cy)), int(RIM), (40, 40, 40), -1)
    for _ in range(25):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 0.95) * RIM
        p = (int(cx + r * math.cos(a)), int(cy + r * math.sin(a)))
        cv2.circle(view, p, int(rng.integers(6, 16)), tuple(int(v) for v in rng.integers(100, 255, 3)), -1)
    return view


def _zones() -> ChannelZones:
    return ChannelZones(
        channel=3,
        frame=(W, H),
        ring=Ring(center=CENTER, inner_radius=90, outer_radius=RIM * 1.35, exit_radius=RIM, inner_center=(645.0, 362.0)),
        drop=Span(200, 260),
        exit=Span(20, 50),
        precise_width=6,
        reference_angle=10,
    )


@pytest.fixture(autouse=True)
def _references(tmp_path, monkeypatch):
    monkeypatch.setattr(align, "referencesDir", lambda: tmp_path / "zone_references")


def test_the_zones_follow_a_shift_and_a_turn() -> None:
    scene = _scene()
    align.saveReference(3, [_view(scene, 0, 0, 0, s) for s in range(5)])
    frames = [_view(scene, 14.0, -9.0, 1.2, 100 + s) for s in range(5)]
    zones, movement = align.realign(_zones(), frames)
    assert movement.agreement > align.MIN_AGREEMENT
    assert movement.turn_deg == pytest.approx(1.2, abs=0.15)
    # The ring's center is where the camera now sees it.
    want = (CENTER[0] + 14.0, CENTER[1] - 9.0)
    assert zones.ring.center[0] == pytest.approx(want[0], abs=1.5)
    assert zones.ring.center[1] == pytest.approx(want[1], abs=1.5)
    # Every part kept its size; every angle turned with the picture.
    assert zones.ring.exit_radius == pytest.approx(RIM)
    assert zones.ring.inner_radius == pytest.approx(90)
    assert zones.drop.width == pytest.approx(60)
    assert zones.drop.start == pytest.approx(200 + movement.turn_deg)
    assert zones.exit.start == pytest.approx(20 + movement.turn_deg)
    assert zones.reference_angle == pytest.approx(10 + movement.turn_deg)
    assert zones.precise_width == 6


def test_a_camera_that_has_not_moved_leaves_the_zones_as_they_are() -> None:
    scene = _scene()
    align.saveReference(3, [_view(scene, 0, 0, 0, s) for s in range(5)])
    zones, movement = align.realign(_zones(), [_view(scene, 0, 0, 0, 50 + s) for s in range(5)])
    assert movement.still
    assert zones == _zones()


def test_without_a_reference_it_says_so() -> None:
    with pytest.raises(LookupError):
        align.realign(_zones(), [_view(_scene(), 0, 0, 0, 1)])


def test_a_different_picture_is_not_followed() -> None:
    align.saveReference(3, [_view(_scene(1), 0, 0, 0, s) for s in range(3)])
    with pytest.raises(ValueError):
        align.realign(_zones(), [_view(_scene(7), 0, 0, 0, s) for s in range(3)])


def test_a_reference_at_another_size_still_works_on_the_same_shape() -> None:
    scene = _scene()
    align.saveReference(3, [_view(scene, 0, 0, 0, s) for s in range(3)])
    big = [cv2.resize(_view(scene, 10.0, 6.0, 0.0, s), (W * 3, H * 3)) for s in range(3)]
    zones, movement = align.realign(_zones(), big)
    assert zones.frame == (W * 3, H * 3)
    assert zones.ring.center[0] == pytest.approx((CENTER[0] + 10.0) * 3, abs=4)
    assert zones.ring.center[1] == pytest.approx((CENTER[1] + 6.0) * 3, abs=4)
