"""Recent frames from the classification channel's camera, for a search.

Taken this far apart from the camera's ring buffer, so the frames combined
are not near-copies and a moving piece averages out.
"""

from __future__ import annotations

CAMERA_ROLE = "carousel"  # the classification channel's camera (zones.model.CAMERA_ROLE[4])
FRAME_STRIDE = 10


class NoFrames(Exception):
    """No camera, or no picture from it yet. ``status`` is the HTTP status the
    API answers with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def captureThread():
    from server import shared_state

    service = shared_state.camera_service
    if service is None:
        raise NoFrames(503, "The cameras are not running.")
    thread = service.get_capture_thread_for_role(CAMERA_ROLE)
    if thread is None:
        raise NoFrames(404, "No camera is set for the classification channel.")
    return thread


def recentFrames(count: int) -> list:
    """Up to ``count`` frames, oldest first, the newest last."""
    thread = captureThread()
    ring = [f.raw for f in thread.drain_ring_buffer(count * FRAME_STRIDE) if getattr(f, "raw", None) is not None]
    frames = ring[::-1][::FRAME_STRIDE][:count][::-1]
    latest = thread.latest_frame
    if not frames and latest is not None and latest.raw is not None:
        frames = [latest.raw]
    if not frames:
        raise NoFrames(503, "The classification camera has no picture yet.")
    return frames
