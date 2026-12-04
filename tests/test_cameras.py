"""Tests for the OpenCV camera backend and the open_source selector, using a small video file."""

import queue

import cv2
import numpy as np
import pytest

from apriltag_reader.cameras import open_source
from apriltag_reader.cameras.opencv import check_source, open_stream

N_FRAMES = 5


@pytest.fixture
def video(tmp_path):
    """A 5-frame video whose frame i has every pixel equal to 40 * i."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
    assert writer.isOpened()
    for i in range(N_FRAMES):
        writer.write(np.full((24, 32, 3), 40 * i, np.uint8))
    writer.release()
    return str(path)


def read_all(q):
    frames = []
    while True:
        frame = q.get(timeout=5)
        if frame is None:
            return frames
        frames.append(frame)


# ---------- check_source ----------


def test_check_source_digits_are_a_camera_index():
    assert check_source("0") == 0
    assert check_source(2) == 2


def test_check_source_accepts_an_existing_file(video):
    assert check_source(video) == video


def test_check_source_expands_home(monkeypatch, video):
    monkeypatch.setenv("HOME", str(video).rsplit("/", 1)[0])
    assert check_source("~/clip.avi").endswith("clip.avi")


@pytest.mark.parametrize(
    "bad", ["http://example.com/a.mp4", "concat:a.mp4|b.mp4", "tcp://127.0.0.1:1", "missing.avi"]
)
def test_check_source_rejects_urls_and_missing_files(bad):
    with pytest.raises(ValueError, match="Cannot open video source"):
        check_source(bad)


# ---------- open_stream ----------


def test_open_stream_delivers_every_file_frame_in_order(video):
    with open_stream(video) as q:
        frames = read_all(q)
    assert len(frames) == N_FRAMES
    means = [int(f.mean()) for f in frames]
    # JPEG is lossy, so allow a few gray levels
    assert all(abs(m - 40 * i) <= 4 for i, m in enumerate(means))


def test_open_stream_exits_with_status_1_for_a_bad_source(caplog):
    with pytest.raises(SystemExit) as exc, open_stream("missing.avi"):
        pass
    assert exc.value.code == 1
    assert "Cannot open video source" in caplog.text


def test_open_stream_stops_cleanly_when_the_block_ends_early(video):
    with open_stream(video) as q:
        assert isinstance(q, queue.Queue)
        q.get(timeout=5)


# ---------- open_source ----------


def test_open_source_with_a_device_yields_its_frames(video):
    with open_source(device=video) as q:
        assert len(read_all(q)) == N_FRAMES


@pytest.mark.parametrize("kwargs", [{}, {"device": "0", "cam_id": "DEV_1"}])
def test_open_source_needs_exactly_one_of_device_and_cam_id(kwargs, caplog):
    with pytest.raises(SystemExit) as exc, open_source(**kwargs):
        pass
    assert exc.value.code == 1
    assert "exactly one of device or cam_id" in caplog.text
