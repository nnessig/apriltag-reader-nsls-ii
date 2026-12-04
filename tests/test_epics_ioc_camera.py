"""Tests for CameraCapture, the IOC's camera lifecycle. It has no Caproto code, so no IOC is run."""

import logging
import queue
from contextlib import contextmanager

import numpy as np
import pytest

from apriltag_reader.epics_ioc_camera import CameraCapture


class LateQueue(queue.Queue):
    """A frame queue that hands over its frames only to a blocking read.

    CameraCapture drops whatever is queued before a trigger, then waits for a new frame. The
    frames given here stand for ones that arrive after that, so they survive the drop.
    """

    def __init__(self, frames):
        super().__init__()
        self.late = list(frames)

    def get(self, block=True, timeout=None):
        if block and self.late:
            return self.late.pop(0)
        return super().get(block, timeout)


class FakeStream:
    """Stands in for open_stream: counts opens and closes and serves frames from a queue."""

    def __init__(self, frames=()):
        self.queue = LateQueue(frames)
        self.opens = 0
        self.closes = 0
        self.fail_open = False
        self.fail_close = False

    def __call__(self, camera_id, exposure_us=None, gain=None):
        @contextmanager
        def stream():
            if self.fail_open:
                raise RuntimeError("camera gone")
            self.opens += 1
            try:
                yield self.queue
            finally:
                self.closes += 1
                if self.fail_close:
                    raise RuntimeError("close failed")

        return stream()


def frame(shape=(8, 8)):
    return np.zeros(shape, np.uint8)


@pytest.fixture
def make(request):
    made = []

    def factory(stream, keep_open=False, **kw):
        calls = {}

        def preprocess(image, use_clahe, use_sharpen):
            calls["preprocess"] = image
            return image

        def detect_tags(gray, **kwargs):
            calls["detect"] = kwargs
            return ["detection"]

        cam = CameraCapture(
            camera_id="DEV_1",
            exposure_us=1000,
            gain=2,
            families="tag36h11",
            frame_timeout=0.05,
            keep_open=keep_open,
            tag_size=kw.get("tag_size"),
            intrinsics=kw.get("intrinsics", (None,) * 4),
            do_pose=kw.get("do_pose", False),
            open_stream=stream,
            preprocess=preprocess,
            detect_tags=detect_tags,
            logger=logging.getLogger("test"),
        )
        cam.calls = calls
        made.append(cam)
        return cam

    yield factory
    for cam in made:
        # A test may already have closed it
        try:
            cam.close()
        except RuntimeError:
            pass


def test_without_keep_open_the_camera_is_opened_and_closed_for_each_capture(make):
    stream = FakeStream([frame(), frame()])
    cam = make(stream)
    assert cam.capture_and_detect() == ["detection"]
    assert cam.capture_and_detect() == ["detection"]
    assert (stream.opens, stream.closes) == (2, 2)
    assert cam.stream is None


def test_a_timeout_returns_none(make):
    stream = FakeStream()
    cam = make(stream)
    assert cam.capture_and_detect() is None
    assert (stream.opens, stream.closes) == (1, 1)


def test_keep_open_opens_once_and_holds_the_stream(make):
    stream = FakeStream([frame(), frame()])
    cam = make(stream, keep_open=True)
    cam.capture_and_detect()
    cam.capture_and_detect()
    assert (stream.opens, stream.closes) == (1, 0)
    assert cam.stream is not None


def test_keep_open_drops_frames_queued_before_the_trigger(make):
    stream = FakeStream()
    cam = make(stream, keep_open=True)
    cam.open_held_stream()
    for _ in range(3):
        stream.queue.put(np.full((8, 8), 1, np.uint8))
    # Everything queued is stale, so with no new frame the capture times out
    assert cam.capture_and_detect() is None


def test_keep_open_releases_the_camera_when_no_frame_arrives(make):
    stream = FakeStream()
    cam = make(stream, keep_open=True)
    assert cam.capture_and_detect() is None
    assert (stream.opens, stream.closes) == (1, 1)
    assert cam.stream is None


def test_keep_open_raises_when_the_camera_cannot_be_opened(make):
    stream = FakeStream()
    cam = make(stream, keep_open=True)
    stream.fail_open = True
    with pytest.raises(RuntimeError, match="camera gone"):
        cam.capture_and_detect()
    assert (stream.opens, stream.closes) == (0, 0)
    assert cam.stream is None


def test_the_next_capture_after_a_failure_opens_the_camera_again(make):
    stream = FakeStream([frame()])
    cam = make(stream, keep_open=True)
    stream.fail_open = True
    with pytest.raises(RuntimeError):
        cam.capture_and_detect()
    stream.fail_open = False
    assert cam.capture_and_detect() == ["detection"]
    assert stream.opens == 1


def test_close_held_stream_is_safe_when_nothing_is_open(make):
    make(FakeStream()).close_held_stream()


def test_an_error_while_closing_the_stream_is_logged_not_raised(make, caplog):
    stream = FakeStream()
    cam = make(stream, keep_open=True)
    cam.open_held_stream()
    stream.fail_close = True
    with caplog.at_level(logging.WARNING, logger="test"):
        cam.close_held_stream()
    assert "error while closing camera DEV_1" in caplog.text
    assert cam.stream is None


def test_close_releases_a_held_stream(make):
    stream = FakeStream()
    cam = make(stream, keep_open=True)
    cam.open_held_stream()
    cam.close()
    assert stream.closes == 1


def test_a_single_channel_3d_frame_is_flattened_before_preprocessing(make):
    cam = make(FakeStream([frame((8, 8, 1))]))
    cam.capture_and_detect()
    assert cam.calls["preprocess"].shape == (8, 8)


def test_detection_gets_the_family_and_the_pose_settings(make):
    cam = make(
        FakeStream([frame()]),
        tag_size=0.05,
        intrinsics=(900.0, 901.0, 320.0, 240.0),
        do_pose=True,
    )
    cam.capture_and_detect()
    assert cam.calls["detect"] == {
        "families": "tag36h11",
        "do_pose": True,
        "tag_size": 0.05,
        "fx": 900.0,
        "fy": 901.0,
        "cx": 320.0,
        "cy": 240.0,
    }
