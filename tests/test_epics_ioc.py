"""Tests for the IOC: tag selection policy and the TRIGGER flow with a fake camera."""

import pytest

pytest.importorskip("caproto")

from apriltag_reader.epics_ioc import choose_tag_id


def test_choose_tag_id_no_detections():
    assert choose_tag_id([], -1) == (-1, "NO_TAG")


def test_choose_tag_id_one_detection_is_selected():
    assert choose_tag_id([20], -1) == (20, "OK")


def test_choose_tag_id_multiple_detections_are_not_implicitly_selected():
    assert choose_tag_id([19, 20, 23], -1) == (-1, "MULTIPLE")


def test_choose_tag_id_uses_requested_target():
    assert choose_tag_id([19, 20, 23], 20) == (20, "OK")


def test_choose_tag_id_reports_missing_target():
    assert choose_tag_id([19, 20, 23], 25) == (-1, "TARGET_NOT_FOUND")


# Drive the TRIGGER flow with a fake camera stream instead of Vimba hardware
def _run_trigger(monkeypatch, frames, enabled=True, pose=None):
    import asyncio
    import queue
    from contextlib import contextmanager

    from apriltag_reader import epics_ioc

    @contextmanager
    def fake_open_stream(cam_id, exposure_us=None, gain=None):
        q = queue.Queue()
        for frame in frames:
            q.put(frame)
        yield q

    monkeypatch.setattr(epics_ioc, "open_stream", fake_open_stream)

    async def go():
        ioc = epics_ioc.AprilTagIOC(
            prefix="T:", camera_id="cam", frame_timeout=0.01, **(pose or {})
        )
        if enabled:
            await ioc.enable.write(1)
        await epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1)
        return ioc

    return asyncio.run(go())


def test_trigger_publishes_detected_tag(monkeypatch):
    from test_apriltag_runner import TAG_ID, render_tag_yawed

    img, *_ = render_tag_yawed(0)
    ioc = _run_trigger(monkeypatch, [img])
    assert ioc.status.value == "OK"
    assert ioc.tag_ids.value == str(TAG_ID)
    assert ioc.tag_count.value == 1
    assert ioc.tag_id.value == TAG_ID


def test_trigger_reports_camera_timeout(monkeypatch):
    ioc = _run_trigger(monkeypatch, [])
    assert ioc.status.value == "CAMERA_TIMEOUT"
    assert ioc.tag_id.value == -1


def test_trigger_ignored_while_disabled(monkeypatch):
    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    ioc = _run_trigger(monkeypatch, [img], enabled=False)
    assert ioc.status.value == "DISABLED"
    assert ioc.tag_count.value == 0


def test_trigger_publishes_pose_when_intrinsics_given(monkeypatch):
    from test_apriltag_runner import render_tag_yawed

    img, f, cx, cy = render_tag_yawed(0, z=0.8)
    ioc = _run_trigger(monkeypatch, [img], pose=dict(tag_size=0.1, fx=f, fy=f, cx=cx, cy=cy))
    assert ioc.status.value == "OK"
    assert ioc.pose_z.value == pytest.approx(0.8, abs=0.05)
    assert abs(ioc.pose_x.value) < 0.02
    assert abs(ioc.pose_y.value) < 0.02
    qnorm = sum(
        v**2 for v in (ioc.pose_qx.value, ioc.pose_qy.value, ioc.pose_qz.value, ioc.pose_qw.value)
    )
    assert qnorm == pytest.approx(1.0, abs=1e-3)


def test_pose_stays_zero_without_intrinsics(monkeypatch):
    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    ioc = _run_trigger(monkeypatch, [img])
    assert ioc.pose_z.value == 0.0


# A slow camera must not block the IOC's event loop, or every client hangs during capture
def test_slow_capture_does_not_block_event_loop(monkeypatch):
    import asyncio
    import queue
    import time
    from contextlib import contextmanager

    from test_apriltag_runner import render_tag_yawed

    from apriltag_reader import epics_ioc

    img, *_ = render_tag_yawed(0)

    @contextmanager
    def slow_open_stream(cam_id, exposure_us=None, gain=None):
        time.sleep(0.5)
        q = queue.Queue()
        q.put(img)
        yield q

    monkeypatch.setattr(epics_ioc, "open_stream", slow_open_stream)

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam", frame_timeout=1.0)
        await ioc.enable.write(1)
        task = asyncio.create_task(epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1))
        ticks = 0
        while not task.done():
            await asyncio.sleep(0.01)
            ticks += 1
        return ioc, ticks

    ioc, ticks = asyncio.run(go())
    assert ioc.status.value == "OK"
    # A blocked loop would tick about once; a free one ticks dozens of times in 0.5 s
    assert ticks > 20


def test_overlapping_trigger_is_ignored(monkeypatch):
    import asyncio
    import queue
    import time
    from contextlib import contextmanager

    from test_apriltag_runner import render_tag_yawed

    from apriltag_reader import epics_ioc

    img, *_ = render_tag_yawed(0)
    opened = []

    @contextmanager
    def slow_open_stream(cam_id, exposure_us=None, gain=None):
        opened.append(cam_id)
        time.sleep(0.3)
        q = queue.Queue()
        q.put(img)
        yield q

    monkeypatch.setattr(epics_ioc, "open_stream", slow_open_stream)

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam", frame_timeout=1.0)
        await ioc.enable.write(1)
        put = epics_ioc.AprilTagIOC.trigger.pvspec.put
        await asyncio.gather(put(ioc, ioc.trigger, 1), put(ioc, ioc.trigger, 1))
        # The busy flag must be released so a later trigger works
        await put(ioc, ioc.trigger, 1)
        return ioc

    ioc = asyncio.run(go())
    assert len(opened) == 2
    assert ioc.status.value == "OK"


def test_busy_flag_released_after_camera_error(monkeypatch):
    ioc = _run_trigger(monkeypatch, [])
    assert ioc.status.value == "CAMERA_TIMEOUT"
    assert ioc._busy is False


def test_validate_family_accepts_one_known_family():
    from apriltag_reader.epics_ioc import validate_family

    assert validate_family("tag36h11") == "tag36h11"
    assert validate_family(" tagStandard41h12 ") == "tagStandard41h12"


@pytest.mark.parametrize("bad", ["", "bogus", "tag36h11,tag25h9", "tag36h11 tag16h5", "TAG36H11"])
def test_validate_family_rejects_unknown_or_multiple(bad):
    from apriltag_reader.epics_ioc import validate_family

    with pytest.raises(ValueError):
        validate_family(bad)


def test_ioc_rejects_bad_family_at_construction():
    from apriltag_reader import epics_ioc

    with pytest.raises(ValueError):
        epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam", families="tag36h11,tag25h9")


def test_prefix_is_used_literally_including_braces():
    from apriltag_reader import epics_ioc

    # Caproto treats {...} in a prefix as a macro, but QAS-style prefixes contain braces
    for prefix in ("XF:07BM-ES{AprilTag:1}", "XF:07BM-ES{{AprilTag:1}}", "{}:"):
        ioc = epics_ioc.AprilTagIOC(prefix=prefix, camera_id="cam")
        assert ioc.prefix == prefix
        assert f"{prefix}TRIGGER" in ioc.pvdb
        assert f"{prefix}STATUS" in ioc.pvdb


def test_prefix_can_be_given_positionally():
    from apriltag_reader import epics_ioc

    ioc = epics_ioc.AprilTagIOC("XF:07BM-ES{AprilTag:1}", camera_id="cam")
    assert "XF:07BM-ES{AprilTag:1}ID" in ioc.pvdb


def test_parse_args_exits_on_bad_family(monkeypatch):
    from apriltag_reader import epics_ioc

    monkeypatch.setattr("sys.argv", ["apriltag-ioc", "--camera-id", "x", "--families", "bogus"])
    with pytest.raises(SystemExit):
        epics_ioc.parse_args()


def test_seq_increments_once_per_finished_trigger(monkeypatch):
    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    assert _run_trigger(monkeypatch, [img]).seq.value == 1  # detected
    assert _run_trigger(monkeypatch, []).seq.value == 1  # camera timeout
    assert _run_trigger(monkeypatch, [img], enabled=False).seq.value == 0  # nothing ran


def test_seq_increments_on_camera_error(monkeypatch):
    import asyncio

    from apriltag_reader import epics_ioc

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(epics_ioc, "open_stream", boom)

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam")
        await ioc.enable.write(1)
        await epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1)
        return ioc

    ioc = asyncio.run(go())
    assert ioc.status.value == "ERROR"
    assert ioc.seq.value == 1


# --keep-open: the stream stays open between triggers and is released on disable or error
class _FakeCamera:
    """Stands in for open_stream: counts opens and closes, and serves frames from a queue."""

    def __init__(self, frames=()):
        import queue

        self.opens = 0
        self.closes = 0
        self.queue = queue.Queue()
        for frame in frames:
            self.queue.put(frame)
        self.fail_open = False

    def __call__(self, cam_id, exposure_us=None, gain=None):
        from contextlib import contextmanager

        @contextmanager
        def stream():
            if self.fail_open:
                raise RuntimeError("camera gone")
            self.opens += 1
            try:
                yield self.queue
            finally:
                self.closes += 1

        return stream()


def _keep_open_ioc(monkeypatch, camera, **kwargs):
    from apriltag_reader import epics_ioc

    monkeypatch.setattr(epics_ioc, "open_stream", camera)
    return epics_ioc.AprilTagIOC(
        prefix="T:", camera_id="cam", keep_open=True, frame_timeout=0.05, **kwargs
    )


def _trigger(ioc, camera=None, frame=None):
    """Write TRIGGER; if ``frame`` is given, the camera delivers it shortly after the trigger."""
    import threading

    from apriltag_reader import epics_ioc

    if frame is not None:
        threading.Timer(0.02, camera.queue.put, args=(frame,)).start()
    return epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1)


def test_keep_open_opens_the_camera_once(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await ioc.enable.write(1)
        for _ in range(3):
            await _trigger(ioc, camera, img)
            assert ioc.status.value == "OK"

    asyncio.run(go())
    assert camera.opens == 1
    assert camera.closes == 0  # still held
    assert ioc.seq.value == 3
    ioc.close()
    assert camera.closes == 1


def test_keep_open_discards_stale_frames(monkeypatch):
    import asyncio

    import numpy as np
    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    blank = np.full_like(img, 200)
    # Frames queued before the trigger are old; only the one that arrives afterwards counts
    camera = _FakeCamera([img, img])
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await ioc.enable.write(1)
        await _trigger(ioc, camera, blank)

    asyncio.run(go())
    assert ioc.status.value == "NO_TAG"
    ioc.close()


def test_keep_open_timeout_releases_camera_and_reopens(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await ioc.enable.write(1)
        await _trigger(ioc)  # no frame arrives
        assert ioc.status.value == "CAMERA_TIMEOUT"
        assert camera.closes == 1
        await _trigger(ioc, camera, img)
        assert ioc.status.value == "OK"

    asyncio.run(go())
    assert camera.opens == 2
    ioc.close()


def test_keep_open_recovers_after_open_failure(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    camera.fail_open = True
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await ioc.enable.write(1)
        await _trigger(ioc)
        assert ioc.status.value == "ERROR"
        camera.fail_open = False
        await _trigger(ioc, camera, img)
        assert ioc.status.value == "OK"

    asyncio.run(go())
    assert ioc.seq.value == 2
    ioc.close()


def test_keep_open_releases_camera_when_disabled(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await ioc.enable.write(1)
        await _trigger(ioc, camera, img)
        assert camera.closes == 0
        from apriltag_reader import epics_ioc

        await epics_ioc.AprilTagIOC.enable.pvspec.put(ioc, ioc.enable, 0)

    asyncio.run(go())
    assert camera.closes == 1
    assert ioc.status.value == "DISABLED"
    ioc.close()


def test_default_mode_still_opens_per_trigger(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    from apriltag_reader import epics_ioc

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    monkeypatch.setattr(epics_ioc, "open_stream", camera)
    ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam", frame_timeout=0.05)

    async def go():
        await ioc.enable.write(1)
        for _ in range(2):
            await _trigger(ioc, camera, img)

    asyncio.run(go())
    assert (camera.opens, camera.closes) == (2, 2)
    ioc.close()


def test_sigterm_is_handled_like_ctrl_c():
    from apriltag_reader.epics_ioc import _stop_on_sigterm

    with pytest.raises(KeyboardInterrupt):
        _stop_on_sigterm(15, None)


def _pose_ioc(monkeypatch, yaw_deg):
    from test_apriltag_runner import render_tag_yawed

    img, f, cx, cy = render_tag_yawed(yaw_deg)
    pose = dict(tag_size=0.1, fx=f, fy=f, cx=cx, cy=cy)
    return _run_trigger(monkeypatch, [img], pose=pose), (img, pose)


def test_rpy_pvs_match_the_runner_pose_output(monkeypatch):
    import re

    from apriltag_reader.detector import detect_tags
    from apriltag_reader.pose import pose_strings

    ioc, (img, pose) = _pose_ioc(monkeypatch, 30.0)
    (det,) = detect_tags(img, do_pose=True, **pose)
    text = pose_strings(det, None, 0.1)
    roll, pitch, yaw = (float(v) for v in re.search(r"rpy=\[(.*?)\]", text).group(1).split(","))

    # pose_strings prints one decimal, so compare to that precision
    assert ioc.pose_roll.value == pytest.approx(roll, abs=0.06)
    assert ioc.pose_pitch.value == pytest.approx(pitch, abs=0.06)
    assert ioc.pose_yaw.value == pytest.approx(yaw, abs=0.06)
    # The 30 degree tilt shows up in pitch, as in the runner's own regression test
    assert abs(ioc.pose_pitch.value) == pytest.approx(30.0, abs=1.5)


def test_rpy_pvs_agree_with_the_quaternion(monkeypatch):
    import math

    ioc, _ = _pose_ioc(monkeypatch, 30.0)
    qx, qy, qz, qw = (pv.value for pv in (ioc.pose_qx, ioc.pose_qy, ioc.pose_qz, ioc.pose_qw))
    # Standard ZYX quaternion -> roll/pitch/yaw, independent of pose.py's matrix version
    roll = math.degrees(math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
    pitch = math.degrees(math.asin(max(-1, min(1, 2 * (qw * qy - qz * qx)))))
    yaw = math.degrees(math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))

    def angle_diff(a, b):
        return abs((a - b + 180) % 360 - 180)  # roll near +/-180 may wrap

    assert angle_diff(ioc.pose_roll.value, roll) < 0.1
    assert angle_diff(ioc.pose_pitch.value, pitch) < 0.1
    assert angle_diff(ioc.pose_yaw.value, yaw) < 0.1


def test_rpy_pvs_reset_when_no_tag_is_selected(monkeypatch):
    import numpy as np

    ioc, _ = _pose_ioc(monkeypatch, 30.0)
    assert ioc.pose_pitch.value != 0.0

    blank = np.full((960, 1280), 200, np.uint8)
    ioc2 = _run_trigger(
        monkeypatch, [blank], pose=dict(tag_size=0.1, fx=1000, fy=1000, cx=640, cy=480)
    )
    assert ioc2.status.value == "NO_TAG"
    assert (ioc2.pose_roll.value, ioc2.pose_pitch.value, ioc2.pose_yaw.value) == (0.0, 0.0, 0.0)


def test_rpy_pvs_stay_zero_without_intrinsics(monkeypatch):
    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(30.0)
    ioc = _run_trigger(monkeypatch, [img])
    assert ioc.status.value == "OK"
    assert (ioc.pose_roll.value, ioc.pose_pitch.value, ioc.pose_yaw.value) == (0.0, 0.0, 0.0)


# Logging: one auditable record per trigger, who wrote what, and the failure paths
def _records(caplog, text):
    return [r for r in caplog.records if text in r.getMessage()]


def _auth_write(ioc, data, value, user="alice", host="ws01"):
    import numpy as np
    from caproto import ChannelType

    return data.auth_write(host, user, np.array([value], dtype=">i4"), ChannelType.LONG, None)


def test_trigger_logs_one_summary_line(monkeypatch, caplog):
    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    with caplog.at_level("INFO", logger="apriltag_reader"):
        _run_trigger(monkeypatch, [img])
    (record,) = _records(caplog, "trigger seq=1")
    message = record.getMessage()
    for expected in (
        "status=OK",
        "ids=[7]",
        "target=-1",
        "selected=7",
        "camera=cam",
        "per-trigger",
    ):
        assert expected in message
    assert record.levelname == "INFO"


def test_camera_timeout_is_logged_as_warning(monkeypatch, caplog):
    with caplog.at_level("INFO", logger="apriltag_reader"):
        _run_trigger(monkeypatch, [])
    (record,) = _records(caplog, "gave no frame")
    assert record.levelname == "WARNING"
    assert "seq=1" in record.getMessage()


def test_camera_error_is_logged_with_traceback(monkeypatch, caplog):
    import asyncio

    from apriltag_reader import epics_ioc

    def boom(*args, **kwargs):
        raise RuntimeError("camera exploded")

    monkeypatch.setattr(epics_ioc, "open_stream", boom)

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam")
        await ioc.enable.write(1)
        await epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1)

    with caplog.at_level("INFO", logger="apriltag_reader"):
        asyncio.run(go())
    (record,) = _records(caplog, "failed on camera")
    assert record.levelname == "ERROR"
    assert "camera exploded" in record.getMessage()
    assert record.exc_info is not None


def test_disabled_trigger_is_logged_and_does_not_count(monkeypatch, caplog):
    with caplog.at_level("INFO", logger="apriltag_reader"):
        ioc = _run_trigger(monkeypatch, [], enabled=False)
    assert _records(caplog, "ignored: IOC is disabled")
    assert not _records(caplog, "trigger seq=")
    assert ioc.seq.value == 0


def test_writes_are_logged_with_client_user_and_host(monkeypatch, caplog):
    import asyncio

    from apriltag_reader import epics_ioc

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam")
        await _auth_write(ioc, ioc.target_id, 12, user="alice", host="ws01")
        await _auth_write(ioc, ioc.enable, 1, user="bob", host="ws02")
        return ioc

    with caplog.at_level("INFO", logger="apriltag_reader"):
        ioc = asyncio.run(go())
    assert ioc.target_id.value == 12
    (target,) = _records(caplog, "write TARGET")
    assert "12" in target.getMessage() and "alice@ws01" in target.getMessage()
    assert _records(caplog, "write ENABLE") and _records(caplog, "enabled by bob@ws02")


def test_rejected_write_is_logged_and_still_rejected(monkeypatch, caplog):
    import asyncio

    from apriltag_reader import epics_ioc

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam")
        with pytest.raises(ValueError):
            await _auth_write(ioc, ioc.target_id, -9, user="mallory", host="ws09")
        return ioc

    with caplog.at_level("INFO", logger="apriltag_reader"):
        ioc = asyncio.run(go())
    assert ioc.target_id.value == -1
    (record,) = _records(caplog, "rejected")
    assert record.levelname == "WARNING"
    assert "mallory@ws09" in record.getMessage()
    assert "TARGET must be -1" in record.getMessage()


def test_client_identity_does_not_leak_between_writes(monkeypatch, caplog):
    import asyncio

    from apriltag_reader import epics_ioc

    async def go():
        ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam")
        await _auth_write(ioc, ioc.target_id, 3, user="alice", host="ws01")
        return epics_ioc._client_str()

    assert asyncio.run(go()) == "unknown@unknown"


def test_setup_logging_writes_file_and_is_idempotent(tmp_path):
    import logging

    from apriltag_reader import epics_ioc

    path = tmp_path / "ioc.log"
    log = logging.getLogger("apriltag_reader")
    saved = (log.handlers[:], log.level)
    try:
        epics_ioc.setup_logging("INFO", str(path))
        epics_ioc.setup_logging("INFO", str(path))  # again: must not duplicate handlers
        logging.getLogger("apriltag_reader.epics_ioc").info("hello lab")
        logging.getLogger("apriltag_reader.epics_ioc").debug("too chatty")
        for handler in log.handlers:
            handler.flush()
        lines = path.read_text().splitlines()
        assert len([h for h in log.handlers if getattr(h, "_apriltag_ioc", False)]) == 2
    finally:
        for h in [h for h in log.handlers if getattr(h, "_apriltag_ioc", False)]:
            log.removeHandler(h)
            h.close()
        log.handlers[:], log.level = saved[0], saved[1]
    assert len(lines) == 1
    # ISO timestamp with timezone offset, level, logger name, message
    assert lines[0].endswith("INFO apriltag_reader.epics_ioc: hello lab")
    assert lines[0][4] == "-" and lines[0][10] == "T" and lines[0][19] in "+-"


def test_log_level_option_and_choices(monkeypatch):
    from apriltag_reader import epics_ioc

    monkeypatch.setattr("sys.argv", ["apriltag-ioc", "--camera-id", "x"])
    assert epics_ioc.parse_args().log_level == "INFO"
    monkeypatch.setattr("sys.argv", ["apriltag-ioc", "--camera-id", "x", "--log-level", "LOUD"])
    with pytest.raises(SystemExit):
        epics_ioc.parse_args()


def test_keep_open_camera_events_are_logged(monkeypatch, caplog):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await ioc.enable.write(1)
        await _trigger(ioc, camera, img)
        await _trigger(ioc)  # no frame: timeout releases the camera

    with caplog.at_level("INFO", logger="apriltag_reader"):
        asyncio.run(go())
        ioc.close()
    assert _records(caplog, "opened and streaming")
    assert _records(caplog, "gave no frame, releasing it")
    assert _records(caplog, "closed")


# --- keep-open: the camera is opened when the IOC is enabled, not on the first trigger ---
class _SlowCamera(_FakeCamera):
    """Opening blocks until ``release`` is set, like a camera that takes seconds to start."""

    def __init__(self, frames=()):
        import threading

        super().__init__(frames)
        self.release = threading.Event()
        self.opening = threading.Event()

    def __call__(self, cam_id, exposure_us=None, gain=None):
        self.opening.set()
        self.release.wait(5)
        return super().__call__(cam_id, exposure_us, gain)


async def _wait_for(predicate, seconds=2.0):
    import asyncio

    for _ in range(int(seconds / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


async def _put_enable(ioc, value):
    """Like a client put: run the handler, then store what it returned (the server does this)."""
    from apriltag_reader import epics_ioc

    await ioc.enable.write(await epics_ioc.AprilTagIOC.enable.pvspec.put(ioc, ioc.enable, value))


def test_keep_open_enable_returns_at_once_and_opens_the_camera_in_the_background(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)
    seen = {}

    async def go():
        await _put_enable(ioc, 1)  # must not wait for the open
        seen["right_after_enable"] = (ioc.status.value, camera.opens)
        seen["started_opening"] = await _wait_for(camera.opening.is_set)
        camera.release.set()
        seen["became_ready"] = await _wait_for(lambda: ioc.status.value == "READY")
        seen["opens_before_trigger"] = camera.opens
        await _trigger(ioc, camera, img)

    asyncio.run(go())
    assert seen["right_after_enable"] == ("STARTING", 0)
    assert seen["started_opening"] and seen["became_ready"]
    assert seen["opens_before_trigger"] == 1  # opened by ENABLE, before any trigger
    assert (camera.opens, ioc.status.value) == (1, "OK")  # the trigger did not open it again
    ioc.close()


def test_keep_open_trigger_during_warm_up_waits_for_the_camera(monkeypatch):
    import asyncio
    import threading

    from test_apriltag_runner import render_tag_yawed

    from apriltag_reader import epics_ioc

    img, *_ = render_tag_yawed(0)
    camera = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(camera.opening.is_set)
        threading.Timer(0.1, camera.release.set).start()
        # A real camera keeps streaming once open: the frame arrives after the open completes
        threading.Timer(0.15, camera.queue.put, args=(img,)).start()
        await epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1)

    asyncio.run(go())
    assert (camera.opens, ioc.status.value, ioc.seq.value) == (1, "OK", 1)
    ioc.close()


def test_keep_open_enable_twice_opens_once(monkeypatch):
    import asyncio

    camera = _SlowCamera()
    camera.release.set()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await _put_enable(ioc, 1)
        await _put_enable(ioc, 1)
        await _wait_for(lambda: ioc.status.value == "READY")

    asyncio.run(go())
    assert camera.opens == 1
    ioc.close()


def test_keep_open_failed_warm_up_reports_error_and_the_next_trigger_retries(monkeypatch):
    import asyncio

    from test_apriltag_runner import render_tag_yawed

    img, *_ = render_tag_yawed(0)
    camera = _FakeCamera()
    camera.fail_open = True
    ioc = _keep_open_ioc(monkeypatch, camera)
    seen = {}

    async def go():
        await _put_enable(ioc, 1)
        seen["error"] = await _wait_for(lambda: ioc.status.value == "ERROR")
        camera.fail_open = False  # camera plugged back in
        await _trigger(ioc, camera, img)

    asyncio.run(go())
    assert seen["error"]
    assert (camera.opens, ioc.status.value) == (1, "OK")
    ioc.close()


def test_keep_open_disable_during_warm_up_leaves_the_camera_closed(monkeypatch):
    import asyncio
    import threading

    camera = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, camera)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(camera.opening.is_set)
        threading.Timer(0.1, camera.release.set).start()
        await _put_enable(ioc, 0)  # waits behind the open, then closes it

    asyncio.run(go())
    assert (camera.opens, camera.closes) == (1, 1)
    assert ioc.status.value == "DISABLED"  # the finished warm-up did not claim READY
    ioc.close()


def test_default_mode_enable_does_not_open_the_camera(monkeypatch):
    import asyncio

    from apriltag_reader import epics_ioc

    camera = _FakeCamera()
    monkeypatch.setattr(epics_ioc, "open_stream", camera)
    ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="cam", frame_timeout=0.05)

    async def go():
        await _put_enable(ioc, 1)

    asyncio.run(go())
    assert (camera.opens, ioc.status.value) == (0, "READY")
    ioc.close()
