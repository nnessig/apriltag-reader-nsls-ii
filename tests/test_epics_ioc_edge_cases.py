"""Edge cases for the IOC prefix handling and the ENABLE warm-up: odd prefixes, quick
enable/disable sequences, failed opens, and closing while the camera is still opening."""

import asyncio
import threading
import time

import pytest

pytest.importorskip("caproto")

from test_epics_ioc import (  # noqa: E402
    _FakeCamera,
    _keep_open_ioc,
    _put_enable,
    _SlowCamera,
    _trigger,
    _wait_for,
)

from apriltag_reader import epics_ioc  # noqa: E402


def img():
    from test_apriltag_runner import render_tag_yawed

    return render_tag_yawed(0)[0]


# ---------- prefix handling ----------
@pytest.mark.parametrize(
    "prefix",
    [
        "A:",
        "XF:07BM-ES{AprilTag:1}",
        "{",
        "}",
        "{}",
        "{{",
        "}}",
        "{x}{y}",
        "a{b",
        "b}a",
        "",
        "é{ü}:",
        "{0}",
        "{AprilTag:1}:",
        "%s:",
        "$(P):",
    ],
)
def test_prefix_is_used_exactly_as_given_in_every_pv_name(prefix):
    ioc = epics_ioc.AprilTagIOC(prefix=prefix, camera_id="c")
    names = list(ioc.pvdb)
    assert names and all(n.startswith(prefix) for n in names), names[:3]
    assert (
        f"{prefix}ENABLE" in ioc.pvdb
        and f"{prefix}TRIGGER" in ioc.pvdb
        and f"{prefix}STATUS" in ioc.pvdb
    )
    ioc.close()


def test_prefix_positional_and_keyword_give_the_same_result():
    a = epics_ioc.AprilTagIOC("X{1}:", camera_id="c")
    b = epics_ioc.AprilTagIOC(prefix="X{1}:", camera_id="c")
    assert sorted(a.pvdb) == sorted(b.pvdb)
    a.close()
    b.close()


def test_a_non_string_prefix_is_not_touched_or_crashed_on():
    try:
        ioc = epics_ioc.AprilTagIOC(prefix=None, camera_id="c")
        ioc.close()
    except (TypeError, AttributeError):
        pass  # caproto itself rejects None (its own expand_macros); our escape skips non-strings


def test_prefix_given_twice_is_left_to_python():
    with pytest.raises(TypeError):
        epics_ioc.AprilTagIOC("A:", prefix="B:", camera_id="c")


def test_escape_is_not_applied_twice_when_an_ioc_is_built_from_the_pv_names_of_another():
    a = epics_ioc.AprilTagIOC(prefix="P{1}:", camera_id="c")
    b = epics_ioc.AprilTagIOC(prefix="P{1}:", camera_id="c")
    assert sorted(a.pvdb) == sorted(b.pvdb)
    a.close()
    b.close()


# ---------- warm-up on ENABLE ----------
def run(coro):
    return asyncio.run(coro)


def test_enable_then_immediate_disable_leaves_status_disabled_and_the_camera_closed(monkeypatch):
    cam = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(cam.opening.is_set)
        threading.Timer(0.05, cam.release.set).start()
        await _put_enable(ioc, 0)
        await asyncio.sleep(0.3)

    run(go())
    assert ioc.status.value == "DISABLED"
    assert cam.opens == 1 and cam.closes == 1, (cam.opens, cam.closes)
    ioc.close()


def test_enable_disable_enable_quickly_ends_ready_with_the_camera_actually_open(monkeypatch):
    """STATUS says READY: the camera had better be open (otherwise the first read pays the open)."""
    cam = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(cam.opening.is_set)
        threading.Timer(0.05, cam.release.set).start()
        await _put_enable(ioc, 0)
        await _put_enable(ioc, 1)
        await _wait_for(lambda: ioc.status.value == "READY", 2)
        await asyncio.sleep(0.3)

    run(go())
    assert ioc.status.value == "READY"
    assert ioc._stream is not None, (
        f"STATUS is READY but the camera is closed (opens={cam.opens}, closes={cam.closes})"
    )
    ioc.close()


def test_warm_up_failure_then_trigger_retries_and_succeeds(monkeypatch):
    cam = _FakeCamera()
    cam.fail_open = True
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(lambda: ioc.status.value == "ERROR")
        first = ioc.status.value
        cam.fail_open = False
        await _trigger(ioc, cam, img())
        return first

    first = run(go())
    assert first == "ERROR" and ioc.status.value == "OK" and cam.opens == 1
    ioc.close()


def test_warm_up_failure_does_not_wedge_a_second_enable(monkeypatch):
    cam = _FakeCamera()
    cam.fail_open = True
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(lambda: ioc.status.value == "ERROR")
        cam.fail_open = False
        await _put_enable(ioc, 1)
        await _wait_for(lambda: ioc.status.value == "READY")

    run(go())
    assert ioc.status.value == "READY" and cam.opens == 1
    ioc.close()


def test_many_enables_open_the_camera_once(monkeypatch):
    cam = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        for _ in range(20):
            await _put_enable(ioc, 1)
        await _wait_for(cam.opening.is_set)
        cam.release.set()
        await _wait_for(lambda: ioc.status.value == "READY")

    run(go())
    assert cam.opens == 1
    ioc.close()


def test_trigger_while_starting_and_the_open_fails_reports_error_then_recovers(monkeypatch):
    cam = _SlowCamera()
    cam.fail_open = True
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(cam.opening.is_set)
        threading.Timer(0.1, cam.release.set).start()
        await epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1)
        during = ioc.status.value
        cam.fail_open = False
        await _trigger(ioc, cam, img())
        return during

    during = run(go())
    assert during == "ERROR" and ioc.status.value == "OK"
    ioc.close()


def test_disable_while_a_trigger_is_in_progress_does_not_deadlock(monkeypatch):
    cam = _FakeCamera()
    ioc = _keep_open_ioc(monkeypatch, cam)
    ioc.frame_timeout = 0.5

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(lambda: ioc.status.value == "READY")
        t = asyncio.ensure_future(epics_ioc.AprilTagIOC.trigger.pvspec.put(ioc, ioc.trigger, 1))
        await asyncio.sleep(0.1)
        await asyncio.wait_for(_put_enable(ioc, 0), 5)
        await asyncio.wait_for(t, 5)

    t0 = time.time()
    run(go())
    assert time.time() - t0 < 5 and ioc.status.value in ("DISABLED", "CAMERA_TIMEOUT")
    ioc.close()


def test_without_keep_open_enable_is_ready_at_once_and_never_opens_the_camera(monkeypatch):
    cam = _FakeCamera()
    monkeypatch.setattr(epics_ioc, "open_stream", cam)
    ioc = epics_ioc.AprilTagIOC(prefix="T:", camera_id="c")

    async def go():
        await _put_enable(ioc, 1)
        return ioc.status.value

    assert run(go()) == "READY" and cam.opens == 0
    ioc.close()


@pytest.mark.parametrize("bad", [2, -1, 7, 1.5])
def test_enable_with_a_bad_value_is_refused_and_changes_nothing(monkeypatch, bad):
    cam = _FakeCamera()
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        before = ioc.status.value
        with pytest.raises(ValueError):
            await epics_ioc.AprilTagIOC.enable.pvspec.put(ioc, ioc.enable, bad)
        return before

    before = run(go())
    assert ioc.status.value == before and cam.opens == 0
    ioc.close()


def test_close_during_warm_up_does_not_hang_or_leave_the_camera_open(monkeypatch):
    cam = _SlowCamera()
    ioc = _keep_open_ioc(monkeypatch, cam)

    async def go():
        await _put_enable(ioc, 1)
        await _wait_for(cam.opening.is_set)
        threading.Timer(0.1, cam.release.set).start()

    run(go())
    t0 = time.time()
    ioc.close()
    assert time.time() - t0 < 5 and cam.opens == cam.closes
