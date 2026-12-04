"""Tests for PoseFilter, the smoothing filter that keeps its own history."""

import numpy as np
import pytest

from apriltag_reader import pose
from apriltag_reader.pose import PoseFilter


@pytest.fixture(autouse=True)
def clean_module_history():
    pose._POSE_HISTORY.clear()
    pose._POSE_REJECTS.clear()
    yield
    pose._POSE_HISTORY.clear()
    pose._POSE_REJECTS.clear()


def z(value):
    return np.array([0.0, 0.0, value])


def test_default_filter_returns_the_pose_unchanged():
    t = z(2.0)
    assert PoseFilter().update(1, t) is t


def test_mean_over_the_window():
    f = PoseFilter(window=2)
    f.update(1, z(1.0))
    assert f.update(1, z(3.0)) == pytest.approx(z(2.0))


def test_median_and_last():
    median, last = PoseFilter(window=3, average="median"), PoseFilter(window=3, average="last")
    for value in (1.0, 9.0, 2.0):
        m, la = median.update(1, z(value)), last.update(1, z(value))
    assert m == pytest.approx(z(2.0))
    assert la == pytest.approx(z(2.0))


def test_tags_are_tracked_independently():
    f = PoseFilter(window=3)
    f.update(1, z(1.0))
    assert f.update(2, z(9.0)) == pytest.approx(z(9.0))


def test_an_outlier_is_rejected_and_the_next_good_pose_is_kept():
    f = PoseFilter(window=5, outlier_thresh=0.05)
    for _ in range(3):
        f.update(1, z(1.0))
    assert f.update(1, z(3.0)) is None
    assert f.update(1, z(1.0)) == pytest.approx(z(1.0))


def test_history_restarts_when_every_recent_pose_is_an_outlier():
    f = PoseFilter(window=3, outlier_thresh=0.05)
    outputs = [f.update(1, z(5.0))] + [f.update(1, z(1.0)) for _ in range(4)]
    assert outputs[-1] == pytest.approx(z(1.0))


def test_reset_forgets_the_history():
    f = PoseFilter(window=3)
    f.update(1, z(1.0))
    f.reset()
    assert f.update(1, z(9.0)) == pytest.approx(z(9.0))


def test_two_filters_do_not_share_history():
    a, b = PoseFilter(window=3), PoseFilter(window=3)
    a.update(1, z(1.0))
    assert b.update(1, z(9.0)) == pytest.approx(z(9.0))


def test_a_filter_does_not_touch_the_module_history():
    PoseFilter(window=3).update(1, z(1.0))
    assert pose._POSE_HISTORY == {}
    assert pose._POSE_REJECTS == {}


def test_filter_pose_and_posefilter_agree():
    from types import SimpleNamespace

    args = SimpleNamespace(pose_window=3, pose_outlier_thresh=0.05, pose_average="median")
    f = PoseFilter(3, 0.05, "median")
    for value in (1.0, 1.01, 4.0, 1.02, 0.99, 1.0):
        expected = pose.filter_pose(7, z(value), args)
        got = f.update(7, z(value))
        if expected is None:
            assert got is None
        else:
            assert got == pytest.approx(expected)
