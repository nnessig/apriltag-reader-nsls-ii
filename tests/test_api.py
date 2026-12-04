"""Tests for the library interface: AprilTagDetector and Tag."""

import cv2
import numpy as np
import pytest
from test_apriltag_runner import TAG_ID, render_tag_yawed

import apriltag_reader
from apriltag_reader import AprilTagDetector, Tag

POSE = {"tag_size": 0.1}


@pytest.fixture
def scene():
    img, f, cx, cy = render_tag_yawed(25.0, z=0.6)
    return img, {"fx": f, "fy": f, "cx": cx, "cy": cy, **POSE}


# ---------- detection ----------


def test_detect_finds_the_tag_without_pose(scene):
    img, _ = scene
    (tag,) = AprilTagDetector().detect(img)
    assert tag.tag_id == TAG_ID
    assert tag.center.shape == (2,) and tag.corners.shape == (4, 2)
    assert tag.decision_margin > 0
    assert not tag.has_pose and tag.translation is None and tag.rotation is None


def test_detect_returns_an_empty_list_for_a_blank_frame():
    assert AprilTagDetector().detect(np.full((240, 320), 200, np.uint8)) == []


def test_detect_accepts_a_color_frame_and_a_single_channel_3d_frame(scene):
    img, _ = scene
    for frame in (cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), img[:, :, None]):
        assert [t.tag_id for t in AprilTagDetector().detect(frame)] == [TAG_ID]


def test_detect_accepts_a_16_bit_frame(scene):
    img, _ = scene
    assert [t.tag_id for t in AprilTagDetector().detect(img.astype(np.uint16) * 257)] == [TAG_ID]


# ---------- pose ----------


def test_do_pose_needs_the_tag_size_and_all_four_intrinsics(scene):
    _, kw = scene
    assert AprilTagDetector(**kw).do_pose
    for missing in ("tag_size", "fx", "fy", "cx", "cy"):
        assert not AprilTagDetector(**{**kw, missing: None}).do_pose


def test_detect_with_pose_recovers_the_known_position(scene):
    img, kw = scene
    (tag,) = AprilTagDetector(**kw).detect(img)
    assert tag.has_pose
    assert tag.translation == pytest.approx([0.0, 0.0, 0.6], abs=0.003)
    assert tag.rotation.shape == (3, 3)


def test_tag_orientation_helpers(scene):
    img, kw = scene
    (tag,) = AprilTagDetector(**kw).detect(img)
    assert np.linalg.norm(tag.quaternion) == pytest.approx(1.0)
    roll, pitch, yaw = tag.rpy_deg
    assert abs(pitch) == pytest.approx(25.0, abs=1.5)


def test_upscale_reports_pixels_of_the_original_frame(scene):
    img, kw = scene
    (plain,) = AprilTagDetector(**kw).detect(img)
    (scaled,) = AprilTagDetector(upscale=1.5, **kw).detect(img)
    assert scaled.center == pytest.approx(plain.center, abs=1.0)
    assert scaled.corners == pytest.approx(plain.corners, abs=1.5)
    assert scaled.translation == pytest.approx(plain.translation, abs=0.005)


# ---------- pose smoothing ----------


def test_a_rejected_outlier_pose_leaves_the_tag_without_a_pose(scene):
    img, kw = scene
    det = AprilTagDetector(pose_window=5, pose_outlier_thresh=0.05, **kw)
    for _ in range(3):
        assert det.detect(img)[0].has_pose
    # A tag far from the recent mean is rejected, but still detected
    far, f, cx, cy = render_tag_yawed(25.0, z=1.2)
    (tag,) = det.detect(far)
    assert tag.tag_id == TAG_ID and not tag.has_pose


def test_detectors_do_not_share_pose_history(scene):
    img, kw = scene
    a = AprilTagDetector(pose_window=3, **kw)
    b = AprilTagDetector(pose_window=3, **kw)
    a.detect(img)
    assert b.pose_filter._history == {}


# ---------- families ----------


def test_the_family_is_checked_when_the_detector_is_made():
    assert AprilTagDetector("tag16h5").families == "tag16h5"
    with pytest.raises(ValueError, match="exactly one"):
        AprilTagDetector("tag36h11,tag16h5")
    with pytest.raises(ValueError, match="unknown tag family"):
        AprilTagDetector("nope")


# ---------- package exports ----------


def test_the_package_exports_the_library_names():
    for name in apriltag_reader.__all__:
        assert hasattr(apriltag_reader, name)
    assert apriltag_reader.AprilTagDetector is AprilTagDetector and apriltag_reader.Tag is Tag
