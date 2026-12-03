import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = "apriltag_reader.calibration"
# The package is imported from src/, as pytest does through pythonpath
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
DEMO_IMAGES = ROOT / "demo_resources" / "demo_calibration_images"


# Standardizes how the script is run in all downstream tests and that non-zero exit codes don't crash pytest
def run_calibration(images_dir, out):
    return subprocess.run(
        [sys.executable, "-m", MODULE, "--images-dir", str(images_dir), "--out", str(out)],
        env=ENV,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


# Validates the entire calibration pipeline end-to-end
def test_calibration_on_demo_images(tmp_path):
    out = tmp_path / "calib.yaml"
    result = run_calibration(DEMO_IMAGES, out)

    assert result.returncode == 0, result.stderr
    match = re.search(r"Kept frames: (\d+) / (\d+)", result.stdout)
    assert match, result.stdout
    assert int(match.group(1)) >= 10

    # The printed intrinsics are what users paste into apriltag_runner.py.
    assert re.search(r"--fx \S+ --fy \S+ --cx \S+ --cy \S+", result.stdout)

    fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_READ)
    camera_matrix = fs.getNode("camera_matrix").mat()
    assert camera_matrix.shape == (3, 3)
    assert camera_matrix[0, 0] > 0
    assert camera_matrix[1, 1] > 0
    assert fs.getNode("image_width").real() > 0
    assert fs.getNode("image_height").real() > 0
    assert fs.getNode("rms").real() > 0
    dist_coeffs = fs.getNode("dist_coeffs").mat()
    assert dist_coeffs is not None
    assert dist_coeffs.size >= 4
    fs.release()


# Enforces proper fail-fast behavior instead of silently producing junk files
def test_empty_folder_exits_with_error(tmp_path):
    result = run_calibration(tmp_path, tmp_path / "calib.yaml")
    assert result.returncode == 1
    assert "No images found" in result.stderr


# Checks that non-image files do not crash calibration
def test_non_image_files_are_ignored(tmp_path):
    (tmp_path / "readme.txt").write_text("hello world")
    (tmp_path / "data.bin").write_bytes(b"\x00\x01\x02")

    result = run_calibration(tmp_path, tmp_path / "calib.yaml")

    assert result.returncode == 1
    assert "No images found" in result.stderr


# Ensures the script distinguishes between no input images, and images that exist but are unsuitable for calibration
def test_too_few_good_frames_exits_with_error(tmp_path):
    blank = np.full((200, 200, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(tmp_path / "blank.png"), blank)

    result = run_calibration(tmp_path, tmp_path / "calib.yaml")

    assert result.returncode == 2
    assert "Only kept 0 good frames" in result.stderr


# Checks that the --min-markers threshold is enforced
def test_min_markers_threshold_rejects_frames(tmp_path):
    # Create a completely blank image that cannot contain any calibration markers
    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "blank.png"), blank)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            "--images-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "calib.yaml"),
            "--min-markers",
            "50",  # impossible threshold
        ],
        env=ENV,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode != 0
    assert "Only kept" in result.stderr


# Ensures that when tests are run that the printed text includes all documented CLI flags
@pytest.mark.parametrize("flag", ["--images-dir", "--out", "--show", "--min-markers"])
def test_help_lists_documented_flags(flag):
    result = subprocess.run(
        [sys.executable, "-m", MODULE, "--help"],
        env=ENV,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert flag in result.stdout


# Renders the script's Charuco board (5x3, 5 mm squares, DICT_4X4_50) through a known
# pinhole camera from several poses, so the recovered intrinsics can be checked
# against ground truth instead of only checking that the script runs.
TRUE_K = (1500.0, 1500.0, 640.0, 480.0)  # fx, fy, cx, cy
IMAGE_SIZE = (1280, 960)
SQUARE_M = 0.005


def make_synthetic_calibration_images(out_dir, count=16, seed=0):
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = TRUE_K
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((5, 3), SQUARE_M, 0.0035, dictionary)
    tex = board.generateImage((1000, 600), marginSize=0, borderBits=1)
    th, tw = tex.shape
    half_w, half_h = 5 * SQUARE_M / 2, 3 * SQUARE_M / 2
    obj = np.float32(
        [[-half_w, -half_h, 0], [half_w, -half_h, 0], [half_w, half_h, 0], [-half_w, half_h, 0]]
    )
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    for i in range(count):
        rvec = np.array(
            [
                rng.uniform(-0.6, 0.6),
                rng.uniform(-0.6, 0.6),
                rng.uniform(-0.5, 0.5),
            ]
        )
        tvec = np.array(
            [rng.uniform(-0.005, 0.005), rng.uniform(-0.004, 0.004), rng.uniform(0.09, 0.14)]
        )
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        H = cv2.getPerspectiveTransform(src, pts.reshape(4, 2).astype(np.float32))
        img = cv2.warpPerspective(tex, H, IMAGE_SIZE, flags=cv2.INTER_AREA, borderValue=200)
        cv2.imwrite(str(out_dir / f"synthetic_{i:02d}.png"), img)


# Recovered intrinsics must match the camera the images were rendered with
def test_calibration_recovers_known_intrinsics(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    make_synthetic_calibration_images(images)
    out = tmp_path / "calib.yaml"

    result = run_calibration(images, out)
    assert result.returncode == 0, result.stderr

    fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    rms = fs.getNode("rms").real()
    fs.release()

    fx, fy, cx, cy = TRUE_K
    assert K[0, 0] == pytest.approx(fx, rel=0.03)
    assert K[1, 1] == pytest.approx(fy, rel=0.03)
    # The principal point is much less well constrained than focal length: the script
    # fits free distortion from a small board, which trades off against cx/cy. Synthetic
    # runs land 20-40 px off, so this only guards against gross errors.
    assert K[0, 2] == pytest.approx(cx, abs=60)
    assert K[1, 2] == pytest.approx(cy, abs=60)
    assert rms < 1.0


# The 4x2 interior Charuco corners of the 5x3 board, as a flat (undistorted) pixel grid
def grid_corners(step=80.0, origin=(400.0, 400.0)):
    return np.array(
        [[origin[0] + i * step, origin[1] + j * step] for j in range(2) for i in range(4)],
        dtype=np.float32,
    ).reshape(-1, 1, 2)


# Imported lazily so the module's cv2 import stays out of collection errors
def geometry_problem(corners):
    from apriltag_reader.calibration import charuco_geometry_problem

    return charuco_geometry_problem(corners)


# A well-distributed frame must pass
def test_geometry_accepts_well_distributed_corners():
    assert geometry_problem(grid_corners()) is None


# Valid tilted/perspective views (strong foreshortening) must not be rejected
def test_geometry_accepts_strongly_tilted_board():
    pts = grid_corners().reshape(-1, 2)
    # Squash one axis to 30% (roughly a 72 degree tilt) and add a shear
    pts = (pts - pts.mean(axis=0)) * np.array([1.0, 0.3]) + pts.mean(axis=0)
    pts[:, 0] += 0.3 * (pts[:, 1] - pts[:, 1].mean())
    assert geometry_problem(pts.astype(np.float32)) is None


# Four corners on one row, as in the failing frame
def test_geometry_rejects_four_collinear_corners():
    pts = grid_corners()[:4]
    assert "collinear" in geometry_problem(pts)


# Sub-pixel jitter around a line is still degenerate
def test_geometry_rejects_nearly_collinear_corners():
    rng = np.random.default_rng(1)
    pts = grid_corners()[:4].reshape(-1, 2)
    pts[:, 1] += rng.normal(0, 0.2, size=4)
    assert "collinear" in geometry_problem(pts.astype(np.float32))


# Too few corners are rejected, whether by count or by geometry
def test_geometry_rejects_too_few_corners():
    assert geometry_problem(grid_corners()[:2]) is not None


# Dataset with good frames plus a frame showing only a single row of the board:
# the bad frame is skipped and calibration still produces the YAML
def test_dataset_with_invalid_frame_is_skipped(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    make_synthetic_calibration_images(images)

    # Frame-on-a-line: board partially covered so only one row of corners remains
    good = cv2.imread(str(images / "synthetic_00.png"), cv2.IMREAD_GRAYSCALE)
    bad = good.copy()
    ys, xs = np.nonzero(good < 100)
    bad[int(np.median(ys)) + 3 :, :] = 200
    cv2.imwrite(str(images / "bad_partial.png"), bad)

    out = tmp_path / "calib.yaml"
    result = run_calibration(images, out)

    assert result.returncode == 0, result.stderr
    assert "Skipping bad_partial.png" in result.stderr
    assert "Rejected frames: 1" in result.stdout
    assert "Accepted frames: 16" in result.stdout
    assert "Images processed: 17" in result.stdout

    fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_READ)
    assert fs.getNode("camera_matrix").mat().shape == (3, 3)
    fs.release()
    assert (images / "bad_partial.png").exists()  # never deleted


# Too few valid frames after rejection gives an actionable error, not an OpenCV crash
def test_not_enough_valid_frames_message(tmp_path):
    blank = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "blank.png"), blank)
    result = run_calibration(tmp_path, tmp_path / "calib.yaml")
    assert result.returncode == 2
    assert "Rejected frames: 1" in result.stdout
    assert "Capture more" in result.stderr


# A frame with a different resolution is skipped instead of corrupting the dataset
def test_image_size_mismatch_is_skipped(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    make_synthetic_calibration_images(images)
    odd = cv2.imread(str(images / "synthetic_05.png"))
    cv2.imwrite(str(images / "zz_small.png"), cv2.resize(odd, (640, 480)))

    result = run_calibration(images, tmp_path / "calib.yaml")

    assert result.returncode == 0, result.stderr
    assert "Skipping zz_small.png: image is 640x480, expected 1280x960" in result.stderr
    assert "1 x image size mismatch" in result.stdout


# Per-frame errors are listed by file name
def test_per_frame_errors_are_printed(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    make_synthetic_calibration_images(images)

    result = run_calibration(images, tmp_path / "calib.yaml")

    assert result.returncode == 0, result.stderr
    assert "Per-frame reprojection error" in result.stdout
    assert re.search(r"synthetic_00\.png: \d+\.\d+", result.stdout)


# --debug-dir writes an overlay for rejected frames only
def test_debug_dir_saves_rejected_overlays(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    make_synthetic_calibration_images(images)
    odd = cv2.imread(str(images / "synthetic_05.png"))
    cv2.imwrite(str(images / "zz_small.png"), cv2.resize(odd, (640, 480)))
    debug = tmp_path / "debug"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            "--images-dir",
            str(images),
            "--out",
            str(tmp_path / "calib.yaml"),
            "--debug-dir",
            str(debug),
        ],
        env=ENV,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in debug.iterdir()) == ["zz_small.png.png"]


# If OpenCV still fails, the leave-one-out retry names the frame that breaks calibration.
# Run in-process so calibrateCameraCharucoExtended can be made to fail for one chosen frame.
def test_calibration_failure_reports_culprit_frame(tmp_path, monkeypatch, caplog):
    from apriltag_reader import calibration

    images = tmp_path / "images"
    images.mkdir()
    make_synthetic_calibration_images(images)
    original = cv2.aruco.calibrateCameraCharucoExtended
    state = {}

    def failing(charucoCorners, **kwargs):
        state.setdefault("bad", charucoCorners[3])  # 4th accepted frame: synthetic_03.png
        if any(c is state["bad"] for c in charucoCorners):
            raise cv2.error("simulated initIntrinsicParams2D failure")
        return original(charucoCorners=charucoCorners, **kwargs)

    monkeypatch.setattr(cv2.aruco, "calibrateCameraCharucoExtended", failing)
    monkeypatch.setattr(
        sys,
        "argv",
        ["apriltag-calibrate", "--images-dir", str(images), "--out", str(tmp_path / "c.yaml")],
    )

    with pytest.raises(SystemExit) as exc:
        calibration.main()

    # main() sets up logging on stderr, which capsys does not see, so read the log records
    err = caplog.text
    assert exc.value.code == 3
    assert "simulated initIntrinsicParams2D failure" in err
    assert "Calibration succeeds when any one of these is left out: synthetic_03.png" in err
    assert not (tmp_path / "c.yaml").exists()
