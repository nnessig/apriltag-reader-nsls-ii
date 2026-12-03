#!/usr/bin/env python3
"""Charuco-based camera calibration, the ``apriltag-calibrate`` command.

It loads the calibration images from the folder given by ``--images-dir``, detects ArUco
markers and interpolates Charuco corners, computes the camera intrinsics (``fx``, ``fy``,
``cx``, ``cy``) and the distortion coefficients, and saves them to a YAML file. The intrinsics
are meant for ``apriltag-runner``, for accurate 6-DoF pose estimation.
"""

import argparse
import glob
import logging
import os
import sys

import cv2
import numpy as np

from apriltag_reader.logging_config import setup_logging

# Named explicitly: __name__ is "__main__" when run with -m, outside the configured hierarchy
logger = logging.getLogger("apriltag_reader.calibration")

# A frame is rejected as degenerate when its detected Charuco corners are (nearly) on one line.
# The ratio of the smaller to the larger singular value of the centered corner coordinates is
# scale-free: a fronto-parallel 4x2 corner grid is ~0.45, one tilted ~72 degrees is ~0.13, a line is ~0.
MIN_SV_RATIO = 0.05
# Also require the corners to spread at least this many pixels (RMS) perpendicular to the main
# direction, so a tiny cluster of noisy points is not mistaken for 2D coverage
MIN_PERP_SPREAD_PX = 1.0


def charuco_geometry_problem(charuco_corners):
    """Say why a set of Charuco corners cannot be used for calibration.

    A frame is rejected when its corners lie (nearly) on one line. The test is scale-free: the
    ratio of the smaller to the larger singular value of the centered corner coordinates must be at
    least ``MIN_SV_RATIO``, and the spread perpendicular to the main direction at least
    ``MIN_PERP_SPREAD_PX`` pixels (RMS).

    Parameters
    ----------
    charuco_corners : array_like
        Detected Charuco corners, in pixels. Any shape that reshapes to (N, 2).

    Returns
    -------
    str or None
        A reason, or None if the corners are usable.
    """
    pts = np.asarray(charuco_corners, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return "fewer than 3 corners"
    # Singular values of the centered points; rank < 2 means collinear
    sv = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
    if sv[0] <= 0:
        return "all corners at the same position"
    ratio = sv[1] / sv[0]
    perp_rms = sv[1] / np.sqrt(len(pts))
    if ratio < MIN_SV_RATIO or perp_rms < MIN_PERP_SPREAD_PX:
        return (
            f"corners are collinear or nearly collinear "
            f"(singular value ratio {ratio:.4f} < {MIN_SV_RATIO}, "
            f"perpendicular spread {perp_rms:.2f} px)"
        )
    return None


def main():
    # Set up command line arguments
    """Entry point of ``apriltag-calibrate``: calibrate a camera from Charuco board images.

    Reads the images in ``--images-dir``, skips frames that cannot be used, computes the camera
    matrix and distortion coefficients, prints the ``--fx --fy --cx --cy`` values for
    ``apriltag-runner`` and saves the result to ``--out``.

    Raises
    ------
    SystemExit
        With status 1 if there are no images, 2 if fewer than 10 usable frames remain, or 3 if
        OpenCV fails to calibrate.
    """
    ap = argparse.ArgumentParser()

    # Folder containing calibration images
    ap.add_argument(
        "--images-dir", default="calibration_images", help="Folder containing calibration images"
    )

    # Output yaml file name for saving calibration results
    ap.add_argument("--out", default="output/camera_charuco_calib.yaml", help="Output YAML file")

    # Optionally show detections while the script runs
    ap.add_argument("--show", action="store_true", help="Show detections while running")

    # Minimum number of detected ArUco markers required to keep a frame
    ap.add_argument(
        "--min-markers",
        type=int,
        default=2,
        help="Minimum detected ArUco markers to accept a frame",
    )

    # Optionally save overlays of rejected frames (useful without a display, e.g. in a container)
    ap.add_argument(
        "--debug-dir",
        default=None,
        help="Folder to save detection overlays of rejected frames (created if missing)",
    )

    # Board settings. The defaults match the board in the README (made with calib.io). Pass these
    # if your printed board is different. They must match the printed board exactly.
    ap.add_argument(
        "--squares-x",
        type=int,
        default=5,
        help="Squares ACROSS the board (columns), counted with the markers upright (default 5)",
    )
    ap.add_argument(
        "--squares-y",
        type=int,
        default=3,
        help="Squares DOWN the board (rows), counted with the markers upright (default 3)",
    )
    ap.add_argument(
        "--square-length-mm",
        type=float,
        default=5.0,
        help="Side of one printed square in millimeters (default 5)",
    )
    ap.add_argument(
        "--marker-length-mm",
        type=float,
        default=3.5,
        help="Side of one marker inside a white square in millimeters (default 3.5)",
    )
    ap.add_argument(
        "--dictionary",
        default="DICT_4X4_50",
        help="ArUco dictionary of the markers, an OpenCV DICT_ name (default DICT_4X4_50)",
    )

    ap.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default INFO)",
    )
    ap.add_argument(
        "--log-file",
        default=None,
        help="Also write logs to this file (rotated at 10 MB, 5 old files kept)",
    )
    args = ap.parse_args()
    setup_logging(args.log_level, args.log_file)

    # Check the board settings before doing any work
    if args.squares_x < 2 or args.squares_y < 2:
        ap.error("--squares-x and --squares-y must each be at least 2")
    if args.square_length_mm <= 0 or args.marker_length_mm <= 0:
        ap.error("--square-length-mm and --marker-length-mm must be positive")
    if args.marker_length_mm >= args.square_length_mm:
        ap.error("--marker-length-mm must be smaller than --square-length-mm")
    dict_id = getattr(cv2.aruco, args.dictionary, None)
    if not args.dictionary.startswith("DICT_") or not isinstance(dict_id, int):
        ap.error(f"unknown --dictionary {args.dictionary}, use an OpenCV name such as DICT_4X4_50")

    squares_x = args.squares_x
    squares_y = args.squares_y
    square_length_m = args.square_length_mm / 1000.0
    marker_length_m = args.marker_length_mm / 1000.0
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)

    # Create the Charuco board object from those settings
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length_m, marker_length_m, dictionary
    )

    # Automatically load all png/jpg/jpeg images from the selected images folder
    images_dir = os.path.abspath(args.images_dir)
    img_paths = sorted(
        glob.glob(os.path.join(images_dir, "*.png"))
        + glob.glob(os.path.join(images_dir, "*.jpg"))
        + glob.glob(os.path.join(images_dir, "*.jpeg"))
    )

    # Stop immediately if no images were found
    if not img_paths:
        logger.error("No images found in folder: %s", images_dir)
        sys.exit(1)

    # These lists will store all valid detected Charuco corners and ids across every accepted image
    all_charuco_corners = []
    all_charuco_ids = []

    # File names of the accepted frames, in the same order as the lists above
    accepted_names = []

    # Will store image size once we read the first valid image
    image_size = None

    # Number of frames that were good enough to keep
    kept = 0

    # Frames that were skipped: (file name, reason category)
    rejected_frames = []

    def reject(path, category, detail):
        name = os.path.basename(path)
        logger.warning("Skipping %s: %s", name, detail)
        rejected_frames.append((name, category))

    # Save an overlay of a rejected frame to --debug-dir (red = Charuco corners that were found)
    def save_debug(path, img, corners, ids, charuco_corners=None, charuco_ids=None):
        if args.debug_dir is None:
            return
        os.makedirs(args.debug_dir, exist_ok=True)
        vis = img.copy()
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        if charuco_ids is not None and charuco_corners is not None and len(charuco_ids) > 0:
            cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids, (0, 0, 255))
        out_path = os.path.join(args.debug_dir, os.path.basename(path) + ".png")
        if cv2.imwrite(out_path, vis):
            logger.info("Debug overlay saved: %s", out_path)
        else:
            logger.warning("Could not write debug overlay: %s", out_path)

    # Check whether this OpenCV build uses the newer ArucoDetector API
    use_new_api = hasattr(cv2.aruco, "ArucoDetector")
    if use_new_api:
        # New detector setup
        detector_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
    else:
        # Older detector setup
        detector_params = cv2.aruco.DetectorParameters_create()

    # Check whether this OpenCV build has the newer CharucoDetector API
    use_charuco_detector = hasattr(cv2.aruco, "CharucoDetector")
    charuco_detector = None
    if use_charuco_detector:
        try:
            # Try to create the Charuco detector
            charuco_detector = cv2.aruco.CharucoDetector(board)
        except Exception:
            # If that fails, fall back to older interpolation method
            charuco_detector = None

    # Older OpenCV versions may use interpolateCornersCharuco instead
    has_interpolate = hasattr(cv2.aruco, "interpolateCornersCharuco")

    # If neither CharucoDetector nor interpolateCornersCharuco exists, calibration cannot continue
    if charuco_detector is None and not has_interpolate:
        raise RuntimeError(
            "cv2.aruco missing CharucoDetector and interpolateCornersCharuco; install an opencv-contrib build."
        )

    # Go image by image through the folder
    for p in img_paths:
        # Load image in color
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            reject(p, "could not read image", "could not read image file")
            continue

        # Convert to grayscale for marker detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Save image size from the first successfully read image
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])  # (w, h)

        # Every frame must match that size, otherwise the intrinsics would be inconsistent
        this_size = (gray.shape[1], gray.shape[0])
        if this_size != image_size:
            reject(
                p,
                "image size mismatch",
                f"image is {this_size[0]}x{this_size[1]}, expected {image_size[0]}x{image_size[1]} "
                "(size of the first readable image)",
            )
            save_debug(p, img, None, None)
            continue

        # Detect ArUco markers in the image
        if use_new_api:
            corners, ids, rejected = detector.detectMarkers(gray)
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(
                gray, dictionary, parameters=detector_params
            )

        # Skip frame if not enough markers were found
        if ids is None or len(ids) < args.min_markers:
            n_markers = 0 if ids is None else len(ids)
            reject(
                p,
                "too few ArUco markers",
                f"{n_markers} ArUco markers detected, need at least {args.min_markers}",
            )
            save_debug(p, img, corners, ids)
            if args.show:
                cv2.imshow("charuco", img)
                cv2.waitKey(30)
            continue

        # Try to refine the marker detections using the known board layout (this can improve detection accuracy)
        try:
            cv2.aruco.refineDetectedMarkers(gray, board, corners, ids, rejectedCorners=rejected)
        except Exception:
            pass

        # Now convert/refine marker detections into Charuco corners
        if charuco_detector is not None:
            try:
                # Newer API directly detects board corners
                charuco_corners, charuco_ids, _, _ = charuco_detector.detectBoard(gray)
            except Exception:
                charuco_corners, charuco_ids = None, None
        else:
            # Older API interpolates Charuco corners from marker detections
            retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                markerCorners=corners, markerIds=ids, image=gray, board=board
            )

        # Need at least 4 Charuco corners for a frame to be useful
        if charuco_ids is None or charuco_corners is None or len(charuco_ids) < 4:
            n_corners = 0 if charuco_ids is None else len(charuco_ids)
            reject(
                p,
                "too few Charuco corners",
                f"{n_corners} Charuco corners detected, need at least 4",
            )
            save_debug(p, img, corners, ids, charuco_corners, charuco_ids)
            if args.show:
                # show detected markers even if the frame was rejected
                vis = img.copy()
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                cv2.imshow("charuco", vis)
                cv2.waitKey(30)
            continue

        # Reject frames whose corners do not span two dimensions (e.g. all on one row), since
        # they make OpenCV's initial intrinsics estimate fail
        problem = charuco_geometry_problem(charuco_corners)
        if problem is not None:
            reject(
                p,
                "collinear Charuco corners",
                f"{len(charuco_ids)} Charuco corners detected, {problem}",
            )
            save_debug(p, img, corners, ids, charuco_corners, charuco_ids)
            if args.show:
                vis = img.copy()
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids, (0, 0, 255))
                cv2.imshow("charuco", vis)
                cv2.waitKey(30)
            continue

        # Keep this frame's Charuco detections for calibration later
        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)
        accepted_names.append(os.path.basename(p))
        kept += 1

        # Optionally show the accepted detections
        if args.show:
            vis = img.copy()
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids, (0, 255, 0))
            cv2.imshow("charuco", vis)
            cv2.waitKey(30)

    # Clean up any OpenCV windows if visualization was enabled
    if args.show:
        cv2.destroyAllWindows()

    # Summary of what happened to every image
    print("\n=== Frame Validation Summary ===")
    print(f"Images processed: {len(img_paths)}")
    print(f"Accepted frames: {kept}")
    print(f"Rejected frames: {len(rejected_frames)}")
    reasons = {}
    for _, category in rejected_frames:
        reasons[category] = reasons.get(category, 0) + 1
    for category, count in sorted(reasons.items()):
        print(f"  {count} x {category}")

    # Require at least some reasonable number of good frames
    # 10 is bare minimum here, but 25-40 is preferred
    if kept < 10:
        logger.error("Only kept %d good frames. Need ~10+ (prefer 25-40).", kept)
        logger.error(
            "%d of %d images were rejected (see WARNING lines above). Capture more sharp, "
            "well-lit views of the full board at varied tilts and positions.",
            len(rejected_frames),
            len(img_paths),
        )
        sys.exit(2)

    # Calibration settings
    flags = 0
    K_init = None
    D_init = None

    # Run Charuco calibration
    # Newer OpenCV has an extended version that also returns extra stats
    def calibrate(charuco_corners_list, charuco_ids_list):
        if hasattr(cv2.aruco, "calibrateCameraCharucoExtended"):
            rms, K, D, rvecs, tvecs, stdI, stdE, perViewErrors = (
                cv2.aruco.calibrateCameraCharucoExtended(
                    charucoCorners=charuco_corners_list,
                    charucoIds=charuco_ids_list,
                    board=board,
                    imageSize=image_size,
                    cameraMatrix=K_init,
                    distCoeffs=D_init,
                    flags=flags,
                )
            )
            return rms, K, D, perViewErrors
        # Older version returns only the main calibration outputs
        rms, K, D, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
            charucoCorners=charuco_corners_list,
            charucoIds=charuco_ids_list,
            board=board,
            imageSize=image_size,
            cameraMatrix=K_init,
            distCoeffs=D_init,
            flags=flags,
        )
        return rms, K, D, None

    try:
        rms, K, D, per_view_errors = calibrate(all_charuco_corners, all_charuco_ids)
    except cv2.error as e:
        # Only OpenCV calibration failures are handled here; anything else propagates
        counts = [len(c) for c in all_charuco_corners]
        logger.error("OpenCV calibration failed: %s", e)
        logger.error(
            "Frames used: %d, image size: %dx%d, Charuco corners per frame: "
            "min %d, max %d, mean %.1f",
            kept,
            image_size[0],
            image_size[1],
            min(counts),
            max(counts),
            sum(counts) / len(counts),
        )

        # Diagnostic only: retry with each frame left out to point at a likely culprit
        logger.error("Retrying with each frame left out (nothing is deleted):")
        fixes = []
        for i, name in enumerate(accepted_names):
            try:
                calibrate(
                    all_charuco_corners[:i] + all_charuco_corners[i + 1 :],
                    all_charuco_ids[:i] + all_charuco_ids[i + 1 :],
                )
            except cv2.error:
                continue
            fixes.append(name)
        if fixes:
            logger.error(
                "Calibration succeeds when any one of these is left out: %s", ", ".join(fixes)
            )
        else:
            logger.error("No single frame removal fixes it; several frames may be bad.")
        logger.error(
            "Re-run with --show or --debug-dir to inspect detections, then remove or retake "
            "the offending images."
        )
        sys.exit(3)

    # Extract intrinsic parameters from camera matrix
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    # Print summary of calibration result
    print("\n=== Calibration Result ===")
    print(f"Kept frames: {kept} / {len(img_paths)}")
    print(f"RMS reprojection error: {rms:.4f} pixels")
    print("K (camera matrix):\n", K)
    print("D (dist coeffs):\n", D.reshape(-1))

    # Print intrinsics in a format that can be pasted into the AprilTag runner
    print("\nUse these in AprilTag runner:")
    print(f"  --fx {fx:.6f} --fy {fy:.6f} --cx {cx:.6f} --cy {cy:.6f}")
    print(f"Image size used: {image_size[0]}x{image_size[1]} (WxH)")

    # Per-frame reprojection error, so frames that fit badly stand out (marked with <--)
    if per_view_errors is not None:
        errs = np.asarray(per_view_errors, dtype=np.float64).reshape(-1)
        median_err = float(np.median(errs))
        print("\n=== Per-frame reprojection error (pixels) ===")
        for name, err in zip(accepted_names, errs, strict=True):
            flag = "  <-- high" if err > 2 * median_err and err > 1.0 else ""
            print(f"  {name}: {err:.4f}{flag}")

    # Save calibration result to yaml file
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fs = cv2.FileStorage(args.out, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("camera_matrix", K)
    fs.write("dist_coeffs", D)
    fs.write("rms", float(rms))
    fs.release()

    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
