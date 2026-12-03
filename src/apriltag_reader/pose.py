"""Pose math and temporal pose filtering."""

import math

import numpy as np


def rotation_matrix_to_rpy(R):
    """Convert a rotation matrix to roll, pitch and yaw.

    Parameters
    ----------
    R : array_like, shape (3, 3)
        Rotation matrix.

    Returns
    -------
    roll, pitch, yaw : float
        Angles in radians.

    Notes
    -----
    Uses the ZYX convention, ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``. At a pitch of about
    +/-90 degrees roll and yaw cannot be told apart, so everything is put in roll and yaw is 0.
    Roll near +/-180 degrees can jump between the two signs.
    """
    # Convert a rotation matrix to (roll, pitch, yaw) in radians using the ZYX
    # convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])

    if sy >= 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        # Gimbal lock (pitch near +/-90 deg): roll and yaw are not separable,
        # so fold everything into roll and report yaw as zero
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    pitch = math.atan2(-R[2, 0], sy)

    return roll, pitch, yaw


def pose_strings(det, K, tag_size):
    """Describe the pose of one detection as a line of text.

    Parameters
    ----------
    det : object
        A detection from `detect_tags` made with ``do_pose=True``. It needs ``tag_id``,
        ``pose_t`` (translation, meters) and ``pose_R`` (3 by 3 rotation matrix).
    K : object
        Not used.
    tag_size : object
        Not used.

    Returns
    -------
    str
        A line of the form ``ID <id>: t=[x,y,z] m, rpy=[roll,pitch,yaw] deg``, with the
        translation in meters and the angles in degrees.
    """
    # Convert a detected tag pose into a readable translation + roll/pitch/yaw string
    t = det.pose_t.reshape(-1)
    roll, pitch, yaw = (math.degrees(a) for a in rotation_matrix_to_rpy(det.pose_R))

    return (
        f"ID {det.tag_id}: "
        f"t=[{t[0]:.3f},{t[1]:.3f},{t[2]:.3f}] m, "
        f"rpy=[{roll:.1f},{pitch:.1f},{yaw:.1f}] deg"
    )


def scale_intrinsics(fx, fy, cx, cy, upscale):
    """Scale the camera intrinsics to match an image that was resized.

    Parameters
    ----------
    fx, fy, cx, cy : float or None
        Focal lengths and optical center of the camera, in pixels.
    upscale : float or None
        The factor the image was resized by.

    Returns
    -------
    fx, fy, cx, cy : float or None
        The four values multiplied by `upscale`. They are returned unchanged if `upscale` is None,
        0 or 1.0, or if any of them is None.
    """
    # Preprocessing can resize the image, so the camera intrinsics must be scaled to match
    if None in (fx, fy, cx, cy) or not upscale or upscale == 1.0:
        return fx, fy, cx, cy
    return fx * upscale, fy * upscale, cx * upscale, cy * upscale


def rotation_matrix_to_quaternion(R):
    """Convert a rotation matrix to a quaternion.

    Parameters
    ----------
    R : array_like, shape (3, 3)
        Rotation matrix.

    Returns
    -------
    qx, qy, qz, qw : float
        The unit quaternion, with the scalar part last.
    """
    # Convert a 3x3 rotation matrix into a quaternion
    # This is handy for handing poses to other frameworks
    qw = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    qx = math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    qy = math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    qz = math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0

    qx = math.copysign(qx, R[2, 1] - R[1, 2])
    qy = math.copysign(qy, R[0, 2] - R[2, 0])
    qz = math.copysign(qz, R[1, 0] - R[0, 1])

    return qx, qy, qz, qw


# Stores recent tag pose history for optional smoothing
_POSE_HISTORY = {}
# Counts consecutive outlier rejections per tag
_POSE_REJECTS = {}


def _filter(history, rejects, tag_id, t, window, thresh, mode):
    """Smooth the translation of one tag over the last few poses.

    Parameters
    ----------
    history : dict
        Recent translations per tag ID. Updated in place.
    rejects : dict
        Count of outliers rejected in a row per tag ID. Updated in place.
    tag_id : int
        The tag the pose belongs to.
    t : numpy.ndarray, shape (3,)
        New translation in meters.
    window : int
        Number of poses to smooth over. 1 or less returns `t` unchanged.
    thresh : float or None
        A pose further than this many meters from the recent mean is rejected. 0 or None turns
        the check off.
    mode : {"mean", "median", "last"}
        How the poses in the window are combined.

    Returns
    -------
    numpy.ndarray or None
        The smoothed translation, or None if the pose was rejected as an outlier.
    """
    # Smooth tag translations over multiple frames if requested
    if window <= 1:
        return t

    hist = history.get(tag_id, [])

    # Reject obvious outliers if the new pose is too far from recent history
    if len(hist) > 0 and thresh is not None and thresh > 0.0:
        arr_prev = np.stack(hist, axis=0)
        mean_prev = arr_prev.mean(axis=0)
        if np.linalg.norm(t - mean_prev) > thresh:
            # If every recent pose has been rejected, the history itself is probably the
            # outlier (e.g. a bad first detection), so start over from the new pose
            n_rejects = rejects.get(tag_id, 0) + 1
            if n_rejects < window:
                rejects[tag_id] = n_rejects
                return None
            hist = []
    rejects[tag_id] = 0

    # Append current pose and keep only the requested window length
    hist.append(t)
    if len(hist) > window:
        hist = hist[-window:]
    history[tag_id] = hist

    arr = np.stack(hist, axis=0)

    # Return the requested filtered value
    if mode == "median":
        return np.median(arr, axis=0)
    elif mode == "last":
        return hist[-1]
    else:
        return arr.mean(axis=0)


def filter_pose(tag_id, t, args):
    """Smooth the translation of one tag, keeping the history in this module.

    The history is shared by the whole process. Use `PoseFilter` to keep it separate.

    Parameters
    ----------
    tag_id : int
        The tag the pose belongs to.
    t : numpy.ndarray, shape (3,)
        New translation in meters.
    args : object
        Any object with the optional attributes ``pose_window``, ``pose_outlier_thresh`` and
        ``pose_average``, such as parsed command-line arguments. Missing ones default to 1, 0.0
        and ``"mean"``.

    Returns
    -------
    numpy.ndarray or None
        The smoothed translation, or None if the pose was rejected as an outlier.
    """
    # Smooth with module-level history, reading the settings from an argparse-style object
    return _filter(
        _POSE_HISTORY,
        _POSE_REJECTS,
        tag_id,
        t,
        getattr(args, "pose_window", 1),
        getattr(args, "pose_outlier_thresh", 0.0),
        getattr(args, "pose_average", "mean"),
    )


class PoseFilter:
    """Smooth tag translations over several frames, with its own history.

    Parameters
    ----------
    window : int, default 1
        Number of poses to smooth over. 1 or less turns smoothing off.
    outlier_thresh : float, default 0.0
        A pose further than this many meters from the recent mean is rejected. 0 turns the check
        off.
    average : {"mean", "median", "last"}, default "mean"
        How the poses in the window are combined.
    """

    def __init__(self, window=1, outlier_thresh=0.0, average="mean"):
        self.window = window
        self.outlier_thresh = outlier_thresh
        self.average = average
        self._history = {}
        self._rejects = {}

    def update(self, tag_id, t):
        """Add a pose and return the smoothed translation.

        Parameters
        ----------
        tag_id : int
            The tag the pose belongs to.
        t : numpy.ndarray, shape (3,)
            New translation in meters.

        Returns
        -------
        numpy.ndarray or None
            The smoothed translation, or None if the pose was rejected as an outlier.
        """
        return _filter(
            self._history,
            self._rejects,
            tag_id,
            t,
            self.window,
            self.outlier_thresh,
            self.average,
        )

    def reset(self):
        """Forget all recorded poses."""
        self._history.clear()
        self._rejects.clear()
