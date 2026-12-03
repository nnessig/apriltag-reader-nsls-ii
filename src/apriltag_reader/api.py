"""Library interface: detect tags in a frame and get plain results back.

This is the entry point for code that embeds the detector, for example the EPICS IOC or
another program that imports this package. It does not need EPICS. The command line tool and the functions in
``detector``, ``pose`` and ``preprocessing`` can also be used directly.
"""

import math
from dataclasses import dataclass

import numpy as np

from .detector import detect_tags
from .families import validate_family
from .pose import (
    PoseFilter,
    rotation_matrix_to_quaternion,
    rotation_matrix_to_rpy,
    scale_intrinsics,
)
from .preprocessing import preprocess


@dataclass
class Tag:
    """One detected tag.

    Pixel coordinates refer to the frame that was passed in.

    Attributes
    ----------
    tag_id : int
        The tag's number.
    center : numpy.ndarray, shape (2,)
        Center of the tag (x, y), in pixels.
    corners : numpy.ndarray, shape (4, 2)
        The four corners, in pixels.
    decision_margin : float
        How certain the detection is; higher is better.
    translation : numpy.ndarray, shape (3,), optional
        Position in the camera frame, in meters. None if pose estimation is off, or if the pose
        filter rejected this frame's pose as an outlier.
    rotation : numpy.ndarray, shape (3, 3), optional
        Rotation matrix, with the same None cases as `translation`.
    """

    tag_id: int
    center: np.ndarray
    corners: np.ndarray
    decision_margin: float
    translation: np.ndarray | None = None
    rotation: np.ndarray | None = None

    @property
    def has_pose(self):
        """True if `translation` is set."""
        return self.translation is not None

    @property
    def quaternion(self):
        """Orientation as ``(qx, qy, qz, qw)``, scalar part last.

        Only valid when `has_pose` is True.
        """
        return rotation_matrix_to_quaternion(self.rotation)

    @property
    def rpy_deg(self):
        """Orientation as ``(roll, pitch, yaw)`` in degrees, as the command line tool prints it.

        Only valid when `has_pose` is True.
        """
        return tuple(math.degrees(a) for a in rotation_matrix_to_rpy(self.rotation))


class AprilTagDetector:
    """Detect AprilTags in frames, with optional pose estimation and pose smoothing.

    Each instance keeps its own pose history, so several can run in one process.

    Parameters
    ----------
    families : str, default "tag36h11"
        The tag family. Exactly one is accepted.
    nthreads : int, default 1
        Number of detector threads.
    decimate : float, default 1.0
        Detection runs on the image shrunk by this factor.
    sigma : float, default 0.0
        Blur applied before detection.
    refine_edges : bool, default False
        Refine the quad edges.
    decode_sharpening : float, default 0.25
        How much the decoded tag is sharpened.
    clahe : bool, default False
        Boost local contrast before detection.
    sharpen : bool, default False
        Sharpen before detection.
    upscale : float, default 1.0
        Resize factor applied before detection. Results are given in pixels of the original frame.
    tag_size : float, optional
        Side length of the tag in meters. Pose needs this and all of `fx`, `fy`, `cx`, `cy`.
    fx, fy, cx, cy : float, optional
        Camera focal lengths and optical center, in pixels of the frames passed to `detect`.
    pose_window : int, default 1
        Number of frames to smooth each tag's position over.
    pose_outlier_thresh : float, default 0.0
        A position further than this many meters from the recent mean is rejected. 0 turns the
        check off.
    pose_average : {"mean", "median", "last"}, default "mean"
        How the positions in the window are combined.

    Raises
    ------
    ValueError
        If `families` does not name exactly one known family.
    """

    def __init__(
        self,
        families="tag36h11",
        nthreads=1,
        decimate=1.0,
        sigma=0.0,
        refine_edges=False,
        decode_sharpening=0.25,
        clahe=False,
        sharpen=False,
        upscale=1.0,
        tag_size=None,
        fx=None,
        fy=None,
        cx=None,
        cy=None,
        pose_window=1,
        pose_outlier_thresh=0.0,
        pose_average="mean",
    ):
        self.families = validate_family(families)
        self.nthreads = nthreads
        self.decimate = decimate
        self.sigma = sigma
        self.refine_edges = refine_edges
        self.decode_sharpening = decode_sharpening
        self.clahe = clahe
        self.sharpen = sharpen
        self.upscale = upscale
        self.tag_size = tag_size
        self.intrinsics = (fx, fy, cx, cy)
        self.pose_filter = PoseFilter(pose_window, pose_outlier_thresh, pose_average)

    @property
    def do_pose(self):
        """True if the tag size and all four intrinsics are set."""
        return self.tag_size is not None and None not in self.intrinsics

    def detect(self, frame):
        """Find the tags in one frame.

        Parameters
        ----------
        frame : numpy.ndarray, shape (H, W), (H, W, 1) or (H, W, 3)
            Gray or color frame as delivered by a camera backend, 8 or 16 bit.

        Returns
        -------
        list of Tag
            One per tag found, empty if there are none.
        """
        # Mono8 Vimba frames can be shaped (height, width, 1)
        if frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame[:, :, 0]

        gray = preprocess(frame, self.clahe, self.sharpen, self.upscale)
        fx, fy, cx, cy = scale_intrinsics(*self.intrinsics, self.upscale)
        detections = detect_tags(
            gray,
            self.families,
            self.nthreads,
            self.decimate,
            self.sigma,
            self.refine_edges,
            self.decode_sharpening,
            self.do_pose,
            self.tag_size,
            fx,
            fy,
            cx,
            cy,
        )

        # Preprocessing may resize the image, so report pixels of the original frame
        scale = self.upscale if self.upscale else 1.0
        tags = []
        for det in detections:
            tag = Tag(
                tag_id=int(det.tag_id),
                center=np.asarray(det.center) / scale,
                corners=np.asarray(det.corners) / scale,
                decision_margin=float(det.decision_margin),
            )
            if self.do_pose:
                t = self.pose_filter.update(tag.tag_id, det.pose_t.reshape(-1))
                if t is not None:
                    tag.translation = t
                    tag.rotation = det.pose_R
            tags.append(tag)
        return tags
