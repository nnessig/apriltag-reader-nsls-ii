"""AprilTag detection core."""

import logging
from typing import Any

import numpy as np

from .pose import rotation_matrix_to_rpy

logger = logging.getLogger(__name__)

# Try importing the AprilTag detector implementation
# pupil_apriltags is used here for speed and stability
try:
    from pupil_apriltags import Detector
except ImportError:
    logger.error("pupil_apriltags not found. Install via: pip install pupil-apriltags")
    raise

# Cache detector instances so the detector does not need to be recreated
# every frame for the same settings
_DETECTOR_CACHE = {}


class _WrappedDetection:
    # Copied from the pupil-apriltags detection at run time; listed so editors know them
    """A detection from pupil-apriltags with a ``pose_rpy`` property added.

    Parameters
    ----------
    det : pupil_apriltags.Detection
        The detection whose attributes are copied.
    """

    tag_id: int
    center: Any
    corners: Any
    decision_margin: float
    pose_R: Any  # None when no pose was estimated
    pose_t: Any  # None when no pose was estimated

    def __init__(self, det):
        self.__dict__.update(det.__dict__)

    @property
    def pose_rpy(self):
        """Roll, pitch and yaw in radians, as an array of 3.

        Only valid when the pose was estimated.
        """
        return np.array(rotation_matrix_to_rpy(self.pose_R))


def detect_tags(
    gray,
    families="tag36h11",
    nthreads=1,
    decimate=1.0,
    sigma=0.0,
    refine_edges=False,
    decode_sharpening=0.25,
    do_pose=False,
    tag_size=None,
    fx=None,
    fy=None,
    cx=None,
    cy=None,
    **kwargs,
):
    """Find AprilTags in a gray image.

    Parameters
    ----------
    gray : numpy.ndarray, shape (H, W)
        8-bit single-channel image, see `preprocess`.
    families : str, default "tag36h11"
        The tag family. Use exactly one: several are unreliable (see `validate_family`), though
        this function does not check.
    nthreads : int, default 1
        Number of detector threads.
    decimate : float, default 1.0
        Detection runs on the image shrunk by this factor. Higher is faster and less precise.
    sigma : float, default 0.0
        Blur applied before detection. 0 turns it off.
    refine_edges : bool, default False
        Refine the quad edges.
    decode_sharpening : float, default 0.25
        How much the decoded tag is sharpened.
    do_pose : bool, default False
        Also estimate the pose. This needs `tag_size`, `fx`, `fy`, `cx` and `cy`.
    tag_size : float, optional
        Side length of the tag in meters.
    fx, fy, cx, cy : float, optional
        Camera focal lengths and optical center, in pixels of `gray`.
    **kwargs
        Ignored.

    Returns
    -------
    list
        One detection per tag found, empty if there are none. Each has ``tag_id`` (int),
        ``center`` (x, y in pixels), ``corners`` (4 by 2, pixels) and ``decision_margin`` (higher
        is more certain). With pose it also has ``pose_R`` (3 by 3 rotation), ``pose_t`` (3 by 1
        translation in meters, camera frame) and ``pose_rpy`` (radians). Without pose, ``pose_R``
        and ``pose_t`` are None.
    """
    # The CLI documents comma-separated families, but the detector wants them space-separated
    families = " ".join(families.replace(",", " ").split())

    # Reuse a detector if one with the same settings already exists
    key = (families, nthreads, decimate, sigma, bool(refine_edges), decode_sharpening)
    detector = _DETECTOR_CACHE.get(key)

    if detector is None:
        detector = Detector(
            families=families,
            nthreads=nthreads,
            quad_decimate=decimate,
            quad_sigma=sigma,
            refine_edges=refine_edges,
            decode_sharpening=decode_sharpening,
            debug=False,
        )
        _DETECTOR_CACHE[key] = detector

    # Run detection with or without pose estimation
    if do_pose:
        results = detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=(fx, fy, cx, cy),
            tag_size=tag_size,
        )
    else:
        results = detector.detect(
            gray,
            estimate_tag_pose=False,
        )

    return [_WrappedDetection(d) for d in results]
