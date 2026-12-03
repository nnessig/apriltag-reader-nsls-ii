"""Camera backends. Each provides ``open_stream`` as a context manager yielding a frame queue.

``cameras.vimba.open_stream(cam_id, exposure_us, gain)`` and
``cameras.opencv.open_stream(device, exposure_us, gain)`` are the backends themselves.
``open_source`` here picks one by keyword.
"""

import logging
import sys
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@contextmanager
def open_source(device=None, cam_id=None, exposure_us=None, gain=None):
    """Open a video source or a Vimba X camera and yield its frames.

    Use as a context manager. Streaming stops when the block ends.

    Parameters
    ----------
    device : str or int, optional
        A video file or camera index, read with OpenCV.
    cam_id : str, optional
        ID of a Vimba X camera.
    exposure_us : float, optional
        Exposure time in microseconds. With ``device`` it depends on the driver.
    gain : float, optional
        Camera gain. With ``device`` it depends on the driver.

    Yields
    ------
    queue.Queue
        Numpy frames. An OpenCV source puts ``None`` on the queue when a video file ends or the
        device stops delivering frames. A Vimba camera never does.

    Notes
    -----
    Exactly one of `device` and `cam_id` must be given. Otherwise an error is logged and the
    program exits with status 1.
    """
    if (device is None) == (cam_id is None):
        logger.error("give exactly one of device or cam_id.")
        sys.exit(1)

    if device is not None:
        from .opencv import open_stream as open_opencv

        with open_opencv(device, exposure_us, gain) as q:
            yield q
    else:
        # Imported here so vmbpy is only needed for Vimba cameras
        from .vimba import open_stream as open_vimba

        with open_vimba(cam_id, exposure_us, gain) as q:
            yield q
