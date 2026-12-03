"""Generic OpenCV video source: a camera index or a video file."""

import logging
import os
import queue
import sys
import threading
from contextlib import contextmanager

import cv2

logger = logging.getLogger(__name__)


def check_source(device):
    """Check that a source is a camera index or an existing file.

    ``cv2.VideoCapture`` would pass other strings to FFmpeg, which also opens network URLs, raw
    sockets and pseudo-protocols such as ``concat:``.

    Parameters
    ----------
    device : str or int
        Camera index (digits) or path to a file. A leading ``~`` is expanded.

    Returns
    -------
    int or str
        The camera index as an int, or the file path.

    Raises
    ------
    ValueError
        For anything else, including a file that does not exist.
    """
    text = str(device)
    # A string of digits is a camera index
    if text.isdigit():
        return int(text)
    path = os.path.expanduser(text)
    if os.path.isfile(path):
        return path
    raise ValueError(
        f"Cannot open video source {text}: use a camera index or an existing video file"
    )


@contextmanager
def open_stream(device, exposure_us=None, gain=None):
    """Open a video file or camera with OpenCV and start reading frames.

    Use as a context manager. Reading stops and the device is released when the block ends.

    Parameters
    ----------
    device : str or int
        A video file or camera index, see `check_source`.
    exposure_us : float, optional
        Exposure time passed to the driver. Its unit depends on the driver, so it may need tuning.
    gain : float, optional
        Gain passed to the driver.

    Yields
    ------
    queue.Queue
        Numpy frames. For a video file every frame is delivered in order. For a live device only
        the newest frames are kept. ``None`` is queued when the source ends.

    Notes
    -----
    An invalid or unopenable source logs an error and exits with status 1.
    """
    try:
        source = check_source(device)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open video source: %s", device)
        sys.exit(1)

    # Exposure and gain are only honoured by some drivers, and the units of CAP_PROP_EXPOSURE
    # vary by driver, so exposure_us is passed through unchanged and may need tuning
    if exposure_us is not None:
        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure_us))
    if gain is not None:
        cap.set(cv2.CAP_PROP_GAIN, float(gain))

    # A file has a frame count, a live device reports 0 or less
    is_file = cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
    q = queue.Queue(maxsize=2)
    stop = threading.Event()

    def put_latest(item):
        # Live source: drop the oldest frame rather than fall behind
        if q.full():
            try:
                q.get_nowait()
            except queue.Empty:
                pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass

    def reader():
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                frame = None
            if is_file or frame is None:
                # Block so no file frame is skipped, but wake up to notice a stop request
                while not stop.is_set():
                    try:
                        q.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            else:
                put_latest(frame)
            if frame is None:
                return

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        yield q
    finally:
        stop.set()
        thread.join(timeout=2.0)
        cap.release()
