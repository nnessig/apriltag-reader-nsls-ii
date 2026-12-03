"""Camera capture lifecycle used by the EPICS IOC.

This module deliberately contains no Caproto code.  ``CameraCapture`` owns
the single worker thread and, when requested, the Vimba stream kept open
between IOC triggers.
"""

import queue
import time
from concurrent.futures import ThreadPoolExecutor


class CameraCapture:
    """Capture one fresh frame and run AprilTag detection on it.

    The callable dependencies are injected by :class:`AprilTagIOC`.  Besides
    making this class independent from the IOC, this preserves the IOC
    module's established seam for substituting a camera in tests.
    """

    def __init__(
        self,
        *,
        camera_id,
        exposure_us,
        gain,
        families,
        frame_timeout,
        keep_open,
        tag_size,
        intrinsics,
        do_pose,
        open_stream,
        preprocess,
        detect_tags,
        logger,
    ):
        self.camera_id = camera_id
        self.exposure_us = exposure_us
        self.gain = gain
        self.families = families
        self.frame_timeout = frame_timeout
        self.keep_open = keep_open
        self.tag_size = tag_size
        self.intrinsics = intrinsics
        self.do_pose = do_pose
        self._open_stream = open_stream
        self._preprocess = preprocess
        self._detect_tags = detect_tags
        self._logger = logger
        # Camera work must stay on one thread: a held stream is opened, read,
        # and closed there.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera")
        self.stream = None
        self.frames = None

    def _next_frame(self, frames):
        """Return the next frame, or ``None`` after ``frame_timeout``."""
        try:
            return frames.get(timeout=self.frame_timeout)
        except queue.Empty:
            return None

    def open_held_stream(self):
        """Open the held stream when needed. Must run on the worker thread."""
        if self.stream is None:
            started = time.monotonic()
            stream = self._open_stream(self.camera_id, exposure_us=self.exposure_us, gain=self.gain)
            self.frames = stream.__enter__()
            self.stream = stream
            self._logger.info(
                "camera %s opened and streaming, held between triggers (%.2f s)",
                self.camera_id,
                time.monotonic() - started,
            )
        return self.frames

    def close_held_stream(self):
        """Release a held stream. Safe to call when no stream is open."""
        stream, self.stream, self.frames = self.stream, None, None
        if stream is not None:
            try:
                stream.__exit__(None, None, None)
                self._logger.info("camera %s closed", self.camera_id)
            except Exception:
                self._logger.warning("error while closing camera %s", self.camera_id, exc_info=True)

    def close(self):
        """Release the camera and stop the worker thread."""
        self.executor.submit(self.close_held_stream).result()
        self.executor.shutdown()

    def capture_and_detect(self):
        """Capture one fresh frame and return its detections, or ``None`` on timeout."""
        if self.keep_open:
            # Any failure may mean the camera went away, so retry opening on the
            # next trigger.
            try:
                frames = self.open_held_stream()
                # A held stream may have accumulated stale frames.
                while not frames.empty():
                    frames.get_nowait()
                image = self._next_frame(frames)
            except BaseException:
                self._logger.warning("camera %s failed, releasing it", self.camera_id)
                self.close_held_stream()
                raise
            if image is None:
                self._logger.warning("camera %s gave no frame, releasing it", self.camera_id)
                self.close_held_stream()
                return None
        else:
            with self._open_stream(
                self.camera_id, exposure_us=self.exposure_us, gain=self.gain
            ) as frames:
                image = self._next_frame(frames)
            if image is None:
                return None

        # Mono8 Vimba frames can be shaped (height, width, 1).
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]

        gray = self._preprocess(image, use_clahe=False, use_sharpen=False)
        fx, fy, cx, cy = self.intrinsics
        return self._detect_tags(
            gray,
            families=self.families,
            do_pose=self.do_pose,
            tag_size=self.tag_size,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )
