"""Caproto IOC for publishing AprilTag detections from a Vimba X camera.

Run this module through the ``apriltag-ioc`` command after installing the
``epics`` optional dependency. A client writes 1 to the TRIGGER PV, the IOC
captures one frame that arrives after the trigger, and it publishes every
detected tag ID, a safely selected ID and status, and (with a tag size and
camera intrinsics) the pose of the selected tag. By default the camera is
opened for each trigger; with ``--keep-open`` it stays streaming between
triggers. See the README, "EPICS IOC Mode", for the PVs and options.
"""

import argparse
import asyncio
import contextvars
import importlib.metadata
import logging
import logging.handlers
import math
import queue
import signal
import time
from concurrent.futures import ThreadPoolExecutor

from caproto.server import PVGroup, pvproperty, run

from .cameras.vimba import open_stream
from .detector import detect_tags
from .pose import rotation_matrix_to_quaternion, rotation_matrix_to_rpy
from .preprocessing import preprocess

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

# The client (user, host) behind the Channel Access write being handled. Caproto passes this
# to the PV's auth_write but not to the putters, so auth_write is wrapped to record it here.
_client = contextvars.ContextVar("client", default=("unknown", "unknown"))


def _client_str():
    user, host = _client.get()
    return f"{user}@{host}"


def setup_logging(level="INFO", log_file=None):
    """Send this package's and caproto's log records to stdout and optionally a rotating file."""
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(
            logging.handlers.RotatingFileHandler(
                log_file, maxBytes=10_000_000, backupCount=5, encoding="utf-8"
            )
        )
    for name in ("apriltag_reader", "caproto"):
        log = logging.getLogger(name)
        # Replace handlers from an earlier call instead of logging every line twice
        for old in [h for h in log.handlers if getattr(h, "_apriltag_ioc", False)]:
            log.removeHandler(old)
            old.close()
        for handler in handlers:
            handler.setFormatter(formatter)
            handler._apriltag_ioc = True
            log.addHandler(handler)
        log.setLevel(level)
    return handlers


def _escape_braces(prefix):
    """Double ``{`` and ``}`` so Caproto's macro expansion leaves a literal prefix unchanged."""
    return prefix.replace("{", "{{").replace("}", "}}")


def _version():
    try:
        return importlib.metadata.version("vimba-apriltag-reader")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# Families supported by pupil-apriltags. Several families in one detector only detect the
# last one, which would silently report NO_TAG, so the IOC accepts exactly one.
KNOWN_FAMILIES = (
    "tag16h5",
    "tag25h9",
    "tag36h11",
    "tagCircle21h7",
    "tagCircle49h12",
    "tagCustom48h12",
    "tagStandard41h12",
    "tagStandard52h13",
)


def validate_family(families):
    """Return the single AprilTag family named by ``families`` or raise ValueError."""
    names = families.replace(",", " ").split()
    if len(names) != 1:
        raise ValueError(f"the IOC supports exactly one tag family, got {families!r}")
    if names[0] not in KNOWN_FAMILIES:
        raise ValueError(f"unknown tag family {names[0]!r}; use one of {', '.join(KNOWN_FAMILIES)}")
    return names[0]


def choose_tag_id(detected_ids, target_id):
    """Return the selected ID and a status without relying on detection order."""
    if not detected_ids:
        return -1, "NO_TAG"

    if target_id != -1:
        if target_id in detected_ids:
            return target_id, "OK"
        return -1, "TARGET_NOT_FOUND"

    if len(detected_ids) == 1:
        return detected_ids[0], "OK"

    return -1, "MULTIPLE"


class AprilTagIOC(PVGroup):
    """Publish AprilTag detections from one freshly captured camera frame."""

    tag_id = pvproperty(name="ID", value=-1, dtype=int, read_only=True)
    tag_ids = pvproperty(name="IDS", value="", dtype=str, max_length=200, read_only=True)
    tag_count = pvproperty(name="COUNT", value=0, dtype=int, read_only=True)
    trigger = pvproperty(name="TRIGGER", value=0, dtype=int)
    enable = pvproperty(name="ENABLE", value=0, dtype=int)
    target_id = pvproperty(name="TARGET", value=-1, dtype=int)
    status = pvproperty(name="STATUS", value="DISABLED", dtype=str, max_length=40, read_only=True)
    # Increments once per finished trigger (any outcome), after the other PVs are updated, so a
    # client can tell a fresh result from a stale one
    seq = pvproperty(name="SEQ", value=0, dtype=int, read_only=True)

    # Pose of the selected tag in the camera frame (meters); only set when pose inputs are given
    pose_x = pvproperty(name="X", value=0.0, dtype=float, read_only=True)
    pose_y = pvproperty(name="Y", value=0.0, dtype=float, read_only=True)
    pose_z = pvproperty(name="Z", value=0.0, dtype=float, read_only=True)
    pose_qx = pvproperty(name="QX", value=0.0, dtype=float, read_only=True)
    pose_qy = pvproperty(name="QY", value=0.0, dtype=float, read_only=True)
    pose_qz = pvproperty(name="QZ", value=0.0, dtype=float, read_only=True)
    pose_qw = pvproperty(name="QW", value=1.0, dtype=float, read_only=True)
    # Same orientation as the quaternion, as roll/pitch/yaw in degrees (as the runner prints it)
    pose_roll = pvproperty(name="ROLL", value=0.0, dtype=float, read_only=True)
    pose_pitch = pvproperty(name="PITCH", value=0.0, dtype=float, read_only=True)
    pose_yaw = pvproperty(name="YAW", value=0.0, dtype=float, read_only=True)

    def __init__(
        self,
        *args,
        camera_id,
        exposure_us=None,
        gain=None,
        families="tag36h11",
        frame_timeout=5.0,
        keep_open=False,
        tag_size=None,
        fx=None,
        fy=None,
        cx=None,
        cy=None,
        **kwargs,
    ):
        self.camera_id = camera_id
        self.exposure_us = exposure_us
        self.gain = gain
        self.families = validate_family(families)
        self.frame_timeout = frame_timeout
        self.keep_open = keep_open
        # All camera work runs on one worker thread, so a stream held open between triggers is
        # opened, read and closed from the same thread
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera")
        self._stream = None
        self._frames = None
        self.tag_size = tag_size
        self.intrinsics = (fx, fy, cx, cy)
        # Pose needs the tag size and all four intrinsics, like the runner
        self.do_pose = tag_size is not None and None not in self.intrinsics
        self._busy = False
        self._warm_up_task = None
        # Caproto expands {name} in the prefix as a macro, but site prefixes such as
        # XF:07BM-ES{AprilTag:1} contain literal braces. Double them so the prefix is used as given.
        if args and isinstance(args[0], str):
            args = (_escape_braces(args[0]), *args[1:])
        elif isinstance(kwargs.get("prefix"), str):
            kwargs["prefix"] = _escape_braces(kwargs["prefix"])
        super().__init__(*args, **kwargs)
        for name, data in (
            ("ENABLE", self.enable),
            ("TRIGGER", self.trigger),
            ("TARGET", self.target_id),
        ):
            self._audit_writes(data, name)

    def _audit_writes(self, data, name):
        """Log each Channel Access write to ``data`` with the client's user and host."""
        auth_write = data.auth_write

        async def logged_auth_write(hostname, username, value, *args, **kwargs):
            token = _client.set((username, hostname))
            shown = value.tolist() if hasattr(value, "tolist") else value
            logger.info("write %s=%s from %s", name, shown, _client_str())
            try:
                return await auth_write(hostname, username, value, *args, **kwargs)
            except Exception as exc:
                logger.warning("write %s=%s from %s rejected: %s", name, shown, _client_str(), exc)
                raise
            finally:
                _client.reset(token)

        data.auth_write = logged_auth_write

    async def _clear_detection(self):
        await self.tag_id.write(-1)
        await self.tag_ids.write("")
        await self.tag_count.write(0)
        await self._write_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))

    async def _finish_trigger(self):
        await self.seq.write(int(self.seq.value) + 1)

    async def _write_pose(self, t, q, rpy_deg):
        for pv, value in zip(
            (
                self.pose_x,
                self.pose_y,
                self.pose_z,
                self.pose_qx,
                self.pose_qy,
                self.pose_qz,
                self.pose_qw,
                self.pose_roll,
                self.pose_pitch,
                self.pose_yaw,
            ),
            (*t, *q, *rpy_deg),
            strict=True,
        ):
            await pv.write(float(value))

    def _next_frame(self, frames):
        """Return the next frame from ``frames``, or None if none arrives in time."""
        try:
            return frames.get(timeout=self.frame_timeout)
        except queue.Empty:
            return None

    def _open_held_stream(self):
        if self._stream is None:
            started = time.monotonic()
            stream = open_stream(self.camera_id, exposure_us=self.exposure_us, gain=self.gain)
            self._frames = stream.__enter__()
            self._stream = stream
            logger.info(
                "camera %s opened and streaming, held between triggers (%.2f s)",
                self.camera_id,
                time.monotonic() - started,
            )
        return self._frames

    def _close_held_stream(self):
        """Release a stream held open between triggers. Safe to call when none is open."""
        stream, self._stream, self._frames = self._stream, None, None
        if stream is not None:
            try:
                stream.__exit__(None, None, None)
                logger.info("camera %s closed", self.camera_id)
            except Exception:
                logger.warning("error while closing camera %s", self.camera_id, exc_info=True)

    def close(self):
        """Release the camera and stop the camera worker thread."""
        self._executor.submit(self._close_held_stream).result()
        self._executor.shutdown()

    def _capture_and_detect(self):
        """Capture one frame and detect tags; return None if the camera times out."""
        if self.keep_open:
            # Any failure may mean the camera went away, so the next trigger opens it again
            try:
                frames = self._open_held_stream()
                # The stream keeps running between triggers, so anything queued is stale
                while not frames.empty():
                    frames.get_nowait()
                image = self._next_frame(frames)
            except BaseException:
                logger.warning("camera %s failed, releasing it", self.camera_id)
                self._close_held_stream()
                raise
            if image is None:
                logger.warning("camera %s gave no frame, releasing it", self.camera_id)
                self._close_held_stream()
                return None
        else:
            with open_stream(
                self.camera_id,
                exposure_us=self.exposure_us,
                gain=self.gain,
            ) as frames:
                image = self._next_frame(frames)
            if image is None:
                return None

        # Mono8 Vimba frames can be shaped (height, width, 1).
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]

        gray = preprocess(image, use_clahe=False, use_sharpen=False)
        fx, fy, cx, cy = self.intrinsics
        return detect_tags(
            gray,
            families=self.families,
            do_pose=self.do_pose,
            tag_size=self.tag_size,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )

    async def _warm_up(self):
        """Open the held camera in the background, so the first trigger does not wait for it."""
        try:
            await asyncio.get_running_loop().run_in_executor(self._executor, self._open_held_stream)
            status = "READY"
        except (Exception, SystemExit):
            # The next trigger tries again and reports the failure itself
            logger.warning(
                "camera %s could not be opened when enabled", self.camera_id, exc_info=True
            )
            status = "ERROR"
        # Only replace STARTING: a trigger or ENABLE=0 meanwhile has already set a newer status
        if self.status.value == "STARTING":
            await self.status.write(status)

    @enable.putter
    async def enable(self, instance, value):
        if value not in (0, 1):
            raise ValueError("ENABLE must be 0 or 1")

        if value == 1:
            logger.info("enabled by %s", _client_str())
            if self.keep_open:
                # Opening the camera takes seconds: do it in the background and return now
                await self.status.write("STARTING")
                if self._warm_up_task is None or self._warm_up_task.done():
                    self._warm_up_task = asyncio.ensure_future(self._warm_up())
            else:
                await self.status.write("READY")
        else:
            logger.info("disabled by %s", _client_str())
            await self._clear_detection()
            await self.status.write("DISABLED")
            # Let go of the camera so other programs can use it
            await asyncio.get_running_loop().run_in_executor(
                self._executor, self._close_held_stream
            )

        return value

    @target_id.putter
    async def target_id(self, instance, value):
        if value < -1:
            raise ValueError("TARGET must be -1 or a non-negative AprilTag ID")
        return value

    @trigger.putter
    async def trigger(self, instance, value):
        if value != 1:
            return 0

        if int(self.enable.value) != 1:
            logger.info("trigger from %s ignored: IOC is disabled", _client_str())
            return 0

        if self._busy:
            logger.warning("trigger from %s ignored: capture already in progress", _client_str())
            return 0

        self._busy = True
        started = time.monotonic()
        try:
            await self.status.write("ACQUIRING")
            await self._clear_detection()

            try:
                # Camera capture and detection block, so keep them off the IOC's event loop
                detections = await asyncio.get_running_loop().run_in_executor(
                    self._executor, self._capture_and_detect
                )
            except (Exception, SystemExit) as exc:
                await self.status.write("ERROR")
                await self._finish_trigger()
                logger.error(
                    "trigger seq=%d from %s failed on camera %s: %r (%.2f s)",
                    self.seq.value,
                    _client_str(),
                    self.camera_id,
                    exc,
                    time.monotonic() - started,
                    exc_info=True,
                )
                return 0

            if detections is None:
                await self.status.write("CAMERA_TIMEOUT")
                await self._finish_trigger()
                logger.warning(
                    "trigger seq=%d from %s: camera %s gave no frame within %.1f s",
                    self.seq.value,
                    _client_str(),
                    self.camera_id,
                    self.frame_timeout,
                )
                return 0
        finally:
            self._busy = False

        detected_ids = sorted({int(detection.tag_id) for detection in detections})
        await self.tag_ids.write(",".join(map(str, detected_ids)))
        await self.tag_count.write(len(detected_ids))

        selected_id, status = choose_tag_id(detected_ids, int(self.target_id.value))
        await self.tag_id.write(selected_id)
        await self.status.write(status)
        has_pose = self.do_pose and selected_id != -1
        if has_pose:
            det = next(d for d in detections if int(d.tag_id) == selected_id)
            await self._write_pose(
                det.pose_t.reshape(-1),
                rotation_matrix_to_quaternion(det.pose_R),
                [math.degrees(a) for a in rotation_matrix_to_rpy(det.pose_R)],
            )
        await self._finish_trigger()
        logger.info(
            "trigger seq=%d from %s: status=%s ids=%s target=%d selected=%d pose=%s "
            "camera=%s mode=%s (%.2f s)",
            self.seq.value,
            _client_str(),
            status,
            detected_ids,
            int(self.target_id.value),
            selected_id,
            "yes" if has_pose else "no",
            self.camera_id,
            "keep-open" if self.keep_open else "per-trigger",
            time.monotonic() - started,
        )
        return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Caproto IOC for a Vimba X AprilTag camera")
    parser.add_argument("--camera-id", required=True, help="Vimba camera ID")
    parser.add_argument("--prefix", default="APRILTAG:", help="EPICS PV prefix")
    parser.add_argument("--families", default="tag36h11", help="AprilTag family (exactly one)")
    parser.add_argument(
        "--exposure-us", type=float, default=None, help="Exposure time in microseconds"
    )
    parser.add_argument("--gain", type=float, default=None, help="Camera gain")
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the camera streaming between triggers (faster, but holds the camera until "
        "ENABLE is set to 0)",
    )
    parser.add_argument(
        "--frame-timeout",
        type=float,
        default=5.0,
        help="Seconds to wait for a camera frame after streaming starts",
    )
    parser.add_argument(
        "--tag-size", type=float, default=None, help="Tag size in meters (for pose)"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default INFO)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Also write logs to this file (rotated at 10 MB, 5 old files kept)",
    )
    for name in ("fx", "fy", "cx", "cy"):
        parser.add_argument(f"--{name}", type=float, default=None, help=f"Camera {name} (pixels)")
    args = parser.parse_args()
    try:
        args.families = validate_family(args.families)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _stop_on_sigterm(signum, frame):
    # Behave like Ctrl-C so the camera is released when stopped by systemd or `docker stop`
    raise KeyboardInterrupt


def main():
    args = parse_args()
    setup_logging(args.log_level, args.log_file)
    signal.signal(signal.SIGTERM, _stop_on_sigterm)
    ioc = AprilTagIOC(
        prefix=args.prefix,
        camera_id=args.camera_id,
        exposure_us=args.exposure_us,
        gain=args.gain,
        families=args.families,
        frame_timeout=args.frame_timeout,
        keep_open=args.keep_open,
        tag_size=args.tag_size,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
    )
    logger.info(
        "starting apriltag-ioc %s: prefix=%s camera=%s family=%s keep_open=%s pose=%s "
        "frame_timeout=%.1f s log_level=%s",
        _version(),
        args.prefix,
        args.camera_id,
        args.families,
        args.keep_open,
        ioc.do_pose,
        args.frame_timeout,
        args.log_level,
    )
    try:
        run(ioc.pvdb)
    except KeyboardInterrupt:
        logger.info("stopping apriltag-ioc: interrupted or terminated")
    except BaseException:
        logger.critical("apriltag-ioc crashed", exc_info=True)
        raise
    finally:
        ioc.close()
        logger.info("apriltag-ioc stopped")


if __name__ == "__main__":
    main()
