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
import math
import signal
import time

from caproto.server import PVGroup, pvproperty, run

from .cameras.vimba import open_stream
from .detector import detect_tags
from .epics_ioc_camera import CameraCapture
from .families import validate_family
from .logging_config import setup_logging
from .pose import rotation_matrix_to_quaternion, rotation_matrix_to_rpy
from .preprocessing import preprocess

logger = logging.getLogger(__name__)

# The client (user, host) behind the Channel Access write being handled. Caproto passes this
# to the PV's auth_write but not to the putters, so auth_write is wrapped to record it here.
_client = contextvars.ContextVar("client", default=("unknown", "unknown"))


def _client_str():
    """Return the client behind the current write as ``user@host``.

    Returns
    -------
    str
        ``unknown@unknown`` when no write is being handled.
    """
    user, host = _client.get()
    return f"{user}@{host}"


def _escape_braces(prefix):
    """Double every ``{`` and ``}`` in a PV prefix.

    Caproto treats ``{name}`` in a prefix as a macro to fill in, and an unknown name fails with a
    KeyError. Site prefixes such as ``XF:07BM-ES{AprilTag:1}`` contain literal braces, so
    `AprilTagIOC` doubles them (``{{`` and ``}}`` are Caproto's way to write a literal brace) and
    the PV names come out exactly as given.

    Parameters
    ----------
    prefix : str
        A plain prefix. Do not pass one that is already doubled, or it is doubled again.

    Returns
    -------
    str
        The prefix with doubled braces.
    """
    return prefix.replace("{", "{{").replace("}", "}}")


def _version():
    """Return the installed package version.

    Returns
    -------
    str
        The version, or ``"unknown"`` if the package is not installed.
    """
    try:
        return importlib.metadata.version("vimba-apriltag-reader")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def choose_tag_id(detected_ids, target_id):
    """Pick the one tag to report from the IDs seen in a frame.

    Only one tag is ever selected, and never by detector order:

    - no tags: ``(-1, "NO_TAG")``
    - `target_id` is -1 and exactly one tag: that tag, ``"OK"``
    - `target_id` is -1 and several tags: ``(-1, "MULTIPLE")``, none is chosen
    - `target_id` is among them: `target_id`, ``"OK"``, even if other tags are visible
    - `target_id` is not among them: ``(-1, "TARGET_NOT_FOUND")``

    Parameters
    ----------
    detected_ids : list of int
        The distinct tag IDs found, in any order.
    target_id : int
        -1 to accept a single visible tag, or the ID the client expects.

    Returns
    -------
    selected_id : int
        The chosen tag ID, or -1 when no tag is selected.
    status : str
        ``"OK"``, ``"NO_TAG"``, ``"MULTIPLE"`` or ``"TARGET_NOT_FOUND"``.
    """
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
    """Publish AprilTag detections from one freshly captured camera frame.

    One camera and one tag family per IOC. Each trigger looks at a single frame, which can show
    any number of tags: ``IDS`` and ``COUNT`` report all of them, while ``ID`` and the pose PVs
    describe at most one (see `choose_tag_id`). The same ID seen twice in a frame counts once, and
    pose comes from the first detection with that ID.

    Parameters
    ----------
    *args
        Passed to `caproto.server.PVGroup`, normally the PV prefix. Braces in the prefix are
        used as given.
    camera_id : str
        Vimba camera ID.
    exposure_us : float, optional
        Exposure time in microseconds.
    gain : float, optional
        Camera gain.
    families : str, default "tag36h11"
        The tag family. Exactly one is accepted.
    frame_timeout : float, default 5.0
        Seconds to wait for a frame after streaming starts.
    keep_open : bool, default False
        Keep the camera streaming between triggers instead of opening it for each one.
    tag_size : float, optional
        Side length of the tag in meters. Pose needs this and all four intrinsics.
    fx, fy, cx, cy : float, optional
        Camera focal lengths and optical center, in pixels.
    **kwargs
        Passed to `caproto.server.PVGroup`, for example ``prefix``.

    Raises
    ------
    ValueError
        If `families` does not name exactly one known family.
    """

    # ID is the one selected tag, or -1. IDS and COUNT cover every distinct ID in the frame: the
    # IDs as sorted comma separated text, and how many there are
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
        self.tag_size = tag_size
        self.intrinsics = (fx, fy, cx, cy)
        # Pose needs the tag size and all four intrinsics, like the runner
        self.do_pose = tag_size is not None and None not in self.intrinsics
        self._busy = False
        self._warm_up_task = None
        # Supply module globals at construction time. This keeps the established
        # ``epics_ioc.open_stream`` substitution seam working for callers and tests.
        self._camera = CameraCapture(
            camera_id=camera_id,
            exposure_us=exposure_us,
            gain=gain,
            families=self.families,
            frame_timeout=frame_timeout,
            keep_open=keep_open,
            tag_size=tag_size,
            intrinsics=self.intrinsics,
            do_pose=self.do_pose,
            open_stream=open_stream,
            preprocess=preprocess,
            detect_tags=detect_tags,
            logger=logger,
        )
        # Caproto expands {name} in the prefix as a macro and fails on an unknown name, but site
        # prefixes such as XF:07BM-ES{AprilTag:1} contain literal braces. Double them so the
        # prefix is used as given (see _escape_braces).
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
        """Log each Channel Access write to a PV with the client's user and host.

        Parameters
        ----------
        data : caproto.server.PvpropertyData
            The PV to watch.
        name : str
            The name shown in the log.
        """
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
        """Reset the ID, count and pose PVs to their defaults (no tag selected)."""
        await self.tag_id.write(-1)
        await self.tag_ids.write("")
        await self.tag_count.write(0)
        await self._write_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))

    async def _finish_trigger(self):
        """Add one to ``SEQ``, which tells clients the trigger is complete."""
        await self.seq.write(int(self.seq.value) + 1)

    async def _write_pose(self, t, q, rpy_deg):
        """Write the pose PVs.

        Parameters
        ----------
        t : sequence of float
            Position (x, y, z) in meters.
        q : sequence of float
            Orientation (qx, qy, qz, qw).
        rpy_deg : sequence of float
            Orientation (roll, pitch, yaw) in degrees.
        """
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

    @property
    def _stream(self):
        """The held stream, retained for compatibility with existing IOC users."""
        return self._camera.stream

    def close(self):
        """Release the camera and stop the camera worker thread."""
        self._camera.close()

    async def _warm_up(self):
        """Open the held camera in the background, so the first trigger does not wait for it."""
        try:
            await asyncio.get_running_loop().run_in_executor(
                self._camera.executor, self._camera.open_held_stream
            )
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
        """Handle a write to ``ENABLE``.

        A value of 1 sets ``STATUS`` to READY (with ``--keep-open``, STARTING while the camera opens
        in the background). 0 clears the detection, sets ``STATUS`` to DISABLED and releases the
        camera.

        Parameters
        ----------
        instance : caproto.server.PvpropertyData
            The PV being written.
        value : int
            0 or 1.

        Returns
        -------
        int
            The value to store.

        Raises
        ------
        ValueError
            If `value` is not 0 or 1.
        """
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
                self._camera.executor, self._camera.close_held_stream
            )

        return value

    @target_id.putter
    async def target_id(self, instance, value):
        """Handle a write to ``TARGET``.

        Parameters
        ----------
        instance : caproto.server.PvpropertyData
            The PV being written.
        value : int
            -1 (any single tag) or a tag ID of 0 or more.

        Returns
        -------
        int
            The value to store.

        Raises
        ------
        ValueError
            If `value` is below -1.
        """
        if value < -1:
            raise ValueError("TARGET must be -1 or a non-negative AprilTag ID")
        return value

    @trigger.putter
    async def trigger(self, instance, value):
        """Handle a write to ``TRIGGER``: capture one frame and publish the result.

        Only a value of 1 does anything, and only while ``ENABLE`` is 1 and no capture is running;
        otherwise the write is ignored. It sets ``STATUS`` and the ID and pose PVs, then adds one to
        ``SEQ``.

        Parameters
        ----------
        instance : caproto.server.PvpropertyData
            The PV being written.
        value : int
            1 to capture.

        Returns
        -------
        int
            Always 0, so ``TRIGGER`` reads back 0 when the capture is done.
        """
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
                    self._camera.executor, self._camera.capture_and_detect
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

        # A tag ID seen more than once in the frame is reported once
        detected_ids = sorted({int(detection.tag_id) for detection in detections})
        await self.tag_ids.write(",".join(map(str, detected_ids)))
        await self.tag_count.write(len(detected_ids))

        selected_id, status = choose_tag_id(detected_ids, int(self.target_id.value))
        await self.tag_id.write(selected_id)
        await self.status.write(status)
        has_pose = self.do_pose and selected_id != -1
        if has_pose:
            # With the same ID seen twice, the first detection gives the pose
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
    """Parse the ``apriltag-ioc`` command line and check ``--families``."""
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
        "--tag-size",
        type=float,
        default=None,
        help="Tag size in meters, e.g. 0.05 for a 50 mm tag (for pose)",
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
    """Treat SIGTERM like Ctrl-C, so the camera is released when stopped by systemd or ``docker stop``.

    Parameters
    ----------
    signum, frame
        Signal handler arguments, not used.
    """
    raise KeyboardInterrupt


def main():
    """Entry point of ``apriltag-ioc``: set up logging and run the IOC until stopped."""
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
