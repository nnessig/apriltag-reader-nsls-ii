# apriltag-reader

Find AprilTags in images, video or a live camera, and work out where each tag is in 3D.

An AprilTag is a square black-and-white marker, a bit like a QR code, that a program can
find in a picture and identify by its number. If you also know the tag's real size and the
camera's calibration, you can compute the tag's position and orientation relative to the
camera. That is called its pose. This package does the detection, the pose, and the camera
calibration, built on OpenCV and `pupil-apriltags`. It works on a
plain Python install. An EPICS IOC is included as an optional part.

## Which part do I need?

| I want to... | Use | Section |
| --- | --- | --- |
| Try it on a picture, video or camera from the command line | `apriltag-runner` | [Quick start](#quick-start), [Use](#use) |
| Find the camera's calibration numbers for accurate pose | `apriltag-calibrate` | [Camera calibration](#camera-calibration) |
| Call it from my own Python code | `AprilTagDetector` | [As a library](#as-a-library) |
| Serve tags to a control system over EPICS | `apriltag-ioc` | [EPICS IOC Mode](#epics-ioc-mode) |

## Requirements

- Python 3.10 or newer. It is tested on Linux (Python 3.10 and 3.12); other systems are untried.
- No camera is needed to try it. Pictures and video files work everywhere.
- A live Allied Vision camera needs the Vimba X SDK (see below). EPICS is optional.

## Install

Get the code and install it into a virtual environment, so it does not touch your system Python:

```bash
git clone <repository-url> apriltag-reader
cd apriltag-reader
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

Optional parts, all in this one package and unused unless you ask for them:

- EPICS: `pip install ".[epics]"` adds `caproto` and the `apriltag-ioc` command (see below).
- Live Allied Vision cameras need `vmbpy`, which ships as a wheel with the Vimba X
SDK and is not on PyPI. Install that wheel into the same environment.

## Quick start

This needs no camera. First make a test tag image (tag number 0, from the `tag36h11` family,
which is the default). Run this from the folder where you want the picture:

```bash
python3 - <<'PY'
import cv2
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
tag = cv2.aruco.generateImageMarker(d, 0, 300)
cv2.imwrite("tag.png", cv2.copyMakeBorder(tag, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255))
PY
```

Then detect it:

```bash
apriltag-runner --image tag.png
```

The tool reports on stderr how many tags it found:

```text
2026-12-03T11:38:26-0500 INFO apriltag_reader.cli: Image detections=1 (no debug images written)
```

To see which tag it found and where it is, give the tag's real size in meters and the camera's
calibration numbers (made-up values here, so the position is only an example; see
[Camera calibration](#camera-calibration) for real ones):

```bash
apriltag-runner --image tag.png --tag-size 0.05 --fx 900 --fy 900 --cx 250 --cy 250
```

```text
    ID 0: t=[-0.000,0.000,0.150] m, rpy=[-0.0,-0.0,-180.0] deg
```

`ID 0` is the tag's number, `t` is its position (x, y, z in meters) and `rpy` is its rotation
(roll, pitch, yaw in degrees), both relative to the camera. Add `--save-debug` to also write
pictures showing what was detected.

## Words used in this document

- **Tag family:** the style of tag, which fixes how many tags exist and how they look.
  `tag36h11` is the default and a good choice. A run takes one family.
- **Pose:** a tag's position and rotation relative to the camera. It needs the tag's size and
  the camera's intrinsics.
- **Intrinsics (`fx`, `fy`, `cx`, `cy`):** four numbers, in pixels, that describe the camera's
  lens: the focal lengths and the optical center. Calibration finds them.
- **Calibration:** photographing a known pattern from several angles to find the intrinsics.
- **Vimba X:** the software kit for Allied Vision cameras. Only needed for `--cam-id`.
- **EPICS, IOC, PV, Channel Access:** EPICS is control-system software used at labs and
  beamlines. An IOC is a program that serves values to it. Each value is a process variable
  (PV), and Channel Access is the network protocol clients use to read and write PVs.

## Use

Still image:

```bash
apriltag-runner --image tag.png --families tag36h11 --save-debug
```

Video file or camera index (`0` is the first camera on the machine):

```bash
apriltag-runner --device clip.mp4 --preview
apriltag-runner --device 0
```

Allied Vision camera (needs the Vimba X SDK, see [Install](#install)). `<camera-id>` looks like
`DEV_...`. If you give a wrong one, the error lists the cameras it found:

```bash
apriltag-runner --cam-id <camera-id> --exposure-us 20000
```

Pose needs the tag size and the camera intrinsics. The tag size is in meters, so a 50 mm tag is `0.05`,
not `50`. It is the width of the black square, including its black border but not the white margin
around it:

```bash
apriltag-runner --image tag.png --tag-size 0.05 --fx 900 --fy 900 --cx 640 --cy 360
```

Run `apriltag-runner --help` for every option. To get real values for `--fx --fy --cx --cy`, see
[Camera calibration](#camera-calibration).

## Camera calibration

Pose is only as accurate as the camera numbers you give it. `apriltag-calibrate` finds them from
photos of a Charuco board, a chessboard with a small marker in each white square.

**1. Get the board.** The tool assumes this board unless you tell it otherwise:

- 5 squares across and 3 down
- squares 5 mm, markers 3.5 mm
- the 4x4 ArUco dictionary with 50 markers (`DICT_4X4_50`)

One way to make it is the free generator at <https://calib.io/pages/camera-calibration-pattern-generator>
(Charuco, 5 by 3, 5 mm squares, 3.5 mm markers, 4x4_50). Print it at 100% scale, with no
"fit to page", and mount it on something flat. Measure a printed square to check it is 5 mm.

If your board is different, describe it with these options. They must match the printed board
exactly:

| Option | Meaning | Default |
| --- | --- | --- |
| `--squares-x` | Squares **across** (columns) | 5 |
| `--squares-y` | Squares **down** (rows) | 3 |
| `--square-length-mm` | Side of one square, in millimeters | 5 |
| `--marker-length-mm` | Side of one marker, in millimeters | 3.5 |
| `--dictionary` | ArUco dictionary, an OpenCV `DICT_` name | `DICT_4X4_50` |

Across and down matter. Count them with the board held the way the markers read upright, and
do not swap them: a 5 by 3 board entered as 3 by 5 finds no board at all, so every photo is
skipped. The square and marker sizes only set the scale of the result, so measure them
carefully but do not expect a wrong size to be skipped. For example, for a board with 7 across,
5 down, 8 mm squares, 5.5 mm markers and the `DICT_5X5_100` dictionary:

```bash
apriltag-calibrate --images-dir calibration_images --squares-x 7 --squares-y 5 \
  --square-length-mm 8 --marker-length-mm 5.5 --dictionary DICT_5X5_100
```

**2. Take 25 to 40 photos** of the board with the camera you want to calibrate:

- the whole board in view, sharp and well lit
- varied angles and distances, and the board in different parts of the frame
- the same resolution for every photo and the same camera settings you will use later
- PNG, JPG or JPEG files, all in one folder

At least 10 usable photos are required. Photos where the board is blurry or partly out of
frame are skipped and reported.

**3. Run it:**

```bash
apriltag-calibrate --images-dir calibration_images --out calib.yaml
```

You can try it without a camera on the sample photos in `demo_resources/demo_calibration_images`.
The end of the output looks like this:

```text
=== Calibration Result ===
Kept frames: 20 / 24
RMS reprojection error: 1.2886 pixels

Use these in AprilTag runner:
  --fx 288.796002 --fy 282.099509 --cx 672.308933 --cy 653.322221
Image size used: 1280x1024 (WxH)
```

Copy the `--fx --fy --cx --cy` line into your `apriltag-runner` command. The numbers only fit
photos of the size shown on the `Image size used` line. The RMS error is how well the result fits
your photos, in pixels, and lower is better. Photos marked `<-- high` in the per-photo list
are the ones that fit worst, and retaking them usually helps. The full result is saved to
`calib.yaml`. Use `--debug-dir <folder>` to save pictures of the skipped photos, to see what
went wrong.

## Logging

`apriltag-runner` and `apriltag-calibrate` write diagnostics (warnings, errors, progress) through
Python's `logging` to stderr, in the same format as the IOC, so stdout holds only results such as
detections, poses and the calibration. Both take `--log-level` (`DEBUG`, `INFO`, `WARNING` or
`ERROR`, default `INFO`) and `--log-file` (also log to a rotating file):

```bash
apriltag-runner --image tag.png --log-level DEBUG --log-file runner.log
```

## As a library

The package can also be used from your own Python code:

```python
import cv2
from apriltag_reader import AprilTagDetector

detector = AprilTagDetector(
    families="tag36h11", tag_size=0.05, fx=900, fy=900, cx=640, cy=360, pose_window=5
)
frame = cv2.imread("tag.png", cv2.IMREAD_UNCHANGED)  # or a frame from a camera backend
for tag in detector.detect(frame):
    print(tag.tag_id, tag.center)
    if tag.has_pose:
        print(tag.translation, tag.quaternion, tag.rpy_deg)
```

`detect` takes gray or color, 8 or 16 bit frames and returns plain `Tag` objects. Each detector
keeps its own pose history. The lower level functions (`detect_tags`, `preprocess`,
`filter_pose`, the rotation helpers) and the camera backend
`apriltag_reader.cameras.vimba.open_stream(cam_id, exposure_us, gain)` can be called directly. Their
signatures are kept as they are, because the IOC and code that imports the package call them.

## EPICS IOC Mode

This section is for control-system users. EPICS is software used at labs and beamlines to
monitor and control instruments. Skip it if you do not use EPICS.

`apriltag-ioc` runs a Channel Access IOC (built with [Caproto](https://caproto.github.io/caproto/)) that reads AprilTags from an Allied Vision camera on request and publishes the result as PVs. The IOC currently supports Allied Vision (Vimba X) cameras only. Unlike the command line tool, which streams every frame, the IOC works on demand: a client writes `1` to `TRIGGER`, the IOC captures one fresh frame, and the result appears in the PVs.

### Quick start

```
pip install ".[epics]"             # once; installs Caproto and the apriltag-ioc command
apriltag-ioc --camera-id <camera-id> --prefix APRILTAG:
```

`<camera-id>` is the Vimba camera ID (`DEV_...`). If the ID does not exist, the error lists the available cameras. Without installing the package, `python3 -m apriltag_reader.epics_ioc` runs the same program with `PYTHONPATH=src`.

The IOC starts disabled. In another terminal:

```
caproto-put APRILTAG:ENABLE 1
caproto-put --notify --timeout 30 APRILTAG:TRIGGER 1
caproto-get -S APRILTAG:STATUS
caproto-get -t APRILTAG:ID
```

`--notify` makes the put wait until the capture has finished, and `--timeout` must be longer than the capture takes (about 2.5 s by default, see [Keep-open mode](#keep-open-mode)). Without `--notify`, `caproto-put` returns immediately and you read the result afterwards, for example by watching `SEQ`. `-S` prints a string PV as text. Only Caproto's command-line tools were tested. EPICS Base `caget` and `caput` (`caput -c` waits for completion) speak the same protocol but were not tried.

### PVs

All names start with the `--prefix` (default `APRILTAG:`). The prefix is used exactly as given, so a site prefix with braces such as `XF:07BM-ES{AprilTag:1}` works as it is. (Caproto itself treats `{...}` in a prefix as a macro; the IOC escapes the braces for you. Do not double them yourself, or the PV names will contain `{{`.) Quote a prefix with braces in the shell: `--prefix 'XF:07BM-ES{AprilTag:1}'`.

| PV | Type | Access | Meaning |
| --- | --- | --- | --- |
| `ENABLE` | int | read/write | `1` allows captures, `0` blocks them and releases the camera. Only 0 and 1 are accepted. Starts at 0. |
| `TRIGGER` | int | read/write | Write `1` to capture and process one frame. Other values are ignored. Always reads back 0. |
| `TARGET` | int | read/write | Tag ID the client expects, or `-1` (default) to require exactly one visible tag. Values below -1 are rejected. |
| `STATUS` | string | read-only | State or outcome, see [Status values](#status-values). Starts at `DISABLED`. |
| `ID` | int | read-only | The selected tag ID, or `-1` when no single tag is selected. |
| `IDS` | string | read-only | All unique detected IDs, sorted, comma separated (for example `3,11,19`). Read it as a long string. |
| `COUNT` | int | read-only | Number of unique detected IDs. |
| `SEQ` | int | read-only | Counts finished triggers. See [How a trigger works](#how-a-trigger-works). |
| `X`, `Y`, `Z` | double | read-only | Position of the selected tag in the camera frame, meters. |
| `QX`, `QY`, `QZ`, `QW` | double | read-only | Orientation of the selected tag as a quaternion, in x, y, z, w order (scalar part last). |
| `ROLL`, `PITCH`, `YAW` | double | read-only | The same orientation in degrees, as the runner prints it. |

`IDS` is declared 200 characters long. In testing, Caproto returned a 239-character value (60 tags) in full, but other clients were not tried. For a long list, `COUNT` and the log are the reliable record.

### Reading the result from Python

A program can drive the IOC with Caproto's client. `STATUS` is a long string, and Channel Access
sends it as an array of characters, so read it as bytes. Reading it with `data_type="string"`
returned a single character or raised an error in testing:

```python
from caproto.threading.client import Context

ctx = Context()
enable, trigger, status, tag_id = ctx.get_pvs(
    "APRILTAG:ENABLE", "APRILTAG:TRIGGER", "APRILTAG:STATUS", "APRILTAG:ID"
)
enable.write(1, wait=True)
trigger.write(1, wait=True, timeout=30)  # returns when the capture has finished
print(bytes(status.read().data).decode())  # for example "OK"
print(int(tag_id.read().data[0]))  # the selected tag ID, or -1
```

Check `STATUS` before using `ID`: `ID` is `-1` unless `STATUS` is `OK`. This was run against the IOC
with a fake camera; it was not run against a real camera.

### Status values

| `STATUS` | Meaning |
| --- | --- |
| `DISABLED` | `ENABLE` is 0. Detection results are cleared. |
| `STARTING` | With `--keep-open`: `ENABLE` was set to 1 and the camera is still opening (several seconds). A trigger sent now waits for it. |
| `READY` | `ENABLE` is 1 and no capture has run yet. With `--keep-open`, the camera is open. |
| `ACQUIRING` | A capture is running. Result PVs are cleared. |
| `OK` | One tag was selected, see [Which tag is selected](#which-tag-is-selected). |
| `NO_TAG` | The frame contained no tag. |
| `MULTIPLE` | Several tags were visible and `TARGET` is -1, so none was selected. |
| `TARGET_NOT_FOUND` | Tags were visible, but not the one in `TARGET`. |
| `CAMERA_TIMEOUT` | No frame arrived within `--frame-timeout`. |
| `ERROR` | The camera or detector failed. The log has the reason. |

### How a trigger works

1. If `ENABLE` is not 1, or a capture is already running, the trigger is ignored and logged. Nothing changes and `SEQ` does not move.
2. `STATUS` becomes `ACQUIRING` and the result PVs are cleared (`ID` -1, `IDS` empty, `COUNT` 0, pose at its default).
3. The IOC captures one frame that arrives after the trigger and detects tags in it. Capture and detection run in a worker thread, so other clients can still read PVs meanwhile.
4. The result PVs and `STATUS` are updated, then `SEQ` is incremented last, whatever the outcome (including `ERROR` and `CAMERA_TIMEOUT`).

A client can therefore read `SEQ`, write `TRIGGER`, and wait for `SEQ` to change. When it changes, the other PVs already hold the final result of that trigger.

### Which tag is selected

The IOC never picks one of several visible tags by detector order.

| Tags detected | `TARGET` | `ID` | `STATUS` |
| --- | --- | --- | --- |
| none | any | -1 | `NO_TAG` |
| exactly one | -1 | that tag | `OK` |
| several | -1 | -1 | `MULTIPLE` |
| `TARGET` among them | the tag ID | the tag ID | `OK` |
| `TARGET` not among them | the tag ID | -1 | `TARGET_NOT_FOUND` |

### Pose

Pose is computed only when `--tag-size` (meters) and all four intrinsics `--fx --fy --cx --cy` (pixels) are given, as in the runner. Without them the pose PVs stay at 0 (`QW` at 1). The pose PVs are also reset to that default whenever no single tag is selected (`NO_TAG`, `MULTIPLE`, `TARGET_NOT_FOUND`, a camera error, a timeout, or `ENABLE` set to 0), so they never describe a different tag than `ID`.

The detector's tag frame is flipped relative to the camera, so a tag facing the camera reads a roll near +/-180 degrees, which can jump between +180 and -180. Use the quaternion if that matters. The IOC does not smooth poses over several frames (the library's `pose_window` option), because each trigger is a single frame. As for the runner, pose accuracy has not been measured against ground truth (see [Limitations](#limitations)).

```
apriltag-ioc --camera-id <camera-id> --tag-size 0.05 --fx 1200 --fy 1200 --cx 640 --cy 512
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--camera-id` | required | Vimba camera ID. |
| `--prefix` | `APRILTAG:` | PV name prefix, used as given. Braces are allowed (quote them in the shell). |
| `--families` | `tag36h11` | Exactly one tag family: `tag16h5`, `tag25h9`, `tag36h11`, `tagCircle21h7`, `tagCircle49h12`, `tagCustom48h12`, `tagStandard41h12` or `tagStandard52h13`. |
| `--exposure-us` | camera setting | Exposure time in microseconds. |
| `--gain` | camera setting | Camera gain. |
| `--frame-timeout` | `5.0` | Seconds to wait for a frame after streaming starts. |
| `--keep-open` | off | Keep the camera streaming between triggers. |
| `--tag-size`, `--fx`, `--fy`, `--cx`, `--cy` | none | Tag size and camera intrinsics, for pose. |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |
| `--log-file` | none | Also log to this file. |

The IOC takes exactly one family and exits at startup for an unknown one or for several. With several families the detector library misses tags, can report a wrong ID, and some combinations crash it. The IOC does not use the runner's preprocessing options (CLAHE, sharpening, upscaling), and it does not smooth poses over time.

### Keep-open mode

By default the camera is opened for each trigger, which takes about 2.5 s. With `--keep-open` the IOC keeps the camera streaming between triggers, so a trigger takes well under a second (about 0.4 s). Both figures were measured on one Allied Vision GigE camera and will differ on other setups. It still uses only a frame that arrives after the trigger, never one captured earlier.

The camera is opened when `ENABLE` is set to 1, not on the first trigger: the put returns at once, `STATUS` shows `STARTING` while the camera opens and then `READY`. Enable the IOC ahead of the first read so that read is as fast as the rest. A trigger sent while it is still `STARTING` waits for the camera, and if the camera cannot be opened `STATUS` becomes `ERROR` and the next trigger tries again.

The catch is that the IOC holds the camera, so other programs (including `apriltag-runner`) cannot open it until you write `0` to `ENABLE` or stop the IOC. If the camera fails or times out, the IOC lets go of it and opens it again on the next trigger. A camera that is unplugged while idle is noticed only at the next trigger.

### Logging

The IOC logs with Python's `logging` to stderr, which journald captures, and optionally to a rotating file (10 MB, 5 old files kept):

```
apriltag-ioc --camera-id <camera-id> --log-level INFO --log-file /var/log/apriltag-ioc.log
```

Each line has an ISO 8601 timestamp with its UTC offset, a level and the logger name. Caproto's own messages (clients connecting and disconnecting) go to the same place.

What gets logged:

* **Startup and shutdown:** version, prefix, camera, family, `--keep-open`, whether pose is on, and a line when the IOC stops (a crash is logged with its traceback).
* **Every trigger:** one line with the `SEQ` number, the client that wrote it, the outcome status, all detected IDs, the target, the selected ID, whether a pose was published, the camera, the mode and the time taken. A failed trigger is logged at `ERROR` with a traceback, and a camera timeout at `WARNING`.
* **Who changed what:** every write to `ENABLE`, `TRIGGER` and `TARGET` is logged with the client's user name and host, as the client reports them. Channel Access does not authenticate this, so it identifies who to ask, not who can be trusted. Rejected writes are logged at `WARNING` with the reason.
* **Camera events:** opened, released after a timeout or error, and closed.

Messages from the camera layer itself, such as `Camera ... not found. Available: [...]`, are logged at `ERROR` with a timestamp, just before the `ERROR` line for the trigger. The log files contain user and host names, so keep them on the machine and out of the repository.

### Security and limitations

* The IOC has **no access control**. Any client that can reach it can write `ENABLE`, `TRIGGER` and `TARGET`. Limit exposure with `EPICS_CAS_INTF_ADDR_LIST`, a firewall, or an EPICS gateway.
* One IOC process serves one camera. For several cameras, run one IOC per camera with a different `--prefix`.
* A trigger waits for the capture, so a camera that never delivers frames makes a trigger last `--frame-timeout` seconds.
* Not tested: runs of many hours, a camera unplugged and replugged, EPICS clients other than Caproto's tools, and pose accuracy against ground truth.

### Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `STATUS` is `ERROR` | See the log line for the trigger. Common causes are a wrong camera ID (the message above it lists the available cameras), `vmbpy` not installed, or `VmbTransportLayerError` (set `GENICAM_GENTL64_PATH`, see above). |
| `STATUS` is `CAMERA_TIMEOUT` | No frame within `--frame-timeout`. Check the camera connection and settings, or raise the timeout. |
| `TRIGGER` does nothing | `ENABLE` is 0, or a capture is still running. The log says which. |
| `caproto-put` returns at once and `STATUS` is still `ACQUIRING` | The put does not wait for the capture. Add `--notify --timeout 30`, or wait for `SEQ` to change. |
| A second program cannot open the camera | The IOC is running with `--keep-open`. Write `0` to `ENABLE` or stop the IOC. |
| The IOC exits at startup with a family error | Use exactly one of the families listed under [Options](#options). |
| Pose PVs stay at 0 | `--tag-size` or an intrinsic is missing, or no single tag was selected. |
| No PVs are visible from another machine | Check `EPICS_CA_ADDR_LIST` on the client, `EPICS_CAS_INTF_ADDR_LIST` on the IOC, and any firewall between them. Channel Access uses port 5064 by default. |


---

## Adding a camera backend

A backend in `apriltag_reader/cameras/` provides `open_stream(...)`, a context manager that
yields a `queue.Queue` of numpy frames (and `None` when the source ends). Wire it into
`open_source` in `cameras/__init__.py`. `cameras/opencv.py` is the simplest example.

## Tests

```bash
pip install ".[epics]" pytest
pytest
```

The OpenCV camera backend is tested without hardware by reading a synthetic video file. The IOC
is tested with a fake camera and needs the `epics` extra, otherwise its tests are skipped.
The Vimba backend needs a real camera and is not covered.

## Limitations

- Pose accuracy has not been measured against ground truth. Treat positions as estimates and
  check them against a known distance before relying on them.
- Only a single tag family per run is supported. `pupil-apriltags` multi-family
  detection is unreliable in the version tested: tags are missed or given a wrong ID. The runner,
  the IOC and `AprilTagDetector` reject more than one family. The lower level `detect_tags`
  function does not check.
- `--exposure-us` and `--gain` with `--device` depend on the camera driver.
- `--device` accepts only a camera index or an existing file. Network URLs (`rtsp://`, `http://`)
  and other kinds that OpenCV and FFmpeg would open, such as `tcp://` and `concat:`, are refused.

## AI Disclosure

AI tools were used in developing this project. See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
Contributor guidance is in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

BSD 3-Clause, see [LICENSE](LICENSE). The U.S. Government license terms and disclaimer are in
[LICENSE_README](LICENSE_README).
