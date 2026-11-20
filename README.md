# Vimba AprilTag Reader

The `apriltag_reader` package (`src/apriltag_reader/`) is a flexible AprilTag detection tool that works with either:

* **Still images**, or
* **An Allied Vision (AVT) camera** using the **Vimba X** SDK.

It supports optional preprocessing, pose estimation, debug image saving, ROS 2 publishing (including TF frames), and an EPICS IOC (`apriltag-ioc`) that serves the detections as PVs. Run it with `python3 apriltag_runner.py ...` (a thin wrapper) or, after `pip install -e .`, with the `apriltag-runner` command; both accept the same flags. ROS 2 and Vimba X are imported only when `--ros` or `--cam-id` is used, and Caproto only by `apriltag-ioc`. The tool was built for real experimental use, so most features are designed to make the workflow easy, repeatable, and debuggable.

---

## Features

* Detect AprilTags from:

  * Images (`--image path/to/file.png`)
  * Live camera stream (`--cam-id DEV_XXXXXX`)
* Optional real-time image preprocessing:

  * CLAHE
  * Sharpening
  * Upscaling
  * Canny edge overlay
* Optional 6-DoF pose estimation (requires tag size + camera intrinsics)
* ROS 2 publishing:

  * `/apriltag_ids` (Int32MultiArray)
  * `/apriltag_poses` (PoseArray)
  * TF frames: `camera -> tag_<id>`
* Debug image saving:

  * `<basename>_gray.png`
  * `<basename>_overlay.png`
  * `<basename>_edges_overlay.png`
* Single-frame snapshot mode (for figures, calibration, etc.)
* EPICS IOC (`apriltag-ioc`): trigger a capture from any Channel Access client and read the detected IDs, a safely selected ID, a status, and the pose as PVs. See [EPICS IOC Mode](#epics-ioc-mode).

---

## Validation Status

**Calibration:** validated on a representative run. 20 of 24 images
were retained after filtering, with an RMS reprojection error of
1.2886 pixels. Calibration success depends strongly on imaging
conditions (full board visible, sharp focus, even lighting, enough
pixels per feature, low-distortion lens). See
[Camera Calibration](#camera-calibration-charuco).

**Detection:** validated under controlled conditions. Over a 516-frame
evaluation sequence, all visible tags were identified in 515 frames, a
per-frame detection success rate of **99.81%**. This measures whether
every visible tag was detected in a frame. It is not a pose accuracy.
Test conditions were bright, even lighting, manually focused optics,
tuned camera exposure and gain, rigidly mounted tags of appropriate
size, and the `tag36h11` family with an Allied Vision Mako G-131C GigE
camera. Detection was sensitive to lighting, focus, tag size in the
image, viewing angle, and reflections, and performance was worse under
uneven lighting. The single missed frame fits those known failure
modes. Results from other setups may differ.

**Pose output:** working in runtime testing with calibrated
intrinsics. The system produced pose output across continuous camera
streams. Optional temporal filtering is available (`--pose-window`,
`--pose-outlier-thresh`).

**Pose accuracy (6-DoF): not yet measured.** For each detected tag the
tool estimates the full 6-DoF pose: position (X, Y, Z) and orientation
(rotation), relative to the camera. Pose is only computed when
`--tag-size` and the camera intrinsics (`--fx --fy --cx --cy`) are
given. The translational and rotational error of these estimates has
not been verified against ground-truth positions, so no precision
figure is claimed. This testing is planned, for example at LIX once
that stage of implementation is reached.

**EPICS IOC:** exercised with the Vimba X SDK on one Allied Vision GigE camera, in the container and over Channel Access. This covered tag detection, target selection, a `--keep-open` run, clean shutdown, and pose output using placeholder (uncalibrated) intrinsics. It was also exercised against the SDK's simulated cameras and against a unit-test suite with a fake camera. Not tested: runs of many hours, a camera unplugged and replugged, EPICS clients other than Caproto's tools, and pose accuracy. See [EPICS IOC Mode](#epics-ioc-mode).

**Not yet implemented:** transforms into a robot coordinate frame.
Poses are relative to the camera only, and the tool is not used for
closed-loop robot motion.

Until pose accuracy is measured, treat reported poses as unverified.
Also recalibrate if the camera, lens, or focus changes.

---

## Installation

### Python dependencies

```
pip install -r requirements.txt
```

OpenCV is pinned to 4.9 through 4.13 in `requirements.txt`. See the note under
[Camera Calibration](#camera-calibration-charuco) for why. Only
`opencv-contrib-python` is installed. Do not also install `opencv-python`: both
provide the `cv2` module and overwrite each other's files.

ROS-provided Python packages (`rclpy`, `tf2_ros`, `std_msgs`, `geometry_msgs`)
and their dependencies `PyYAML` and `setuptools` come from apt (`ros-jazzy-*`,
`python3-yaml`, `python3-setuptools`), not from `requirements.txt`. The Docker
image installs all of them. Outside Docker, install ROS 2 Jazzy (Ubuntu 24.04, Python 3.12) and source
`/opt/ros/jazzy/setup.bash` before running `apriltag_runner.py` with `--ros`. Image mode does not need ROS 2.
`Jinja2` and `typeguard` are not needed by this project. They are only
requirements of `generate_parameter_library_py`, which is not installed here.

### Verify the installation

Inside the container (or any environment with ROS 2 sourced):

```
python3 check_container.py
python3 -m pip check
```

`check_container.py` imports every required module and reports a conflict if
more than one OpenCV pip package is installed. `vmbpy` is reported as optional.

### Optional (camera mode)

* Allied Vision **Vimba X SDK** installed
* Python module: `vmbpy` (provided with Vimba X)

### Optional (EPICS IOC mode)

Install the package with the optional Caproto dependency. This also installs the `apriltag-ioc` command:

```
python3 -m pip install -e ".[epics]"
```

The Docker image already includes Caproto. The IOC also needs the camera-mode requirements above. See [EPICS IOC Mode](#epics-ioc-mode).

### Optional (ROS 2 mode)

* ROS 2 (Jazzy) with Python bindings:

  * `rclpy`
  * `geometry_msgs`
  * `tf2_ros`

---

## Usage

### Run on an Image

Put your own image in `tag_images/` (the folder is empty in a fresh clone).
Output files are named after the image, or after `--out` if you pass it.

```
python3 apriltag_runner.py \
  --image tag_images/my_tag.png \
  --save-debug \
  --tag-size 0.025 \
  --fx 1200 --fy 1200 --cx 640 --cy 512
```

This will:

* Detect tags in the image
* Print detections to the terminal
* Save:

  * `my_tag_gray.png`
  * `my_tag_overlay.png`
  * `my_tag_edges_overlay.png`

---

### Run on an AVT Camera

Basic live detection with preview:

```
python3 apriltag_runner.py \
  --cam-id DEV_000F315BCAB1 \
  --preview
```

Grab a single frame and exit:

```
python3 apriltag_runner.py \
  --cam-id DEV_000F315BCAB1 \
  --single --save-debug --out frame_test
```

This will save debug images with the base name `frame_test`.

### Run an EPICS IOC for an AVT Camera

`apriltag-ioc` serves detections as EPICS PVs. See [EPICS IOC Mode](#epics-ioc-mode).

---

## ROS 2 Mode

Enable ROS 2 output with `--ros`.

Example:

```
python3 apriltag_runner.py \
  --cam-id DEV_000F315BCAB1 \
  --ros \
  --tag-size 0.025 \
  --fx 1200 --fy 1200 --cx 640 --cy 512 \
  --ros-rate 20 \
  --frame-id camera
```

This will publish:

* `/apriltag_ids` – `Int32MultiArray` of detected tag IDs
* `/apriltag_poses` – `PoseArray` of tag poses in the camera frame
* TF frames – one per tag: `camera -> tag_<id>`

---

## EPICS IOC Mode

`apriltag-ioc` runs a Channel Access IOC (built with [Caproto](https://caproto.github.io/caproto/)) that reads AprilTags from an Allied Vision camera on request and publishes the result as PVs. ROS 2 mode streams every frame. The IOC works on demand: a client writes `1` to `TRIGGER`, the IOC captures one fresh frame, and the result appears in the PVs.

### Quick start

```
pip install -e ".[epics]"        # once; installs Caproto and the apriltag-ioc command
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
| `QX`, `QY`, `QZ`, `QW` | double | read-only | Orientation of the selected tag as a quaternion, as in the ROS 2 poses. |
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

The detector's tag frame is flipped relative to the camera, so a tag facing the camera reads a roll near +/-180 degrees, which can jump between +180 and -180. Use the quaternion if that matters. The IOC does not apply the runner's pose filtering (`--pose-window`), because each trigger is a single frame. As for the runner, pose accuracy has not been measured against ground truth (see [Validation Status](#validation-status)).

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

The IOC takes exactly one family and exits at startup for an unknown one or for several. The detector only uses the last of several families, and some combinations crash it. The IOC does not use the runner's preprocessing options (CLAHE, sharpening, upscaling), and it has no `--pose-window`.

### Keep-open mode

By default the camera is opened for each trigger, which takes about 2.5 s. With `--keep-open` the IOC keeps the camera streaming between triggers, so a trigger takes well under a second (about 0.4 s). Both figures were measured on one Allied Vision GigE camera and will differ on other setups. It still uses only a frame that arrives after the trigger, never one captured earlier.

The camera is opened when `ENABLE` is set to 1, not on the first trigger: the put returns at once, `STATUS` shows `STARTING` while the camera opens and then `READY`. Enable the IOC ahead of the first read so that read is as fast as the rest. A trigger sent while it is still `STARTING` waits for the camera, and if the camera cannot be opened `STATUS` becomes `ERROR` and the next trigger tries again.

The catch is that the IOC holds the camera, so other programs (including `apriltag-runner`) cannot open it until you write `0` to `ENABLE` or stop the IOC. If the camera fails or times out, the IOC lets go of it and opens it again on the next trigger. A camera that is unplugged while idle is noticed only at the next trigger.

### Logging

The IOC logs with Python's `logging` to stdout, which journald and `podman logs` capture, and optionally to a rotating file (10 MB, 5 old files kept):

```
apriltag-ioc --camera-id <camera-id> --log-level INFO --log-file /var/log/apriltag-ioc.log
```

Each line has an ISO 8601 timestamp with its UTC offset, a level and the logger name. The container's clock is UTC. Caproto's own messages (clients connecting and disconnecting) go to the same place.

What gets logged:

* **Startup and shutdown:** version, prefix, camera, family, `--keep-open`, whether pose is on, and a line when the IOC stops (a crash is logged with its traceback).
* **Every trigger:** one line with the `SEQ` number, the client that wrote it, the outcome status, all detected IDs, the target, the selected ID, whether a pose was published, the camera, the mode and the time taken. A failed trigger is logged at `ERROR` with a traceback, and a camera timeout at `WARNING`.
* **Who changed what:** every write to `ENABLE`, `TRIGGER` and `TARGET` is logged with the client's user name and host, as the client reports them. Channel Access does not authenticate this, so it identifies who to ask, not who can be trusted. Rejected writes are logged at `WARNING` with the reason.
* **Camera events:** opened, released after a timeout or error, and closed.

Messages from the camera layer itself, such as `Camera ... not found. Available: [...]`, still go to stderr without a timestamp, just before the `ERROR` line for the trigger. The log files contain user and host names, so keep them on the machine and out of the repository.

### Running in the container

The image includes Caproto. The Vimba X SDK must be mounted (as `docker-compose.yml` already does), and its transport layers need `GENICAM_GENTL64_PATH`. Without it, `vmbpy` fails at startup with `VmbTransportLayerError`. `docker-compose.yml` does not set it yet, so pass it on the command line (or add it to the service's `environment`):

```
docker compose run --rm -e GENICAM_GENTL64_PATH=/opt/VimbaX/cti apriltag-reader \
    apriltag-ioc --camera-id <camera-id> --prefix APRILTAG:
```

The compose service uses host networking, so the IOC is reachable on the host's network interfaces. A log file under `/workspace/output/` (for example `--log-file /workspace/output/apriltag-ioc.log`) lands in the bind-mounted, gitignored `output/` folder. The IOC handles `SIGTERM` like Ctrl-C, so `docker stop` or a service manager stops it cleanly and releases the camera.

Standard EPICS environment variables apply (Caproto reads them), for example `EPICS_CAS_INTF_ADDR_LIST` to restrict which interfaces the IOC listens on, and `EPICS_CA_ADDR_LIST` on the client side. The camera and the IOC can run on a different machine from the client: the client only needs Channel Access to reach the IOC, so set `EPICS_CA_ADDR_LIST` (and `EPICS_CA_AUTO_ADDR_LIST=NO`) on the client to the IOC's address or broadcast address. This was tested with the IOC and client on two loopback addresses of one machine, not across a real network.

### Differences from ROS 2 mode

| | ROS 2 (`--ros`) | EPICS (`apriltag-ioc`) |
| --- | --- | --- |
| Acquisition | Streams continuously, rate limited by `--ros-rate` | One frame per `TRIGGER` |
| Tags published | All detected tags | All IDs, plus one selected tag |
| Pose | Every tag, plus TF frames | The selected tag only, as PVs. No TF |
| Pose filtering | `--pose-window` and related options | None |
| Preprocessing | `--clahe`, `--sharpen`, `--upscale` | Off |
| Tag families | `--families`, any string the detector accepts (several at once do not work reliably) | Exactly one |
| Entry point | `apriltag-runner --ros` | `apriltag-ioc` |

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

---

# Camera Calibration (Charuco)


⚠️ **Always measure your printed Charuco board before calibrating.**
Incorrect print scaling (e.g., "fit to page") is one of the most common causes of calibration failure.


Before using pose estimation with apriltag_runner.py, you should
calibrate the camera to obtain accurate intrinsic parameters (fx, fy,
cx, cy).

A helper script camera_calibration.py is included for this purpose. It
performs Charuco-based camera calibration using images of a Charuco
board.

---

Requirements

```
pip install -r requirements.txt
```

The opencv-contrib-python package is required for the cv2.aruco module.

**OpenCV version matters.** Use OpenCV 4.9 through 4.13 (pinned in
`requirements.txt`). On the same 24 demo images, 4.9 to 4.13 give an RMS
reprojection error of about 1.29 px, while 4.14 gives about 5.46 px and
different intrinsics. OpenCV 5.0 removed the Charuco calibration function this
script uses, so it fails there. The example output below was produced with
OpenCV 4.9 to 4.13. The cause of the 4.14 difference has not been identified.

---

Calibration Board

This script assumes the following Charuco board configuration:

* Squares: 5 × 3
* Square size: 5 mm
* Marker size: 3.5 mm
* Dictionary: DICT_4X4_50

Make sure your printed board matches these parameters or modify the file accordingly.

---

Preparing Calibration Images

1. Place the calibration images in the `calibration_images/` folder.

2. Supported formats:

   *.png
   *.jpg
   *.jpeg

3. Capture ~25–40 images of the Charuco board with:

   * Different orientations
   * Different positions in the frame
   * The board covering different parts of the image
   * Good lighting and sharp focus

The script automatically scans the selected folder and loads all images.

---

Running Calibration

Example:

```
python3 camera_calibration.py --images-dir calibration_images --out output/camera_charuco_calib.yaml
```

Optional flags:

```
--images-dir calibration_images      # folder containing calibration images
--out output/camera_charuco_calib.yaml   # output file name
--show                               # visualize detections during calibration
--min-markers 2                      # minimum detected ArUco markers per frame
```

Example with visualization:

```
python3 camera_calibration.py --images-dir calibration_images --show --out output/camera_charuco_calib.yaml
```

---

Example Output

```
=== Calibration Result ===
Kept frames: 20 / 24
RMS reprojection error: 1.2886 pixels

K (camera matrix):
[[290.13578038   0.         672.32394849]
 [  0.         283.41101199 653.22399757]
 [  0.           0.           1.        ]]

D (dist coeffs):
[ 0.0120927  -0.00889392 -0.0083376  -0.00296499  0.00127125]
```

The script will also print the parameters needed for apriltag_runner.py:

```
Use these in AprilTag runner:

--fx 290.135780
--fy 283.411012
--cx 672.323948
--cy 653.223998
```

Example usage with the AprilTag runner:

```
python3 apriltag_runner.py \
  --cam-id DEV_000F315BCAB1 \
  --tag-size 0.025 \
  --fx 290.135780 \
  --fy 283.411012 \
  --cx 672.323948 \
  --cy 653.223998
```

---

Output File

The calibration script saves a YAML file containing:

```
output/camera_charuco_calib.yaml
```

This file includes:

* Image width and height
* Camera matrix
* Distortion coefficients
* RMS reprojection error

This file can be archived for reproducibility or reused in other vision
pipelines.


---

## Common Calibration Failures & Fixes

The following are common real-world issues encountered when running the `camera_calibration.py` pipeline, along with their causes and fixes.

### Issue: "0 good frames kept"

**Symptoms:**
- ArUco markers are detected (visible with `--show`)
- Calibration still fails with zero usable frames

**Most likely cause:**
- Checkerboard squares are too small to resolve clearly

**Fix:**
- Use a **larger Charuco board** (e.g., 20–30 mm squares instead of 5 mm)

---

## Important Practical Tips

### 1. Verify Printed Board Dimensions

**Do NOT assume your printed board matches the intended size.**

Printer scaling (e.g., “fit to page”) can distort dimensions.

**Always:**
- Use a ruler or calipers
- Measure:
  - Checker square size
  - ArUco marker size

If they do NOT match your expected values:
- Update the parameters in the calibration script accordingly

---

### 2. Avoid Distorting Lenses

Camera lens distortion can significantly impact calibration quality.

Lenses with strong distortion (e.g., wide-angle or ultra-wide) can:
- Warp straight lines
- Make corner detection less reliable
- Increase calibration error

**Recommendation:**
- Use a standard (non-wide) lens
- Avoid wide-angle or ultra-wide lenses when possible

---

### 3. Keep the Board Flat

Printed paper boards can warp slightly.

Even small curvature:
- Breaks corner detection
- Reduces calibration accuracy

**Recommendation:**
- Mount the board on a **rigid flat surface**
  - (cardboard, foam board, etc.)

---

### 4. Image Quality Matters

Ensure:
- Good lighting
- Sharp focus
- Board fills a reasonable portion of the frame
- 25–40 images with varied angles

---

### 5. Debugging Tip

Use:

```
--show
```

This helps confirm:
- Markers are detected
- Whether corner detection is failing

---

## Quick Troubleshooting Checklist

If calibration fails:

1. Increase board size (most common fix)
2. Measure actual printed dimensions
3. Switch off ultra-wide lens
4. Ensure board is flat
5. Verify image quality

---

## AI Disclosure

AI tools were used in developing this project. See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) for details.

---

## License

This project is released under the BSD 3-Clause License. See [LICENSE](LICENSE). The
U.S. Government license terms and disclaimer are in [LICENSE_README](LICENSE_README).
