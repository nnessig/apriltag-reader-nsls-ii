# AGENTS.md — apriltag-reader

Per-repository agent instructions for **apriltag-reader**: a Python
package that detects AprilTags in still images, video files, OpenCV camera
indexes or an Allied Vision (AVT) camera via the Vimba X SDK, estimates
6-DoF poses, calibrates cameras, and can serve results as EPICS PVs
(`apriltag-ioc`).

## Git policy

The agent must never create commits, tags, or push to remotes. The
user commits manually outside the agent session. Allowed:

- Read-only: `git status`, `git diff`, `git log`, `git show`,
  `git blame`, `git ls-files`
- Local staging: `git add` to prepare changes for the user's review
- File moves: `git mv` (does not create a commit)
- Branch ops without commits: `git switch`, `git restore`, `git stash`

Forbidden: `git commit`, `git push`, `git tag`, `git merge` with
merge commit, `git cherry-pick`, `git revert`, history rewrites.

### Commit attribution

When suggesting a commit message for work the agent materially
contributed to, end it with an `Assisted-by` trailer naming the tool and
the model, in the form `AGENT:MODEL`, for example:

```text
Assisted-by: claude-code:claude-sonnet-5-5
```

Name the model that was actually used, never the harness that ran it. If
more than one model materially contributed, add one line per model. Do not
guess the model. If the model is unknown, say so instead of omitting the
trailer. Put all trailer lines in the final `-m` of the suggested command,
so they stay one block. Never add `Signed-off-by` for the user. See
[AI_DISCLOSURE.md](AI_DISCLOSURE.md) for the project's AI-use
disclosure.

## Destructive operations

Ask the user before any destructive operation, including:

- `rm -rf` or any recursive delete
- `git clean -fd`, `git reset --hard`
- Force operations (`-f`, `--force`, `--force-with-lease`)
- Large refactors touching many files
- Anything that rewrites history or discards uncommitted work
- Deleting or overwriting files in `calibration_images/`,
  `tag_images/`, or `output/`. They are gitignored, so they cannot be
  recovered from git.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/apriltag_reader/` | Main package: `preprocessing`, `detector`, `pose`, `rendering`, `families`, `logging_config` (shared, no Vimba imports), `api.py` (`AprilTagDetector`, `Tag`), `cameras/` (`opencv.py` for a video file or camera index, `vimba.py` for Vimba X, `open_source` to pick one), `calibration.py` (Charuco calibration, the `apriltag-calibrate` command), `epics_ioc.py` (Caproto IOC, the `apriltag-ioc` command) and `epics_ioc_camera.py` (its camera lifecycle, no Caproto), `cli.py` (args, `main()`, the `apriltag-runner` command: image and camera modes) |
| `calibration_images/`, `tag_images/`, `output/` | User data folders. Contents are gitignored; only `.gitkeep` is tracked |
| `demo_resources/` | Demo images and a README for the demo video walkthrough |
| `tests/` | pytest suite. `test_epics_ioc.py` and `test_epics_ioc_edge_cases.py` drive the IOC with a fake camera and need Caproto |
| `pyproject.toml`, `.pre-commit-config.yaml`, `noxfile.py` | Project metadata, ruff and pytest settings, lint hooks, task runner |
| `.github/` | CI workflow and Dependabot config |
| `README.md`, `CONTRIBUTING.md`, `AI_DISCLOSURE.md` | Docs |

The README documents the CLI flags. Keep it in sync with
`parse_args()` in `src/apriltag_reader/cli.py`, `parse_args()` in
`src/apriltag_reader/epics_ioc.py` (its "EPICS IOC Mode" section also lists
every PV and status value), and the arguments in
`src/apriltag_reader/calibration.py`.

## Running and verifying

Tests live in `tests/` (run with `pytest`) and run with the lint checks in
GitHub Actions (`.github/workflows/ci.yml`). The tests need no camera:
the OpenCV backend reads a synthetic video file. They do not cover the
Vimba backend or a real camera, so verify those by running the code. The IOC tests need Caproto (`pip install caproto`, or the
`epics` extra) and are skipped without it, so a green run that skipped them
proves nothing about the IOC. CI installs Caproto for this reason. Add or update tests with any change to detection,
pose filtering, or calibration behavior.

Linting and formatting use ruff, configured in `pyproject.toml`, via
pre-commit (`.pre-commit-config.yaml`, which also runs `codespell` and
basic file-hygiene hooks). Run the checks on the files you changed
before suggesting a commit:

```bash
pre-commit run --files <path1> <path2> ...
```

Hooks like `ruff-format` and `ruff-check --fix` modify files in
place. Report which files a hook changed. If a hook fails to install
or run, report that and stop. Do not skip hooks with `SKIP=...`. The
`.pre-commit-config.yaml`, `zizmor.yaml`, and `.github/**/*.yml` need
their `!` exceptions in `.gitignore` because `*.yaml` and `*.yml` are
ignored.

- Image mode and the shared modules (`preprocessing`, `detector`, `pose`,
  `rendering`) must not import `vmbpy`.
- `calibration.py` needs only `numpy` and `opencv-contrib-python`.
- `pupil_apriltags` is required. `vmbpy` is optional and is detected at
  import time in `src/apriltag_reader/cameras/vimba.py` (`_vimba_available`). Camera mode exits with an error if
  it is missing.

```bash
pip install ".[epics]" pytest
apriltag-runner --image tag_images/<file>.png --save-debug
apriltag-calibrate \
    --images-dir demo_resources/demo_calibration_images \
    --out output/camera_charuco_calib.yaml
```

`tag_images/` is empty in a fresh clone, so supply an image yourself.
The Vimba backend needs real hardware and the Vimba X SDK. Do not claim
camera behavior is verified unless it was actually run. Say what was and
was not exercised.

## Repo-specific knowledge

### Gitignored paths

`.gitignore` excludes the contents of `output/`, `calibration_images/`
and `tag_images/`, plus `*.yaml`, `*.yml`, `*_gray.png`,
`*_overlay.png`, `*_edges_overlay.png`, and `*.log`. Consequences:

- Calibration YAML written to `output/` is never tracked.
- A **new** `.yml`/`.yaml` file needs `git add -f` or a `!` exception in
  `.gitignore`. Tell the user rather than force-adding silently.
- `demo_resources/demo_calibration_images/*.png` are tracked. Do not
  regenerate or reformat them.

### Calibration board

`calibration.py` defaults to the README board: 5 × 3 squares, 5 mm
square size, 3.5 mm marker size, `DICT_4X4_50` (generated with
calib.io). `--squares-x`, `--squares-y`, `--square-length-mm`,
`--marker-length-mm` and `--dictionary` change it, and the printed board
must match. If the defaults change, update the README's calibration
section and say so in the PR. A "0 good frames kept" failure usually means the squares
are too small to resolve, not a code bug. See the README's
troubleshooting section.

### Pose estimation and units

- `--tag-size` is in **meters**. `--fx/--fy/--cx/--cy` are in
  **pixels**. Pose is only computed when all of them are given.
- `apriltag-calibrate` prints the `--fx/--fy/--cx/--cy` values to
  paste into `apriltag-runner`. Keep that output format stable, as
  the README shows it.
- The calibration YAML includes the distortion coefficients, but
  `apriltag-runner` does not read the YAML. Intrinsics are passed
  only via flags.

### EPICS IOC interface

`apriltag-ioc` (`src/apriltag_reader/epics_ioc.py`, Caproto) serves one
camera as PVs under `--prefix` (default `APRILTAG:`). Keep these stable,
since beamline clients depend on them: `ENABLE`, `TRIGGER`, `TARGET`,
`STATUS`, `ID`, `IDS`, `COUNT`, `SEQ`, `X`, `Y`, `Z`, `QX`, `QY`, `QZ`, `QW`,
`ROLL`, `PITCH`, `YAW`. The README lists types, status values and meanings.
Rules the code and tests rely on:

- A trigger captures one frame that arrives after the trigger. `SEQ` is
  incremented last, after the other PVs, for every trigger that ran (also
  `ERROR` and `CAMERA_TIMEOUT`), never for an ignored one.
- The IOC never selects a tag by detector order: one tag with `TARGET=-1`
  is `OK`, several is `MULTIPLE`, and `TARGET` picks one. Pose PVs are reset
  whenever no single tag is selected.
- All camera work runs on one worker thread (`CameraCapture` in
  `epics_ioc_camera.py`: `ThreadPoolExecutor`, `max_workers=1`), never on the event loop and never with `asyncio.to_thread`.
  With `--keep-open` the stream is opened, read and closed on that thread.
  `--keep-open` holds the camera, so it must be released on `ENABLE=0`,
  after any camera error or timeout, and at exit.
- `--families` accepts exactly one family from `KNOWN_FAMILIES` (in
  `families.py`, checked by `validate_family`).
  pupil-apriltags only uses the last of several families, and building
  detectors for several families in one process corrupts the heap at random.
  Never add a test that builds detectors for many families in one process.
- Logging uses `logging` (`setup_logging` in `logging_config.py`), not `print`. Each trigger logs
  one line, and writes to `ENABLE`, `TRIGGER` and `TARGET` are logged with
  the client's user and host through a wrapper on `auth_write`. Log files
  contain user and host names, so never commit them.
- Test with `tests/test_epics_ioc.py` and `tests/test_epics_ioc_camera.py` (fake camera). For an end-to-end run,
  start the IOC as a subprocess on loopback with `EPICS_CA_SERVER_PORT`,
  `EPICS_CA_ADDR_LIST=127.0.0.1`, `EPICS_CA_AUTO_ADDR_LIST=NO` and
  `EPICS_CAS_INTF_ADDR_LIST=127.0.0.1` set, and talk to it with
  `caproto-put` and `caproto-get`. Say which of these, and whether a real
  camera, was exercised.

### Detector settings

`detect_tags` caches `pupil_apriltags.Detector` instances in
`_DETECTOR_CACHE` (in `src/apriltag_reader/detector.py`) keyed by settings. Do not construct a new detector
per frame, as this is a performance optimization for the camera loop.

### Debug output names

`--save-debug` writes `<base>_gray.png`, `<base>_overlay.png`, and
`<base>_edges_overlay.png`, where `<base>` comes from `--out` or the
input image name. These suffixes are matched by `.gitignore`. If one
changes, update `.gitignore` and the README.

## Documentation conventions

- Markdown, written in a neutral, practical register. No jokes or
  stylized voice.
- The README is both user guide and calibration guide. Update it in
  the same change as any flag, default, or workflow change.
- Never put camera IDs, credentials, or machine-specific absolute
  paths into code or docs beyond the existing `DEV_...` example IDs. Use
  placeholders like `<camera-id>` in new examples.
- `AI_DISCLOSURE.md` lists models and tools used. If the user says
  they used a new tool or model, update its front matter and tables
  rather than appending prose elsewhere.
