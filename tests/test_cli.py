"""Tests for the command line: --families check, --device, and the logging options."""

import logging
import sys

import cv2
import pytest
from test_apriltag_runner import TAG_ID, render_tag_yawed

from apriltag_reader import cli


@pytest.fixture(autouse=True)
def clean_loggers():
    yield
    for name in ("apriltag_reader", "caproto"):
        log = logging.getLogger(name)
        for h in list(log.handlers):
            log.removeHandler(h)
            h.close()
        log.setLevel(logging.NOTSET)


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["apriltag-runner", *argv])
    return cli.parse_args()


# ---------- --families ----------


def test_families_with_a_trailing_comma_is_accepted(monkeypatch):
    assert parse(monkeypatch, "--image", "a.png", "--families", "tag16h5,").families == "tag16h5"


def test_several_families_are_a_usage_error(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        parse(monkeypatch, "--image", "a.png", "--families", "tag36h11,tag16h5")
    assert exc.value.code == 2
    assert "exactly one tag family" in capsys.readouterr().err


def test_unknown_family_is_a_usage_error(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        parse(monkeypatch, "--image", "a.png", "--families", "tag99h9")
    assert exc.value.code == 2
    assert "unknown tag family" in capsys.readouterr().err


# ---------- sources ----------


def test_device_is_a_source(monkeypatch):
    args = parse(monkeypatch, "--device", "clip.mp4")
    assert (args.device, args.image, args.cam_id) == ("clip.mp4", None, None)


def test_device_and_image_are_mutually_exclusive(monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--device", "0", "--image", "a.png")


# ---------- logging options ----------


def test_log_defaults(monkeypatch):
    args = parse(monkeypatch, "--image", "a.png")
    assert (args.log_level, args.log_file) == ("INFO", None)


def test_log_level_must_be_a_known_level(monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--image", "a.png", "--log-level", "LOUD")


# ---------- end to end ----------


def test_main_reads_a_video_file_and_logs_to_a_file(monkeypatch, tmp_path, capsys):
    img, *_ = render_tag_yawed(0)
    video = tmp_path / "tags.avi"
    h, w = img.shape[:2]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    assert writer.isOpened()
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for _ in range(3):
        writer.write(bgr)
    writer.release()

    log = tmp_path / "run.log"
    monkeypatch.setattr(
        sys, "argv", ["apriltag-runner", "--device", str(video), "--log-file", str(log)]
    )
    cli.main()

    assert f"ids=[{TAG_ID}]" in capsys.readouterr().out
    text = log.read_text()
    assert "End of stream." in text
    assert "INFO apriltag_reader.cli:" in text
