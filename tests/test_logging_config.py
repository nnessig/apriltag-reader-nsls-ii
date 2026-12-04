"""Tests for the shared logging setup."""

import logging

import pytest

from apriltag_reader.logging_config import setup_logging


@pytest.fixture(autouse=True)
def clean_loggers():
    yield
    for name in ("apriltag_reader", "caproto"):
        log = logging.getLogger(name)
        for h in list(log.handlers):
            log.removeHandler(h)
            h.close()
        log.setLevel(logging.NOTSET)


def test_setup_logging_sets_level_on_both_loggers():
    setup_logging("DEBUG")
    assert logging.getLogger("apriltag_reader").level == logging.DEBUG
    assert logging.getLogger("caproto").level == logging.DEBUG


def test_setup_logging_twice_does_not_duplicate_handlers():
    setup_logging("INFO")
    setup_logging("INFO")
    assert len(logging.getLogger("apriltag_reader").handlers) == 1


def test_setup_logging_leaves_other_handlers_alone():
    other = logging.NullHandler()
    logging.getLogger("apriltag_reader").addHandler(other)
    setup_logging("INFO")
    assert other in logging.getLogger("apriltag_reader").handlers


def test_setup_logging_writes_to_file(tmp_path):
    path = tmp_path / "run.log"
    handlers = setup_logging("INFO", log_file=str(path))
    assert len(handlers) == 2
    logging.getLogger("apriltag_reader.test").info("hello")
    for h in handlers:
        h.flush()
    assert "INFO apriltag_reader.test: hello" in path.read_text()
