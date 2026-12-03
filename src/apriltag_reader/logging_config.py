"""Shared logging setup for the apriltag-reader commands."""

import logging
import logging.handlers

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


def setup_logging(level="INFO", log_file=None):
    """Send this package's and caproto's log records to stderr and optionally a file.

    Calling it again replaces the handlers it added before, so lines are not logged twice.

    Parameters
    ----------
    level : str or int, default "INFO"
        Logging level, such as ``"DEBUG"`` or ``"WARNING"``.
    log_file : str, optional
        Also write to this file, rotated at 10 MB with 5 old files kept.

    Returns
    -------
    list of logging.Handler
        The handlers that were added.
    """
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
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
