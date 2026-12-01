"""
logging.py  [Logging setup: configured once, shared by every module]
====================================================================
Purpose   Configure the root logger from the `logging` section of config.yaml
Input     Loaded config: logging.level, logging.log_file, logging.format (all optional)
Output    Console handler + append-mode file handler on the root logger
Called by main.py (and utils.run_command for each stage's own CLI), once, before any work

Why it matters
- One place decides level, format and destination; modules never configure logging
- Every module gets its logger with logging.getLogger(__name__), so its messages flow to the
  root logger and share these settings, named by module (e.g. "src.train")
- The log file is opened in append mode, so each run adds to the history instead of erasing it

Note      This module is src.logging; `import logging` elsewhere still means the standard
          library because the pipeline always runs as a package (python -m src.<module>).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

DEFAULT_LEVEL = "INFO"
DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_FILE_MODE = "a"  # append: every run adds to the same log file
LEVEL_NAMES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# Set on every handler this module installs, so a later call replaces only those handlers.
_OWNED = "_pipeline_handler"


def logging_settings(cfg: Mapping[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    """Read and validate the ``logging`` section of the config.

    Args:
        cfg: Loaded configuration; the ``logging`` section and each key in it
            are optional.
        root: Folder that a relative ``logging.log_file`` resolves against.

    Returns:
        ``{"level": int, "log_file": Path | None, "format": str}``, e.g.
        ``{"level": 20, "log_file": Path("logs/pipeline.log"), "format": "..."}``.

    Raises:
        ValueError: If ``logging.level`` is not a standard level name, or
            ``logging.format`` is not a non-empty string.
    """
    settings = cfg.get("logging") or {}
    level_name = str(settings.get("level", DEFAULT_LEVEL)).upper()
    if level_name not in LEVEL_NAMES:
        raise ValueError(f"logging.level must be one of {', '.join(LEVEL_NAMES)}, got {level_name!r}")
    log_format = settings.get("format", DEFAULT_FORMAT)
    if not isinstance(log_format, str) or not log_format.strip():
        raise ValueError(f"logging.format must be a non-empty string, got {log_format!r}")
    log_file = settings.get("log_file")
    return {
        "level": logging.getLevelName(level_name),
        "log_file": Path(root) / log_file if log_file else None,
        "format": log_format,
    }


def reset_logging() -> None:
    """Remove and close the handlers :func:`setup_logging` installed.

    Handlers added by anything else (for example pytest's log capture) are
    left untouched.

    Returns:
        None.
    """
    root_logger = logging.getLogger()
    for handler in [h for h in root_logger.handlers if getattr(h, _OWNED, False)]:
        root_logger.removeHandler(handler)
        handler.close()


def setup_logging(cfg: Mapping[str, Any], root: Path = Path(".")) -> int:
    """Configure the root logger: console output plus an append-mode log file.

    Call it once at the start of an entry point. Calling it again replaces
    the handlers it installed before, so messages are never duplicated.

    Args:
        cfg: Loaded configuration, see :func:`logging_settings`.
        root: Folder that a relative ``logging.log_file`` resolves against.

    Returns:
        The numeric level applied, e.g. ``logging.INFO``.

    Raises:
        ValueError: If the logging settings are invalid.
        OSError: If the log file or its folder cannot be created.
    """
    settings = logging_settings(cfg, root)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings["log_file"] is not None:
        settings["log_file"].parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(settings["log_file"], mode=LOG_FILE_MODE, encoding="utf-8"))

    reset_logging()
    root_logger = logging.getLogger()
    root_logger.setLevel(settings["level"])
    formatter = logging.Formatter(settings["format"])
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _OWNED, True)
        root_logger.addHandler(handler)
    return settings["level"]
