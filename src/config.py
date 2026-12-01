"""Load the YAML settings file that is the single source of truth for the pipeline."""
import logging
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

# The repository root; relative paths in config.yaml resolve against it by default.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_LOG_LEVEL = "INFO"


def load_config(path: Path) -> dict:
    """Read the pipeline settings from a YAML file.

    Every stage reads its paths, column lists, split seed and quality gate from
    this one file, so settings change without code changes.

    Args:
        path: Location of the YAML settings file, e.g. ``config.yaml``.

    Returns:
        The parsed settings as a dictionary; an empty file gives ``{}``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return cfg


COLUMN_SETTINGS = ("data.target", "data.numeric", "data.categorical")


def require_settings(cfg: Mapping[str, Any], keys: Iterable[str]) -> None:
    """Stop early, listing every required setting the config does not provide.

    Each entry point calls this right after :func:`load_config` with the
    settings it reads, so a gap in ``config.yaml`` gives one clear message
    instead of a bare ``KeyError`` deep inside a stage.

    Args:
        cfg: Loaded configuration.
        keys: Dotted setting names, e.g. ``["paths.raw_data", "data.target"]``.
            A setting set to ``null`` counts as missing.

    Returns:
        None when every setting is present.

    Raises:
        ValueError: Listing all missing settings, e.g.
            ``"Config is missing required settings: ['variables.seed']"``.
    """
    missing = []
    for key in keys:
        node: Any = cfg
        for part in key.split("."):
            node = node.get(part) if isinstance(node, Mapping) else None
        if node is None:
            missing.append(key)
    if missing:
        raise ValueError(f"Config is missing required settings: {missing}; add them to config.yaml")


def setup_logging(cfg: Mapping[str, Any], root: Path = Path(".")) -> int:
    """Configure the root logger from the config's optional ``logging`` section.

    Called once by each entry point, so every module logger
    (``logging.getLogger(__name__)``) shares one level, format and destination.
    Messages always go to the console and, when ``logging.log_file`` is set,
    also to that file. If the root logger already has handlers (for example
    under pytest), they are kept and only the level is applied.

    Args:
        cfg: Loaded configuration. ``logging.level`` defaults to ``"INFO"``;
            ``logging.log_file`` is optional and relative to ``root``.
        root: Folder that a relative ``log_file`` resolves against.

    Returns:
        The numeric log level that was applied, e.g. ``logging.INFO``.

    Raises:
        ValueError: If ``logging.level`` is not a standard level name.
        OSError: If the log file's folder cannot be created.
    """
    settings = cfg.get("logging") or {}
    level_name = str(settings.get("level", DEFAULT_LOG_LEVEL)).upper()
    level = logging.getLevelName(level_name)
    if not isinstance(level, int):
        raise ValueError(
            f"logging.level must be one of DEBUG, INFO, WARNING, ERROR or CRITICAL, got {level_name!r}"
        )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    if root_logger.handlers:
        return level

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.get("log_file"):
        log_path = Path(root) / settings["log_file"]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    formatter = logging.Formatter(LOG_FORMAT)
    for handler in handlers:
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    return level
