"""Load the YAML settings file that is the single source of truth for the pipeline."""
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

# The repository root; relative paths in config.yaml resolve against it by default.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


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
