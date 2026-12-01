"""
load_data.py  [Step 1: LOAD]
============================
Purpose   Read the raw dataset into a DataFrame, exactly as it is on disk
Input     Path to the raw file (config: paths.raw_data)
Output    Raw pandas DataFrame, untouched
Called by main.py, clean_data.py   Uses   config.py (settings)
Next      clean_data.py

Why it matters
- One entry point for data: swap CSV for a database or API later without touching other files
- Read only: the raw file is never modified, so every run is reproducible
- Fail fast with a clear message if the file is missing, a folder, or empty

Source    notebooks/Insurance_Single_OLS_Adapted.ipynb, section 2 "Load and audit the data"
Run       python -m src.load_data            (uses config.yaml at the project root)
          python -m src.load_data --config path/to/config.yaml

Tests     tests/test_load_data.py (stage 2)
"""
import argparse
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import load_config, require_settings
from src.utils import exit_on_error

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_data(path: Path, required_columns: list[str] | None = None) -> pd.DataFrame:
    """Read the raw CSV and return it untouched, failing fast on unusable files.

    This is the single entry point for raw data, so a missing or broken file
    stops the pipeline here with a clear message instead of deep in training.

    Args:
        path: Location of the raw CSV file.
        required_columns: Column names the file must contain. ``None`` or an
            empty list skips the column check.

    Returns:
        The raw data exactly as read by :func:`pandas.read_csv`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        IsADirectoryError: If ``path`` is a folder.
        ValueError: If the file is empty, has no rows, or lacks a required column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a file but got a folder: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Raw data file is empty: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Raw data file has no rows: {path}")

    if required_columns:
        missing = sorted(set(required_columns) - set(df.columns))
        if missing:
            raise ValueError(f"Raw data is missing required columns: {missing}")

    return df


def audit_data(df: pd.DataFrame) -> None:
    """Log a quick audit of the raw data, mirroring notebook section 2.

    The audit makes data problems (duplicates, missing values, wrong types)
    visible in the run log before any cleaning happens.

    Args:
        df: Raw data returned by :func:`load_data`.

    Returns:
        None. Shape, duplicate count, missing values, dtypes and the first rows
        are written to the module logger at INFO level.
    """
    logger.info("Shape: %s", df.shape)
    logger.info("Duplicate rows: %d", df.duplicated().sum())
    logger.info("Missing values:\n%s", df.isna().sum().to_string())
    logger.info("Data types:\n%s", df.dtypes.to_string())
    logger.info("Head:\n%s", df.head().to_string())


def run(config_path: Path = DEFAULT_CONFIG_PATH, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load and audit the raw CSV named in the config.

    Args:
        config_path: YAML settings file with ``paths.raw_data`` (and optionally
            ``data.required_columns``).
        root: Folder that the relative paths in the config resolve against.

    Returns:
        The raw data read from ``paths.raw_data``.

    Raises:
        FileNotFoundError: If the config or the raw CSV does not exist.
        ValueError: If a required setting is missing, or the raw CSV is empty
            or lacks a required column.
    """
    cfg = load_config(Path(config_path))
    require_settings(cfg, ["paths.raw_data"])
    required = (cfg.get("data") or {}).get("required_columns")
    df = load_data(Path(root) / cfg["paths"]["raw_data"], required_columns=required)
    audit_data(df)
    return df


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    """Load and audit the raw CSV named in the config from the command line.

    Run: ``python -m src.load_data [--config config.yaml] [--root .]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        The raw data read from ``paths.raw_data``.

    Raises:
        SystemExit: With code 1 if the config or raw CSV is missing or unusable.
    """
    parser = argparse.ArgumentParser(description="Load and audit the raw dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Base folder for config paths")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return exit_on_error(lambda: run(args.config, args.root), logger)


if __name__ == "__main__":
    main()
