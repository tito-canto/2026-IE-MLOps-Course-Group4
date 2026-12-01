"""
clean_data.py  [Step 2: CLEAN]
==============================
Purpose   Make raw data consistent so every later step behaves predictably
Input     Raw DataFrame + target column name
Output    Clean DataFrame, guaranteed to contain the target
Called by main.py (training); infer.py reuses coerce_types() so new records get the same rules
Next      validate.py

Why it matters
- Stateless fixes only: types, category text, rows without a target, index reset
- Nothing that LEARNS from data (means, bins, scaling): that belongs in features.py, after the split
- Same input always gives the same output, so it is safe to rerun
- Report how many rows were dropped: a sudden jump signals an upstream problem

Tests     tests/test_clean_data.py (stage 2)

Extracted from notebooks/Insurance_Single_OLS_Adapted.ipynb, section 3 "Conservative cleaning":
- numeric columns (and the target) are coerced to numbers; unparseable values become NaN
- categorical text is stripped and lower-cased
- rows with a missing target are dropped
- predictor missingness is left alone (imputed later on training data only)
- no outlier removal and no duplicate removal (same as the notebook)

Run as a script (from the repo root):
    python -m src.clean_data [--config config.yaml]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import COLUMN_SETTINGS, load_config, require_settings
from src.load_data import load_data
from src.utils import exit_on_error, write_csv

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


def coerce_types(
    df: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]
) -> pd.DataFrame:
    """Coerce numeric columns to numbers and normalise categorical text.

    These are the stateless rules shared by training (:func:`clean_data`) and
    inference (:func:`src.infer.infer`), so both see identically formatted
    inputs. Unparseable numbers become NaN; categorical text is stripped and
    lower-cased.

    Args:
        df: Data containing every numeric and categorical column; never modified.
        numeric: Columns to coerce with :func:`pandas.to_numeric`.
        categorical: Columns to strip and lower-case.

    Returns:
        A copy of ``df`` with the coerced columns; other columns are unchanged.

    Raises:
        KeyError: If any numeric or categorical column is missing, listing them all.
    """
    missing = [col for col in list(numeric) + list(categorical) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    coerced = df.copy()
    for col in numeric:
        coerced[col] = pd.to_numeric(coerced[col], errors="coerce")
    for col in categorical:
        coerced[col] = coerced[col].astype("string").str.strip().str.lower()
    return coerced


def clean_data(
    df: pd.DataFrame,
    target: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> pd.DataFrame:
    """Apply the notebook's stateless cleaning and return a new DataFrame.

    Numeric columns and the target are coerced to numbers (unparseable values
    become NaN), categorical text is stripped and lower-cased (see
    :func:`coerce_types`), and rows without a target are dropped. Nothing is
    learned from the data, so the same rules are safe for training and for
    live requests.

    Args:
        df: Raw data; it is never modified.
        target: Name of the target column, e.g. ``"charges"``.
        numeric: Numeric predictor columns.
        categorical: Categorical predictor columns.

    Returns:
        A cleaned copy of ``df`` with a fresh 0..n-1 index and no missing target.

    Raises:
        KeyError: If any target, numeric or categorical column is missing.
    """
    clean = coerce_types(df, list(numeric) + [target], categorical)

    rows_before = len(clean)
    clean = clean.dropna(subset=[target]).reset_index(drop=True)
    logger.info(
        "Dropped %d of %d rows with a missing target", rows_before - len(clean), rows_before
    )
    return clean


def run(config_path: Path = DEFAULT_CONFIG_PATH, root: Path = ROOT) -> pd.DataFrame:
    """Clean the configured raw CSV and write the processed CSV.

    Args:
        config_path: YAML settings file with ``paths`` and ``data`` sections.
        root: Folder that the relative paths in the config resolve against.

    Returns:
        The cleaned data that was written to ``paths.processed_data``.

    Raises:
        FileNotFoundError: If the config or raw CSV does not exist.
        IsADirectoryError: If the raw data path is a folder.
        ValueError: If a required setting is missing, or the raw CSV is empty or
            lacks a ``data.required_columns`` column.
        KeyError: If the config lacks a required key or the data a cleaning column.
    """
    cfg = load_config(Path(config_path))
    require_settings(cfg, [*COLUMN_SETTINGS, "paths.raw_data", "paths.processed_data"])
    raw_path = root / cfg["paths"]["raw_data"]
    processed_path = root / cfg["paths"]["processed_data"]
    data_cfg = cfg["data"]

    df = load_data(raw_path, required_columns=data_cfg.get("required_columns"))
    clean = clean_data(
        df,
        target=data_cfg["target"],
        numeric=data_cfg["numeric"],
        categorical=data_cfg["categorical"],
    )

    write_csv(clean, processed_path)
    logger.info("Wrote %d clean rows to %s", len(clean), processed_path)
    return clean


def main(argv: Sequence[str] | None = None) -> None:
    """Clean the raw dataset from the command line.

    Run: ``python -m src.clean_data [--config config.yaml] [--root .]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        None. The processed CSV is written to the configured path.

    Raises:
        SystemExit: With code 1 if a file, column or setting is missing or the
            raw data is unusable.
    """
    parser = argparse.ArgumentParser(description="Clean the raw insurance dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Base folder for the paths in the config"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    exit_on_error(lambda: run(args.config, root=args.root), logger)


if __name__ == "__main__":
    main()
