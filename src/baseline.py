"""
baseline.py  [The business baseline: the sales team's current method]
=====================================================================
Purpose   Reproduce the "similar customers" estimate the model must beat
Input     Development rows (past customers) + rows to estimate, column bands from config
Output    One estimate per row: mean charges of past customers in the same group
Called by main.py (logged next to the model's metrics every run) and the CLI below

Why it matters
- The quality gate threshold is 0.90 x this method's MAE (README, "Problem and baseline"), so the
  baseline must be reproducible, not a one-off analysis
- Scored on the same reserved sample as the model, so the comparison is fair

Method    Group past customers by `group_by` columns (smoker) and by bands of numeric columns
          (age: under 30, 30-39, 40-49, 50+; bmi: WHO bands). Bands are closed on the left, so
          an edge value (30, 25.0) starts the higher band. A group with no past customers, or a
          row with a missing banded value, gets the overall development mean.

Run       python -m src.baseline [--config config.yaml] [--root .]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd

from src.clean_data import clean_data
from src.config import COLUMN_SETTINGS, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, require_settings
from src.evaluate import metrics_from_config, scores
from src.load_data import load_data
from src.train import SPLIT_SETTINGS, split_data, split_settings
from src.utils import run_command

logger = logging.getLogger(__name__)

BASELINE_SETTINGS = ("baseline.group_by", "baseline.bands")


class Baseline(NamedTuple):
    """A fitted similar-customers baseline.

    Attributes:
        group_by: Columns used as they are (e.g. ``["smoker"]``).
        bands: ``{column: [edges]}`` for banded numeric columns.
        group_means: Mean target per group key, learned from past customers.
        fallback: Overall mean target, used for groups never seen.
    """

    group_by: list[str]
    bands: dict[str, list[float]]
    group_means: dict[tuple, float]
    fallback: float


def group_keys(frame: pd.DataFrame, group_by: Sequence[str], bands: Mapping[str, Sequence[float]]) -> list[tuple]:
    """Assign each row to its similar-customers group.

    Args:
        frame: Rows containing every ``group_by`` and banded column.
        group_by: Columns used as they are.
        bands: ``{column: [ascending edges]}``; band ``i`` holds values in
            ``[edges[i-1], edges[i])``. Missing values get band ``-1``.

    Returns:
        One key per row, e.g. ``("yes", 1, 3)`` for a smoker aged 30-39 with bmi 30+.

    Raises:
        KeyError: If a column is missing from ``frame``.
        ValueError: If a band's edges are not strictly ascending.
    """
    columns = [frame[column].astype(object).tolist() for column in group_by]
    for column, edges in bands.items():
        if list(edges) != sorted(set(edges)):
            raise ValueError(f"baseline.bands.{column} must be strictly ascending, got {list(edges)}")
        values = frame[column].to_numpy(dtype=float)
        banded = np.where(np.isnan(values), -1, np.digitize(values, edges))
        columns.append(banded.tolist())
    return list(zip(*columns))


def fit_baseline(
    development: pd.DataFrame, target: str, group_by: Sequence[str], bands: Mapping[str, Sequence[float]]
) -> Baseline:
    """Learn the mean target of past customers in each group.

    Args:
        development: Past customers, i.e. the development rows (never the reserved sample).
        target: Target column, e.g. ``"charges"``.
        group_by: Columns used as they are.
        bands: Banded numeric columns, see :func:`group_keys`.

    Returns:
        The fitted :class:`Baseline`.

    Raises:
        KeyError: If a column is missing from ``development``.
        ValueError: If ``development`` is empty or a band is malformed.
    """
    if development.empty:
        raise ValueError("The baseline needs at least one past customer to learn from")
    keys = group_keys(development, group_by, bands)
    means = development[target].groupby(pd.Series(keys, index=development.index)).mean()
    return Baseline(list(group_by), {k: list(v) for k, v in bands.items()}, means.to_dict(),
                    float(development[target].mean()))


def predict_baseline(baseline: Baseline, frame: pd.DataFrame) -> np.ndarray:
    """Estimate each row as the mean of its group, or the overall mean if the group is new.

    Args:
        baseline: Output of :func:`fit_baseline`.
        frame: Rows to estimate, with every grouping column.

    Returns:
        One estimate per row of ``frame``.

    Raises:
        KeyError: If a grouping column is missing from ``frame``.
    """
    keys = group_keys(frame, baseline.group_by, baseline.bands)
    unseen = sum(key not in baseline.group_means for key in keys)
    if unseen:
        logger.info("Baseline: %d of %d rows had no similar past customers; used the overall mean",
                    unseen, len(keys))
    return np.array([baseline.group_means.get(key, baseline.fallback) for key in keys], dtype=float)


def compare_to_baseline(
    development: pd.DataFrame, reserved: pd.DataFrame, cfg: Mapping[str, Any]
) -> dict[str, dict[str, float]]:
    """Score the similar-customers baseline and the overall mean on the reserved sample.

    Args:
        development: Past customers the baseline learns from.
        reserved: The reserved sample the model's quality gate is scored on.
        cfg: Loaded configuration with ``data.target``, ``baseline`` and
            ``evaluation.metrics``.

    Returns:
        ``{"similar_customers": {...}, "overall_mean": {...}}``, each a
        ``{metric_name: value}`` dictionary like the model's metrics.

    Raises:
        ValueError: If a required setting is missing or a band is malformed.
        KeyError: If a grouping column is missing from the data.
    """
    require_settings(cfg, ["data.target", *BASELINE_SETTINGS])
    target, settings, metrics = cfg["data"]["target"], cfg["baseline"], metrics_from_config(cfg)
    baseline = fit_baseline(development, target, settings["group_by"], settings["bands"])
    mean_only = np.full(len(reserved), float(development[target].mean()))
    return {
        "similar_customers": scores(reserved[target], predict_baseline(baseline, reserved), metrics),
        "overall_mean": scores(reserved[target], mean_only, metrics),
    }


def run(config_path: Path = DEFAULT_CONFIG_PATH, root: Path = PROJECT_ROOT) -> dict[str, dict[str, float]]:
    """Reproduce the baseline numbers in the README from the raw data.

    Uses the same cleaning and the same split (seed and sizes) as training,
    so the reserved sample is exactly the one the quality gate scores.

    Args:
        config_path: YAML settings file.
        root: Folder that the relative paths in the config resolve against.

    Returns:
        The output of :func:`compare_to_baseline`.

    Raises:
        FileNotFoundError: If the config or raw CSV does not exist.
        ValueError: If a required setting is missing or the data is unusable.
    """
    cfg = load_config(Path(config_path))
    require_settings(cfg, [*COLUMN_SETTINGS, *SPLIT_SETTINGS, *BASELINE_SETTINGS, "paths.raw_data"])
    data = cfg["data"]
    raw = load_data(Path(root) / cfg["paths"]["raw_data"], required_columns=data.get("required_columns"))
    clean = clean_data(raw, data["target"], data["numeric"], data["categorical"])
    splits = split_data(clean, **split_settings(cfg))
    result = compare_to_baseline(splits.development, splits.reserved, cfg)
    for name, values in result.items():
        logger.info("Baseline %s on the reserved sample (%d rows): %s", name, len(splits.reserved),
                    {metric: round(value, 4) for metric, value in values.items()})
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    """Reproduce the baseline numbers from the command line.

    Run: ``python -m src.baseline [--config config.yaml] [--root .]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        The output of :func:`compare_to_baseline`.

    Raises:
        SystemExit: With code 1 if a file or setting is missing or the data is unusable.
    """
    parser = argparse.ArgumentParser(description="Score the similar-customers baseline.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Base folder for config paths")
    args = parser.parse_args(argv)
    return run_command(lambda: run(args.config, args.root), args.config, args.root, logger)


if __name__ == "__main__":
    main()
