"""
infer.py  [Step 7: INFER]
=========================
Purpose   Turn new, unseen records into predictions with the saved pipeline
Input     Fitted pipeline + new data (DataFrame, same feature columns, no target)
Output    DataFrame with a fixed schema: one "prediction" column, same index as input
Called by main.py (scores the reserved sample) and the CLI below (writes
          <paths.predictions>/predictions.csv, data/inference/ by default)
Uses      clean_data.coerce_types (same cleaning as training), features.py, train.predict_ols

Why it matters
- No training here: inference is reused unchanged by the API, so batch and live results match
- Fixed output columns: downstream teams can rely on them
- The returned DataFrame keeps the input index, so predictions join back to source records

Tests     tests/test_infer.py (stage 2)

Run       python -m src.infer --data new_records.csv [--output data/inference/predictions.csv]
          Only load trusted joblib artifacts. Unseen categories follow the notebook:
          their dummy columns are discarded when aligning the saved feature design.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.clean_data import coerce_types
from src.features import transform_saved_features
from src.train import predict_ols
from src.config import load_config, require_settings
from src.load_data import load_data
from src.utils import check_output_paths, exit_on_error, load_model, predictions_path, write_csv

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


def infer(bundle: Mapping[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Predict charges for new records with a saved model bundle.

    Applies the same stateless cleaning as training, then the bundle's frozen
    design and fitted imputer. Nothing is fitted on the new rows, so batch and
    live predictions match. No target column is needed.

    Args:
        bundle: Saved bundle from :func:`src.train.save_model`.
        frame: New records with every predictor column; extra columns are ignored.

    Returns:
        A DataFrame with one ``prediction`` column and the same index as ``frame``.

    Raises:
        ValueError: If a predictor is missing, ``frame`` is empty, or the model
            does not return one finite prediction per row.
    """
    missing = sorted(set(bundle["predictors"]) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required predictors: {missing}")
    if frame.empty:
        raise ValueError("Cannot infer on an empty dataset")
    predictors = list(bundle["predictors"])
    categorical = list(bundle["categorical"])
    numeric = [column for column in predictors if column not in categorical]
    clean = coerce_types(frame[predictors], numeric, categorical)
    X = transform_saved_features(bundle, clean)
    predicted = predict_ols(bundle["model"], X)
    if predicted.shape != (len(frame),) or not np.isfinite(predicted).all():
        raise ValueError("Model must return one finite prediction per row")
    return pd.DataFrame({"prediction": predicted}, index=frame.index)


def run(
    config_path: Path,
    data_path: Path,
    root: Path = ROOT,
    model_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Predict every row of a CSV with the saved model and write the predictions.

    Only load trusted joblib artifacts.

    Args:
        config_path: YAML settings file (``paths.model``, ``paths.predictions``).
        data_path: CSV of new records with every predictor column.
        root: Folder that the relative paths in the config resolve against.
        model_path: Optional model file overriding ``paths.model``.
        output_path: Optional CSV overriding ``<paths.predictions>/predictions.csv``.

    Returns:
        The predictions that were written.

    Raises:
        FileNotFoundError: If the config, model or data file does not exist.
        ValueError: If a required setting is missing, the output would overwrite
            an input, or inference fails (see :func:`infer`).
    """
    cfg = load_config(config_path)
    require_settings(cfg, ([] if model_path else ["paths.model"])
                     + ([] if output_path else ["paths.predictions"]))
    model_path = model_path or root / cfg["paths"]["model"]
    output_path = output_path or predictions_path(root, cfg["paths"])
    check_output_paths([output_path], [data_path, model_path, config_path])
    result = infer(load_model(model_path), load_data(data_path))
    write_csv(result, output_path)
    logger.info("Wrote %d predictions to %s", len(result), output_path)
    return result


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    """Predict every row of an input CSV from the command line.

    Run: ``python -m src.infer --data new_records.csv [--model ...] [--output ...]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        The predictions, also written to the output CSV.

    Raises:
        SystemExit: With code 2 for bad arguments, or code 1 if a file is
            missing, the output would overwrite an input or inference fails.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--root", type=Path, default=ROOT, help="Base folder for config paths")
    parser.add_argument("--data", type=Path, required=True, help="CSV of new predictor rows")
    parser.add_argument("--model", type=Path, help="Override the configured model path")
    parser.add_argument("--output", type=Path, help="Override the prediction CSV path")
    args = parser.parse_args(argv)
    result = exit_on_error(
        lambda: run(args.config, args.data, args.root, args.model, args.output), logger
    )
    print(f"Wrote {len(result)} predictions")
    return result


if __name__ == "__main__":
    main()
