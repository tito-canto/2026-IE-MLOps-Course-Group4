"""
train.py  [Step 5: TRAIN]
=========================
Purpose   Bundle the feature recipe + the algorithm into ONE artifact and fit it
Input     Clean DataFrame + column lists and random seed (from config)
Output    One fitted bundle (preprocessor + OLS model + column lists), saved as models/model.joblib
Called by main.py          Next   evaluate.py

Why it matters
- Training fits on the train split only, so validation and test metrics stay honest
- One artifact for preprocessing + model: what you test is exactly what you deploy
- Column lists and the seed come from config
- Fixed random seed: same data, same result

Tests     tests/test_train.py (stage 2)

Extracted from notebooks/Insurance_Single_OLS_Adapted.ipynb:
- section 5 "Freeze development and reserved samples": the train / test / reserved split
- section 6 "Encode predictors and define the single OLS model": dummy encoding, median
  imputation and the OLS fit on the train split
- section 9 "Refit the same model": the same specification refit on all development rows
- section 11 "Reproducibility checks and exports": saving the bundle and checking that the saved
  file reproduces the predictions

Scoring, diagnostics and the exported score and coefficient tables (sections 7, 8, 9 and 10) are
not training, so they are left for evaluate.py. Plots are not produced here.

Run as a script (from the repo root, after src.clean_data):
    python -m src.train [--config config.yaml]
"""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer

from src.config import COLUMN_SETTINGS, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, require_settings
from src.features import build_feature_recipe, select_feature_columns, transform_features
from src.utils import run_command

logger = logging.getLogger(__name__)

SPLIT_SETTINGS = ("variables.seed", "split.reserved_size", "split.test_size")


class Splits(NamedTuple):
    """The frozen data splits used for training and evaluation.

    Attributes:
        development: Train and test rows together (90% of the data).
        train: Rows the train-split model is fitted on.
        test: Rows for checking the train-split model.
        reserved: Final held-out sample (10%), scored once by the quality gate.
    """

    development: pd.DataFrame  # train + test
    train: pd.DataFrame
    test: pd.DataFrame
    reserved: pd.DataFrame


class TrainingResult(NamedTuple):
    """Everything :func:`train_model` produces, ready to save or evaluate.

    Attributes:
        splits: The frozen data splits.
        feature_columns: Frozen feature design chosen on the train split.
        train_model: OLS fitted on the train split only.
        train_preprocessor: Encode-and-impute recipe fitted on the train split.
        final_model: Same specification refitted on all development rows.
        final_preprocessor: Encode-and-impute recipe fitted on all development rows.
    """

    splits: Splits
    feature_columns: list[str]
    train_model: object  # OLS fit on the train split, for evaluating on the test split
    train_preprocessor: ColumnTransformer
    final_model: object  # same specification, refit on all development rows
    final_preprocessor: ColumnTransformer


def split_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Read the split seed and sizes from the config.

    Args:
        cfg: Loaded configuration with ``variables.seed`` and the ``split``
            section (``reserved_size``, ``test_size``).

    Returns:
        Keyword arguments ``seed``, ``reserved_size`` and ``test_size`` for
        :func:`train_model` and :func:`split_data`.

    Raises:
        ValueError: If any of the three settings is missing.
    """
    require_settings(cfg, SPLIT_SETTINGS)
    return {"seed": cfg["variables"]["seed"], **{key: cfg["split"][key] for key in ("reserved_size", "test_size")}}


def split_data(clean: pd.DataFrame, seed: int, reserved_size: float, test_size: float) -> Splits:
    """Set aside the reserved sample, then split the rest into train and test.

    The reserved sample is never used for fitting, so the quality gate is
    scored on data the final model has not seen.

    Args:
        clean: Cleaned, validated data.
        seed: Random seed, so the same data always gives the same splits.
        reserved_size: Share of all rows set aside as the reserved sample
            (``split.reserved_size``, e.g. 0.10).
        test_size: Share of the remaining development rows used as the test
            split (``split.test_size``, e.g. 0.25).

    Returns:
        A :class:`Splits` with development, train, test and reserved rows.

    Raises:
        ValueError: If a size is not strictly between 0 and 1, or there are
            too few rows to split.
    """
    for name, size in (("reserved_size", reserved_size), ("test_size", test_size)):
        if isinstance(size, bool) or not isinstance(size, (int, float)) or not 0 < size < 1:
            raise ValueError(f"split.{name} must be a number strictly between 0 and 1, got {size!r}")
    development, reserved = train_test_split(clean, test_size=reserved_size, random_state=seed)
    train, test = train_test_split(development, test_size=test_size, random_state=seed)
    logger.info("Train: %d | Test: %d | Reserved: %d", len(train), len(test), len(reserved))
    return Splits(development, train, test, reserved)


def fit_ols(X: pd.DataFrame, y: pd.Series):
    """Fit ordinary least squares with an intercept, as in notebook section 6.

    OLS minimises squared error. Model quality is still judged with MAE by the
    quality gate (see ``quality_gate`` in ``config.yaml`` and the README).

    Args:
        X: Numeric features without an intercept column.
        y: Target values aligned with ``X``.

    Returns:
        The fitted statsmodels ``RegressionResultsWrapper``.

    Raises:
        ValueError: If ``X`` and ``y`` have different lengths, or the design is
            rank-deficient (a feature is an exact linear combination of others,
            so the coefficients would not be unique).
    """
    if len(X) != len(y):
        raise ValueError(f"Features have {len(X)} rows but the target has {len(y)}")
    design = sm.add_constant(X, has_constant="add")
    rank = int(np.linalg.matrix_rank(design.to_numpy(dtype=float)))
    if rank < design.shape[1]:
        raise ValueError(
            f"Feature design is rank-deficient (rank {rank} of {design.shape[1]} columns): some "
            "features are exact linear combinations of others, for example a constant column or "
            "two columns that always move together, so the OLS coefficients would not be unique"
        )
    return sm.OLS(y, design).fit()


def predict_ols(model, X: pd.DataFrame) -> np.ndarray:
    """Predict with a fitted OLS model, adding the intercept column it expects.

    Args:
        model: Result returned by :func:`fit_ols`.
        X: Features with the same columns used for fitting, without an intercept.

    Returns:
        One predicted target value per row of ``X``.

    Raises:
        ValueError: If ``X`` does not match the fitted design.
    """
    return np.asarray(model.predict(sm.add_constant(X, has_constant="add")), dtype=float)


def fit_model(
    frame: pd.DataFrame,
    target: str,
    predictors: Sequence[str],
    categorical: Sequence[str],
    feature_columns: Sequence[str],
):
    """Fit the feature recipe and the OLS model on ``frame``.

    Args:
        frame: Rows to fit on, including the target.
        target: Target column name.
        predictors: Predictor columns, numeric and categorical.
        categorical: Subset of ``predictors`` that are categorical.
        feature_columns: Frozen design from :func:`select_feature_columns`.

    Returns:
        ``(model, recipe)``: the fitted OLS result and the fitted
        ``ColumnTransformer`` from :func:`build_feature_recipe`, whose median
        imputer learned only from ``frame``.

    Raises:
        KeyError: If a predictor or the target is missing from ``frame``.
        ValueError: If the design is rank-deficient (see :func:`fit_ols`).
    """
    recipe = build_feature_recipe(predictors, categorical, feature_columns).fit(frame)
    return fit_ols(transform_features(recipe, frame, feature_columns), frame[target]), recipe


def train_model(
    clean: pd.DataFrame,
    target: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
    seed: int,
    reserved_size: float,
    test_size: float,
) -> TrainingResult:
    """Split the data, fit OLS on the train split, then refit on all development rows.

    The train-split model shows how the specification generalises; the refit
    uses more data for the model that is saved and gated on the reserved sample.

    Args:
        clean: Cleaned, validated data including the target.
        target: Target column name, e.g. ``"charges"``.
        numeric: Numeric predictor columns.
        categorical: Categorical predictor columns.
        seed: Random seed for the splits.
        reserved_size: Share of all rows reserved for the quality gate.
        test_size: Share of the development rows used as the test split.

    Returns:
        A :class:`TrainingResult` with the splits, feature design and both models.

    Raises:
        KeyError: If a predictor or the target is missing from ``clean``.
        ValueError: If there are too few rows to split.
    """
    predictors = list(numeric) + list(categorical)
    splits = split_data(clean, seed, reserved_size, test_size)
    feature_columns = select_feature_columns(splits.train, predictors, categorical)
    logger.info("Predictors: %s", feature_columns)

    train_split_model, train_preprocessor = fit_model(
        splits.train, target, predictors, categorical, feature_columns
    )
    logger.info("OLS summary (train split):\n%s", train_split_model.summary())

    final_model, final_preprocessor = fit_model(
        splits.development, target, predictors, categorical, feature_columns
    )
    logger.info("Final OLS summary (all development rows):\n%s", final_model.summary())

    return TrainingResult(
        splits, feature_columns, train_split_model, train_preprocessor, final_model, final_preprocessor
    )


def save_model(
    result: TrainingResult,
    model_path: Path,
    target: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> None:
    """Save the final model and its preprocessing as one bundle, then verify it.

    Training rows are stripped from the saved model to keep personal data out
    of the file. The saved bundle is reloaded and must reproduce the in-memory
    predictions on the reserved sample.

    Args:
        result: Output of :func:`train_model`.
        model_path: Destination ``.joblib`` file; parent folders are created.
        target: Target column name, stored in the bundle.
        numeric: Numeric predictor columns.
        categorical: Categorical predictor columns.

    Returns:
        None. The bundle is written to ``model_path``.

    Raises:
        ValueError: If the saved bundle does not reproduce the fitted model.
        OSError: If the file cannot be written.
    """
    predictors = list(numeric) + list(categorical)
    saved_model = copy.deepcopy(result.final_model)
    saved_model.remove_data()  # Keep the training rows out of the saved file.

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": saved_model,
            "predictors": predictors,
            "categorical": list(categorical),
            "feature_columns": result.feature_columns,
            "target": target,
            "preprocessor": result.final_preprocessor,
        },
        model_path,
    )

    reserved = result.splits.reserved
    loaded = joblib.load(model_path)
    from_file = predict_ols(loaded["model"], transform_features(loaded["preprocessor"], reserved,
                                                                result.feature_columns))
    in_memory = predict_ols(result.final_model, transform_features(result.final_preprocessor, reserved,
                                                                   result.feature_columns))
    if not np.allclose(from_file, in_memory):
        raise ValueError(f"Saved model at {model_path} does not reproduce the fitted model")
    logger.info("Saved model to %s", model_path)


def run(config_path: Path = DEFAULT_CONFIG_PATH, root: Path = PROJECT_ROOT) -> TrainingResult:
    """Train on the configured processed CSV and save the model bundle.

    Args:
        config_path: YAML settings file with ``paths``, ``data`` and ``variables``.
        root: Folder that the relative paths in the config resolve against.

    Returns:
        The :class:`TrainingResult` of the run.

    Raises:
        FileNotFoundError: If the config or processed CSV does not exist.
        ValueError: If a required setting is missing, or the saved model does
            not reproduce the fitted model.
    """
    cfg = load_config(Path(config_path))
    require_settings(cfg, [*COLUMN_SETTINGS, *SPLIT_SETTINGS, "paths.processed_data", "paths.model"])
    processed_path = root / cfg["paths"]["processed_data"]
    model_path = root / cfg["paths"]["model"]
    data_cfg = cfg["data"]

    clean = pd.read_csv(processed_path)
    result = train_model(
        clean,
        target=data_cfg["target"],
        numeric=data_cfg["numeric"],
        categorical=data_cfg["categorical"],
        **split_settings(cfg),
    )
    save_model(
        result,
        model_path,
        target=data_cfg["target"],
        numeric=data_cfg["numeric"],
        categorical=data_cfg["categorical"],
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Train and save the model from the command line.

    Run: ``python -m src.train [--config config.yaml] [--root .]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        None.

    Raises:
        SystemExit: With code 1 if a file is missing or training fails.
    """
    parser = argparse.ArgumentParser(description="Train the insurance charges OLS model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--root", type=Path, default=PROJECT_ROOT, help="Base folder for the paths in the config"
    )
    args = parser.parse_args(argv)
    run_command(lambda: run(args.config, root=args.root), args.config, args.root, logger)


if __name__ == "__main__":
    main()
