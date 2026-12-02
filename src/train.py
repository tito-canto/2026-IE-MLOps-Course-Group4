"""
train.py  [Step 5: TRAIN]
=========================
Purpose   Bundle the feature recipe + the algorithm into ONE artifact and fit it
Input     Clean DataFrame + column lists and random seed (from config)
Output    One fitted bundle (preprocessor + linear model + column lists), saved as models/model.joblib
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
from src.features import build_feature_recipe, derived_columns, select_feature_columns, transform_features
from src.utils import run_command

logger = logging.getLogger(__name__)

SPLIT_SETTINGS = ("variables.seed", "split.reserved_size", "split.test_size")
TRAINING_SETTINGS = (*SPLIT_SETTINGS, "model.objective")
# Loss each objective minimises, and the gate metrics it is the right objective for.
OBJECTIVES = {
    "absolute_error": lambda y, X: sm.QuantReg(y, X).fit(q=0.5),  # median regression
    "squared_error": lambda y, X: sm.OLS(y, X).fit(),  # ordinary least squares
}
OBJECTIVE_FOR_METRIC = {"mae": "absolute_error", "rmse": "squared_error", "r2": "squared_error"}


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
        train_model: Linear model fitted on the train split only.
        train_preprocessor: Encode-and-impute recipe fitted on the train split.
        final_model: Same specification refitted on all development rows.
        final_preprocessor: Encode-and-impute recipe fitted on all development rows.
    """

    splits: Splits
    feature_columns: list[str]
    train_model: object  # fitted on the train split, for evaluating on the test split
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


def training_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Read everything :func:`train_model` needs from the config: split and objective.

    Args:
        cfg: Loaded configuration with ``variables.seed``, the ``split``
            section and ``model.objective``.

    Returns:
        Keyword arguments ``seed``, ``reserved_size``, ``test_size``,
        ``objective`` and ``derived`` (the optional ``features`` section) for
        :func:`train_model`.

    Raises:
        ValueError: If a setting is missing or the objective is unknown.
    """
    require_settings(cfg, TRAINING_SETTINGS)
    objective = cfg["model"]["objective"]
    if objective not in OBJECTIVES:
        raise ValueError(f"model.objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    return {**split_settings(cfg), "objective": objective, "derived": cfg.get("features") or {}}


def objective_mismatch(cfg: Mapping[str, Any]) -> str | None:
    """Explain when training would not optimise the metric the quality gate judges.

    Args:
        cfg: Loaded configuration with ``model.objective`` and ``quality_gate.metric``.

    Returns:
        A warning message, or ``None`` when the objective matches the gate
        metric or the gate metric has no matching training objective.
    """
    metric = (cfg.get("quality_gate") or {}).get("metric")
    objective = (cfg.get("model") or {}).get("objective")
    expected = OBJECTIVE_FOR_METRIC.get(metric)
    if expected is None or objective == expected:
        return None
    return (f"Training minimises {objective!r} but the quality gate judges {metric!r}; "
            f"set model.objective to {expected!r} so training optimises the gated metric")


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


def fit_linear(X: pd.DataFrame, y: pd.Series, objective: str):
    """Fit a linear model with an intercept that minimises the configured loss.

    ``absolute_error`` fits median (least absolute deviation) regression, which
    minimises the MAE the business case and the quality gate judge;
    ``squared_error`` fits ordinary least squares, as in notebook section 6.

    Args:
        X: Numeric features without an intercept column.
        y: Target values aligned with ``X``.
        objective: A key of ``OBJECTIVES`` (``model.objective`` in the config).

    Returns:
        The fitted statsmodels ``RegressionResultsWrapper``.

    Raises:
        ValueError: If the objective is unknown, ``X`` and ``y`` have different
            lengths, or the design is rank-deficient (a feature is an exact
            linear combination of others, so the coefficients would not be unique).
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"model.objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    if len(X) != len(y):
        raise ValueError(f"Features have {len(X)} rows but the target has {len(y)}")
    design = sm.add_constant(X, has_constant="add")
    rank = int(np.linalg.matrix_rank(design.to_numpy(dtype=float)))
    if rank < design.shape[1]:
        raise ValueError(
            f"Feature design is rank-deficient (rank {rank} of {design.shape[1]} columns): some "
            "features are exact linear combinations of others, for example a constant column or "
            "two columns that always move together, so the coefficients would not be unique"
        )
    return OBJECTIVES[objective](y, design)


def predict_linear(model, X: pd.DataFrame) -> np.ndarray:
    """Predict with a fitted linear model, adding the intercept column it expects.

    Args:
        model: Result returned by :func:`fit_linear`.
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
    objective: str,
    derived: Mapping[str, Any] | None = None,
):
    """Fit the feature recipe and the linear model on ``frame``.

    Args:
        frame: Rows to fit on, including the target.
        target: Target column name.
        predictors: Predictor columns, numeric and categorical.
        categorical: Subset of ``predictors`` that are categorical.
        feature_columns: Frozen design from :func:`select_feature_columns`.
        objective: Loss to minimise, see :func:`fit_linear`.
        derived: Optional derived features, see :func:`src.features.derived_columns`.

    Returns:
        ``(model, recipe)``: the fitted linear model and the fitted
        ``ColumnTransformer`` from :func:`build_feature_recipe`, whose median
        imputer learned only from ``frame``.

    Raises:
        KeyError: If a predictor or the target is missing from ``frame``.
        ValueError: If a derived feature is invalid or the design is
            rank-deficient (see :func:`fit_linear`).
    """
    recipe = build_feature_recipe(predictors, categorical, feature_columns, derived).fit(frame)
    columns = [*feature_columns, *derived_columns(feature_columns, derived)]
    return fit_linear(transform_features(recipe, frame, columns), frame[target], objective), recipe


def train_model(
    clean: pd.DataFrame,
    target: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
    seed: int,
    reserved_size: float,
    test_size: float,
    objective: str,
    derived: Mapping[str, Any] | None = None,
) -> TrainingResult:
    """Split the data, fit the model on the train split, then refit on all development rows.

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
        objective: Loss the model minimises (``model.objective``), see :func:`fit_linear`.
        derived: Optional derived features (the config's ``features`` section),
            see :func:`src.features.derived_columns`.

    Returns:
        A :class:`TrainingResult` with the splits, feature design and both models.

    Raises:
        KeyError: If a predictor or the target is missing from ``clean``.
        ValueError: If there are too few rows to split or a derived feature is invalid.
    """
    predictors = list(numeric) + list(categorical)
    splits = split_data(clean, seed, reserved_size, test_size)
    base_columns = select_feature_columns(splits.train, predictors, categorical)
    feature_columns = [*base_columns, *derived_columns(base_columns, derived)]
    logger.info("Predictors: %s", feature_columns)

    train_split_model, train_preprocessor = fit_model(
        splits.train, target, predictors, categorical, base_columns, objective, derived
    )
    logger.info("Model summary (train split):\n%s", train_split_model.summary())

    final_model, final_preprocessor = fit_model(
        splits.development, target, predictors, categorical, base_columns, objective, derived
    )
    logger.info("Final model summary (all development rows):\n%s", final_model.summary())

    return TrainingResult(
        splits, feature_columns, train_split_model, train_preprocessor, final_model, final_preprocessor
    )


def model_bundle(
    result: TrainingResult,
    target: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> dict[str, Any]:
    """Package the final model and its fitted preprocessing as one bundle, in memory.

    This is exactly what :func:`save_model` writes, so the pipeline can score
    the reserved sample with :func:`src.infer.infer` and apply the quality gate
    *before* anything is saved. Training rows are stripped from the model copy
    to keep personal data out of the bundle.

    Args:
        result: Output of :func:`train_model`.
        target: Target column name, stored in the bundle.
        numeric: Numeric predictor columns.
        categorical: Categorical predictor columns.

    Returns:
        ``{"model", "predictors", "categorical", "feature_columns", "target",
        "preprocessor"}``, the format :func:`src.infer.infer` expects.
    """
    model = copy.deepcopy(result.final_model)
    model.remove_data()  # Keep the training rows out of the bundle.
    return {
        "model": model,
        "predictors": list(numeric) + list(categorical),
        "categorical": list(categorical),
        "feature_columns": result.feature_columns,
        "target": target,
        "preprocessor": result.final_preprocessor,
    }


def save_model(
    result: TrainingResult,
    model_path: Path,
    target: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> None:
    """Save the bundle from :func:`model_bundle` to disk, then verify it.

    Call it only after the quality gate has passed. The saved bundle is
    reloaded and must reproduce the in-memory predictions on the reserved sample.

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
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle(result, target, numeric, categorical), model_path)

    reserved = result.splits.reserved
    loaded = joblib.load(model_path)
    columns = result.feature_columns
    from_file = predict_linear(loaded["model"], transform_features(loaded["preprocessor"], reserved, columns))
    in_memory = predict_linear(result.final_model, transform_features(result.final_preprocessor, reserved, columns))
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
    require_settings(cfg, [*COLUMN_SETTINGS, *TRAINING_SETTINGS, "paths.processed_data", "paths.model"])
    processed_path = root / cfg["paths"]["processed_data"]
    model_path = root / cfg["paths"]["model"]
    data_cfg = cfg["data"]

    clean = pd.read_csv(processed_path)
    result = train_model(
        clean,
        target=data_cfg["target"],
        numeric=data_cfg["numeric"],
        categorical=data_cfg["categorical"],
        **training_settings(cfg),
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
    parser = argparse.ArgumentParser(description="Train the insurance charges model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--root", type=Path, default=PROJECT_ROOT, help="Base folder for the paths in the config"
    )
    args = parser.parse_args(argv)
    run_command(lambda: run(args.config, root=args.root), args.config, args.root, logger)


if __name__ == "__main__":
    main()
