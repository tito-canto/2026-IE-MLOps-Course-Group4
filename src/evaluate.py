"""
evaluate.py  [Step 6: EVALUATE]
===============================
Purpose   Score the fitted pipeline on data it has never seen
Input     Fitted model + X_eval, y_eval (the test split, or the reserved sample for the gate)
Output    Dictionary of plain numbers, e.g. {"r2": 0.78, "mae": 4180.5, "rmse": 5920.3}
Called by main.py          Feeds  enforce_quality_gate() (go/no-go), later experiment tracking

Why it matters
- Never score on training data: it hides overfitting
- Metric choice follows the business goal and problem type (set in config: evaluation.metrics)
- Plain numbers are easy to log, compare between runs and turn into a go/no-go decision

Tests     tests/test_evaluate.py (stage 2)

Extracted from notebooks/Insurance_Single_OLS_Adapted.ipynb (sections 6, 8 and 9):
- scores(): R2, MAE and RMSE of actual vs predicted charges
- predict(): one call for statsmodels linear models (via train.predict_linear) and scikit-learn models
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.regression.linear_model import RegressionResultsWrapper

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, require_settings
from src.features import transform_saved_features
from src.load_data import load_data
from src.train import predict_linear
from src.utils import load_model, run_command, write_csv

logger = logging.getLogger(__name__)


def underestimation_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of customers whose actual charges exceed the estimate: the business KPI.

    An underestimated customer costs the company more than it planned for, so
    this is the KPI in the README ("Goal and success metrics"), unlike MAE,
    which ignores the direction of the error.

    Args:
        y_true: Actual target values.
        y_pred: Estimated values, same length as ``y_true``.

    Returns:
        A share between 0 and 1, e.g. ``0.261`` for 26.1% of customers.
    """
    return float(np.mean(np.asarray(y_true) > np.asarray(y_pred)))


METRICS = {
    "r2": r2_score,
    "mae": mean_absolute_error,
    "rmse": lambda y, p: float(np.sqrt(mean_squared_error(y, p))),
    "underestimation_rate": underestimation_rate,
}
DEFAULT_METRICS = ("r2", "mae", "rmse")
# Whether a smaller ("lower") or larger ("higher") value means a better model.
GATE_DIRECTIONS = {"r2": "higher", "mae": "lower", "rmse": "lower", "underestimation_rate": "lower"}
# File names written to --output-dir; they are the CLI's output contract, not settings.
SCORES_FILE = "evaluation_scores.csv"
PREDICTIONS_REPORT_FILE = "evaluation_predictions.csv"


def predict(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Predict with any fitted model, adding the intercept for statsmodels linear models.

    Lets evaluation score both the pipeline's statsmodels results and ordinary
    scikit-learn pipelines through one call.

    Args:
        model: A statsmodels linear model result or any object with ``predict(X)``.
        X: Features in the layout the model was fitted on.

    Returns:
        One float prediction per row of ``X``.

    Raises:
        ValueError: If ``X`` does not match the fitted design.
    """
    if isinstance(model, RegressionResultsWrapper):
        return predict_linear(model, X)
    return np.asarray(model.predict(X), dtype=float)


def scores(
    y_true: Sequence[float], y_pred: Sequence[float], metrics: Sequence[str] = DEFAULT_METRICS
) -> dict[str, float]:
    """Score predictions against actual values with the requested metrics.

    Plain floats are easy to log, compare between runs and feed to
    :func:`check_quality_gate`.

    Args:
        y_true: Actual target values.
        y_pred: Predicted values, same length as ``y_true``.
        metrics: Metric names from ``METRICS`` (``"r2"``, ``"mae"``, ``"rmse"``,
            ``"underestimation_rate"``).

    Returns:
        ``{metric_name: value}``, e.g. ``{"mae": 4035.4}``.

    Raises:
        ValueError: If the inputs differ in shape, are empty or contain NaN,
            or a metric name is unknown.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("Cannot evaluate on an empty set")
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("y_true and y_pred must not contain NaN")

    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}; choose from {sorted(METRICS)}")
    return {name: float(METRICS[name](y_true, y_pred)) for name in metrics}


def evaluate(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: Sequence[float],
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> dict[str, float]:
    """Score a fitted model on held-out data.

    Never pass training rows: scores on training data hide overfitting.

    Args:
        model: A statsmodels linear model result or any object with ``predict(X)``.
        X_eval: Held-out features in the layout the model was fitted on.
        y_eval: Actual target values for ``X_eval``.
        metrics: Metric names from ``METRICS``.

    Returns:
        ``{metric_name: value}`` for the held-out rows.

    Raises:
        ValueError: If predictions and targets do not line up, or a metric is unknown.
    """
    return scores(y_eval, predict(model, X_eval), metrics)


def metrics_from_config(cfg: Mapping[str, Any]) -> list[str]:
    """Read which metrics to compute from the config.

    Args:
        cfg: Loaded configuration; ``evaluation.metrics`` is optional.

    Returns:
        The configured metric names, or ``["r2", "mae", "rmse"]`` if not set.
    """
    return list(cfg.get("evaluation", {}).get("metrics", DEFAULT_METRICS))


def check_quality_gate(
    metrics: Mapping[str, float], cfg: Mapping[str, Any]
) -> dict[str, Any]:
    """Decide whether a model's held-out metrics clear the configured quality gate.

    The gate is read from ``cfg["quality_gate"]`` with keys ``metric`` (one of
    METRICS) and ``threshold`` (a finite number). Lower-is-better metrics pass
    when ``value <= threshold``; higher-is-better metrics pass when
    ``value >= threshold``.

    Args:
        metrics: Scores returned by :func:`scores`, e.g. ``{"mae": 4035.4}``.
        cfg: Loaded configuration containing a ``quality_gate`` section.

    Returns:
        ``{"metric", "value", "threshold", "direction", "passed"}`` describing the decision.

    Raises:
        ValueError: If the gate section is missing or malformed, or its metric
            was not computed for this run.
    """
    gate = cfg.get("quality_gate")
    if not isinstance(gate, Mapping):
        raise ValueError("Config needs a 'quality_gate' section with 'metric' and 'threshold'")
    metric, threshold = gate.get("metric"), gate.get("threshold")
    if metric not in GATE_DIRECTIONS:
        raise ValueError(f"quality_gate.metric must be one of {sorted(GATE_DIRECTIONS)}, got {metric!r}")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold):
        raise ValueError(f"quality_gate.threshold must be a finite number, got {threshold!r}")
    if metric not in metrics:
        raise ValueError(
            f"Quality gate metric {metric!r} was not computed; add it to evaluation.metrics"
        )
    value = float(metrics[metric])
    direction = GATE_DIRECTIONS[metric]
    passed = value <= threshold if direction == "lower" else value >= threshold
    return {"metric": metric, "value": value, "threshold": float(threshold),
            "direction": direction, "passed": bool(passed)}


def enforce_quality_gate(metrics: Mapping[str, float], cfg: Mapping[str, Any]) -> str:
    """Apply the quality gate and stop the run if the model does not pass.

    Args:
        metrics: Scores returned by :func:`scores`, e.g. ``{"mae": 4035.4}``.
        cfg: Loaded configuration containing a ``quality_gate`` section.

    Returns:
        A one-line summary of the passed gate, e.g.
        ``"mae=2000.0000 (required <= 2181.2000)"``, for logging.

    Raises:
        ValueError: If the gate is misconfigured (see :func:`check_quality_gate`)
            or the model fails it; the message starts with ``Quality gate failed``.
    """
    gate = check_quality_gate(metrics, cfg)
    symbol = "<=" if gate["direction"] == "lower" else ">="
    summary = f"{gate['metric']}={gate['value']:.4f} (required {symbol} {gate['threshold']:.4f})"
    if not gate["passed"]:
        raise ValueError(f"Quality gate failed: {summary}; the model is not good enough to use")
    return summary


def prediction_report(frame: pd.DataFrame, predicted: Sequence[float], target: str) -> pd.DataFrame:
    """Build the row-level error report from notebook section 9.

    Row-level errors show which customers the model under- or overestimates,
    which a single MAE value hides.

    Args:
        frame: Held-out rows including the target; not modified.
        predicted: One prediction per row of ``frame``, in row order.
        target: Target column name.

    Returns:
        A copy of ``frame`` (same index) with ``predicted_charges``,
        ``residual`` (actual minus predicted) and ``absolute_error`` columns.

    Raises:
        ValueError: If there is not exactly one prediction per row.
    """
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (len(frame),):
        raise ValueError("Expected one prediction per evaluation row")
    report = frame.copy()
    report["predicted_charges"] = predicted
    report["residual"] = report[target] - report["predicted_charges"]
    report["absolute_error"] = report["residual"].abs()
    return report


def run(
    config_path: Path,
    data_path: Path,
    model_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, float]:
    """Score a saved model on a held-out CSV, optionally exporting the results.

    Notebook bundles receive their saved encoding and imputation; ordinary
    fitted pipelines receive the raw predictor columns. No preprocessing is
    fitted here. Only load trusted joblib artifacts.

    Args:
        config_path: YAML settings file (``paths.model``, ``evaluation.metrics``;
            ``data.target`` for models that are not bundles).
        data_path: Held-out CSV including the target column; never training data.
        model_path: Optional model file overriding ``paths.model``.
        output_dir: Optional folder for ``evaluation_scores.csv`` and
            ``evaluation_predictions.csv``.

    Returns:
        ``{metric_name: value}`` for the held-out rows.

    Raises:
        FileNotFoundError: If the config, model or data file does not exist.
        ValueError: If a required setting is missing, the data has no target
            column, or scoring fails (see :func:`scores`).
        KeyError: If the data lacks a predictor column.
    """
    cfg = load_config(config_path)
    require_settings(cfg, [] if model_path else ["paths.model"])
    artifact = load_model(model_path or PROJECT_ROOT / cfg["paths"]["model"])
    if isinstance(artifact, dict):
        target, model = artifact["target"], artifact["model"]
    else:
        require_settings(cfg, ["data.target"])
        target, model = cfg["data"]["target"], artifact

    frame = load_data(data_path)
    if target not in frame.columns:
        raise ValueError(
            f"Held-out data {data_path} has no target column {target!r}; "
            "evaluation needs the actual values to score against"
        )
    if isinstance(artifact, dict):
        X = transform_saved_features(artifact, frame)
    else:
        X = frame.drop(columns=[target])
    predicted = predict(model, X)
    result = scores(frame[target], predicted, metrics_from_config(cfg))
    if output_dir is not None:
        write_csv(pd.DataFrame([result]), output_dir / SCORES_FILE)
        write_csv(prediction_report(frame, predicted, target), output_dir / PREDICTIONS_REPORT_FILE)
    logger.info("Held-out metrics: %s", json.dumps(result, allow_nan=False))
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    """Evaluate a saved model on an explicitly supplied held-out CSV.

    Run: ``python -m src.evaluate --data held_out.csv [--model model.joblib] [--output-dir out]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        ``{metric_name: value}``, also logged as JSON (console and log file);
        ``--output-dir`` saves them as CSV.

    Raises:
        SystemExit: With code 2 for bad arguments, or code 1 if a file is
            missing, the data is unusable or a setting is missing.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data", type=Path, required=True, help="Held-out CSV; never training data")
    parser.add_argument("--model", type=Path, help="Trusted joblib model or notebook bundle")
    parser.add_argument("--output-dir", type=Path, help="Optionally save metrics and prediction CSVs")
    args = parser.parse_args(argv)
    result = run_command(lambda: run(args.config, args.data, args.model, args.output_dir),
                         args.config, PROJECT_ROOT, logger)
    return result


if __name__ == "__main__":
    main()
