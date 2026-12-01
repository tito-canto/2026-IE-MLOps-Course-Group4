"""Tests for src/evaluate.py."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.evaluate import (
    DEFAULT_METRICS, check_quality_gate, enforce_quality_gate, evaluate, metrics_from_config, predict, scores,
)
from src.clean_data import clean_data
from src.train import train_model


@pytest.fixture
def data():
    """Return 200 rows of age and bmi with a known linear target plus noise."""
    rng = np.random.default_rng(47)
    X = pd.DataFrame({"age": rng.uniform(18, 64, 200), "bmi": rng.uniform(16, 50, 200)})
    y = 250 * X["age"] + 300 * X["bmi"] + 1000 + rng.normal(0, 500, 200)
    return X, y


def test_perfect_predictions():
    """Exact predictions score r2 = 1 and zero error."""
    result = scores([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert result == {"r2": 1.0, "mae": 0.0, "rmse": 0.0}


def test_known_values():
    """MAE and RMSE match hand-computed values, and only requested metrics are returned."""
    result = scores([0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 3.0, -3.0], metrics=["mae", "rmse"])
    assert result["mae"] == pytest.approx(2.0)
    assert result["rmse"] == pytest.approx(np.sqrt(5.0))
    assert "r2" not in result


def test_returns_plain_floats():
    """Scores are plain Python floats, ready to log or compare."""
    result = scores(np.array([1, 2, 3]), pd.Series([1.5, 2.5, 2.0]))
    assert set(result) == set(DEFAULT_METRICS)
    assert all(type(v) is float for v in result.values())


@pytest.mark.parametrize(
    "y_true, y_pred, message",
    [
        ([1.0, 2.0], [1.0], "Shape mismatch"),
        ([], [], "empty"),
        ([1.0, np.nan], [1.0, 2.0], "NaN"),
    ],
)
def test_bad_inputs_raise(y_true, y_pred, message):
    """Mismatched, empty or NaN inputs raise a ValueError saying which."""
    with pytest.raises(ValueError, match=message):
        scores(y_true, y_pred)


def test_unknown_metric_raises():
    """An unknown metric name raises a ValueError naming it."""
    with pytest.raises(ValueError, match="pr_auc"):
        scores([1.0, 2.0], [1.0, 2.0], metrics=["pr_auc"])


def test_statsmodels_ols_gets_intercept(data):
    """predict() adds the intercept column a statsmodels OLS fit expects."""
    X, y = data
    model = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    expected = model.predict(sm.add_constant(X, has_constant="add"))
    np.testing.assert_allclose(predict(model, X), expected)


def test_evaluate_matches_notebook_scores(data):
    """evaluate() reproduces the notebook's R2, MAE and RMSE formulas on held-out rows."""
    X, y = data
    X_train, X_eval, y_train, y_eval = X[:150], X[150:], y[:150], y[150:]
    model = sm.OLS(y_train, sm.add_constant(X_train, has_constant="add")).fit()

    result = evaluate(model, X_eval, y_eval)
    pred = model.predict(sm.add_constant(X_eval, has_constant="add"))
    assert result["r2"] == pytest.approx(1 - ((y_eval - pred) ** 2).sum() / ((y_eval - y_eval.mean()) ** 2).sum())
    assert result["mae"] == pytest.approx(np.abs(y_eval - pred).mean())
    assert result["rmse"] == pytest.approx(np.sqrt(((y_eval - pred) ** 2).mean()))
    assert result["r2"] > 0.9


def test_evaluate_works_with_sklearn_models(data):
    """evaluate() also scores ordinary scikit-learn models."""
    X, y = data
    model = LinearRegression().fit(X[:150], y[:150])
    result = evaluate(model, X[150:], y[150:])
    assert result["r2"] > 0.9


def test_metrics_from_config():
    """Metric names come from evaluation.metrics, with all three as the default."""
    assert metrics_from_config({}) == list(DEFAULT_METRICS)
    assert metrics_from_config({"evaluation": {"metrics": ["mae"]}}) == ["mae"]
    repo_metrics = metrics_from_config(load_config(DEFAULT_CONFIG_PATH))
    assert scores([1.0, 2.0, 3.0], [1.0, 2.0, 2.5], repo_metrics)


def test_prediction_report_preserves_rows_and_input():
    """The row-level report keeps the index, adds residuals and leaves the input untouched."""
    from src.evaluate import prediction_report

    frame = pd.DataFrame({"charges": [10., 20.]}, index=[8, 3])
    original = frame.copy(deep=True)
    report = prediction_report(frame, [12., 17.], "charges")
    pd.testing.assert_frame_equal(frame, original)
    assert report.index.tolist() == [8, 3]
    assert report["residual"].tolist() == [-2., 3.]
    assert report["absolute_error"].tolist() == [2., 3.]
    with pytest.raises(ValueError, match="one prediction"):
        prediction_report(frame, [1.], "charges")


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("export", [False, True])
def test_cli_saved_models_and_exports(tmp_path, caplog, bundle, export):
    """The CLI scores plain models and saved bundles, optionally exporting score CSVs."""
    import json
    import joblib
    import yaml
    from src.evaluate import main
    from src.features import build_feature_recipe

    train = pd.DataFrame({"age": [20., 30., 40., 50.], "sex": ["f", "m", "f", "m"]})
    encoded = pd.get_dummies(train, columns=["sex"], dtype=float).drop(columns="sex_f")
    y = 10 * train.age + 50 * encoded.sex_m
    model = sm.OLS(y, sm.add_constant(encoded, has_constant="add")).fit()
    held_out = pd.DataFrame({"age": [25., np.nan], "sex": ["f", "f"], "charges": [250., 350.]})
    if bundle:
        preprocessor = build_feature_recipe(list(train.columns), ["sex"], list(encoded.columns)).fit(train)
        artifact = dict(model=model, preprocessor=preprocessor, predictors=list(train.columns),
                        categorical=["sex"], feature_columns=list(encoded.columns), target="charges")
    else:
        model = LinearRegression().fit(train[["age"]], 10 * train.age)
        artifact = model
        held_out = pd.DataFrame({"age": [25., 35.], "charges": [250., 350.]})
    model_path = tmp_path / "model.joblib"
    joblib.dump(artifact, model_path)
    data_path = tmp_path / "held_out.csv"
    held_out.to_csv(data_path, index=False)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({"paths": {"model": str(model_path)}, "data": {"target": "charges"},
                                        "evaluation": {"metrics": ["mae", "rmse"]}}))
    output = tmp_path / "reports"
    args = ["--config", str(cfg_path), "--data", str(data_path)]
    if export:
        args += ["--output-dir", str(output)]
    result = main(args)
    assert result == pytest.approx({"mae": 0., "rmse": 0.}, abs=1e-9)
    logged = caplog.text.split("Held-out metrics: ", 1)[1].splitlines()[0]
    assert json.loads(logged) == result
    if export:
        saved = pd.read_csv(output / "evaluation_predictions.csv")
        np.testing.assert_allclose(saved.predicted_charges, held_out.charges)
        assert list(pd.read_csv(output / "evaluation_scores.csv")) == ["mae", "rmse"]
    else:
        assert not output.exists()


def test_cli_requires_explicit_held_out_data():
    """The CLI refuses to run without --data, so training rows are never scored by default."""
    from src.evaluate import main

    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


@pytest.mark.parametrize("metric, value, threshold, passed", [
    ("mae", 4000.0, 4500, True), ("mae", 4600.0, 4500, False),
    ("rmse", 4500.0, 4500, True), ("r2", 0.8, 0.75, True), ("r2", 0.7, 0.75, False),
])
def test_quality_gate_direction(metric, value, threshold, passed):
    """Lower-is-better metrics pass at or below the threshold; r2 passes at or above it."""
    cfg = {"quality_gate": {"metric": metric, "threshold": threshold}}
    result = check_quality_gate({metric: value}, cfg)
    assert result["passed"] is passed
    assert result["value"] == value


@pytest.mark.parametrize("gate, message", [
    (None, "quality_gate"), ({"metric": "mape", "threshold": 1}, "metric"),
    ({"metric": "mae", "threshold": "low"}, "threshold"), ({"metric": "mae", "threshold": True}, "threshold"),
    ({"metric": "mae", "threshold": float("nan")}, "threshold"), ({"metric": "r2", "threshold": 0.5}, "not computed"),
])
def test_quality_gate_rejects_bad_config(gate, message):
    """A missing or malformed quality_gate section raises a clear ValueError."""
    cfg = {} if gate is None else {"quality_gate": gate}
    with pytest.raises(ValueError, match=message):
        check_quality_gate({"mae": 1.0}, cfg)


def test_project_config_gate_matches_scored_metrics():
    """The project's gate metric is one of the metrics the pipeline computes."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg["quality_gate"]["metric"] in metrics_from_config(cfg)


def test_enforce_quality_gate_returns_summary_when_passed():
    """A passed gate returns a readable summary for the log."""
    cfg = {"quality_gate": {"metric": "mae", "threshold": 100}}
    assert enforce_quality_gate({"mae": 90.0}, cfg) == "mae=90.0000 (required <= 100.0000)"


def test_enforce_quality_gate_raises_when_failed():
    """A failed gate raises a ValueError starting with 'Quality gate failed'."""
    cfg = {"quality_gate": {"metric": "r2", "threshold": 0.8}}
    with pytest.raises(ValueError, match=r"Quality gate failed: r2=0\.5000 \(required >= 0\.8000\)"):
        enforce_quality_gate({"r2": 0.5}, cfg)


# ---------- integration: evaluate -> quality gate ----------

@pytest.fixture
def reserved_metrics(raw_frame, column_kwargs, split_kwargs):
    """Score a model trained by the real pipeline stages on its reserved rows."""
    result = train_model(clean_data(raw_frame, **column_kwargs), **column_kwargs, **split_kwargs)
    reserved = result.splits.reserved
    X = pd.DataFrame(result.final_preprocessor.transform(reserved),
                     columns=result.feature_columns, index=reserved.index)
    return evaluate(result.final_model, X, reserved[column_kwargs["target"]])


def test_evaluated_metrics_pass_a_gate_above_the_measured_error(reserved_metrics):
    """A threshold just above the measured MAE lets the run continue."""
    cfg = {"quality_gate": {"metric": "mae", "threshold": reserved_metrics["mae"] * 1.01}}
    assert enforce_quality_gate(reserved_metrics, cfg).startswith("mae=")


def test_evaluated_metrics_fail_a_gate_below_the_measured_error(reserved_metrics):
    """A threshold just below the measured MAE stops the run with a clear message."""
    cfg = {"quality_gate": {"metric": "mae", "threshold": reserved_metrics["mae"] * 0.99}}
    with pytest.raises(ValueError, match="Quality gate failed"):
        enforce_quality_gate(reserved_metrics, cfg)


def test_gate_metric_must_be_one_the_evaluation_computed(reserved_metrics):
    """The gate refuses a metric that evaluation did not produce."""
    cfg = {"quality_gate": {"metric": "r2", "threshold": 0.5}}
    with pytest.raises(ValueError, match="not computed"):
        enforce_quality_gate({"mae": reserved_metrics["mae"]}, cfg)


# ---------- run(): held-out data checks and CLI errors ----------

@pytest.fixture
def saved_regression(tmp_path):
    """Save a plain scikit-learn model and a config naming the target; return both paths."""
    import joblib
    import yaml

    model_path = tmp_path / "model.joblib"
    joblib.dump(LinearRegression().fit(pd.DataFrame({"age": [1.0, 2.0, 3.0]}), [10.0, 20.0, 30.0]),
                model_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"paths": {"model": str(model_path)}, "data": {"target": "charges"}}))
    return model_path, config


def test_run_rejects_held_out_data_without_the_target(saved_regression, tmp_path):
    """Held-out rows with no target column are rejected with the column named."""
    from src.evaluate import run

    _, config = saved_regression
    data = tmp_path / "no_target.csv"
    pd.DataFrame({"age": [4.0]}).to_csv(data, index=False)
    with pytest.raises(ValueError, match="has no target column 'charges'"):
        run(config, data)


def test_cli_exits_cleanly_when_the_held_out_file_is_missing(saved_regression, tmp_path, caplog):
    """A missing --data file ends with exit code 1 and a clear message, not a traceback."""
    from src.evaluate import main

    _, config = saved_regression
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config), "--data", str(tmp_path / "missing.csv")])
    assert exc.value.code == 1
    assert "not found" in caplog.text


# ---------- business KPI ----------

def test_underestimation_rate_counts_customers_charged_more_than_estimated():
    """Only estimates below the actual charges count; exact and over-estimates do not."""
    assert scores([100.0, 100.0, 100.0, 100.0], [90.0, 100.0, 120.0, 50.0],
                  metrics=["underestimation_rate"]) == {"underestimation_rate": 0.5}


def test_underestimation_rate_can_be_the_gate_metric_and_lower_is_better():
    """The KPI can drive the quality gate, passing at or below its threshold."""
    cfg = {"quality_gate": {"metric": "underestimation_rate", "threshold": 0.209}}
    assert check_quality_gate({"underestimation_rate": 0.20}, cfg)["passed"] is True
    assert check_quality_gate({"underestimation_rate": 0.26}, cfg)["passed"] is False
