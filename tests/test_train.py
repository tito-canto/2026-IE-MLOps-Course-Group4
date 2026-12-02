"""Tests for src/train.py."""
import joblib
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import yaml

from src.config import DEFAULT_CONFIG_PATH
from src.evaluate import evaluate, scores
from src.features import prepare_features, select_feature_columns, transform_features
from src.infer import infer
from src.train import (
    fit_model,
    fit_linear,
    main,
    model_bundle,
    objective_mismatch,
    predict_linear,
    run,
    save_model,
    split_data,
    split_settings,
    train_model,
    training_settings,
)

TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
PREDICTORS = NUMERIC + CATEGORICAL
SEED = 47
SIZES = {"reserved_size": 0.10, "test_size": 0.25}
OBJECTIVE = "absolute_error"
EXPECTED_COLUMNS = [
    "age",
    "bmi",
    "children",
    "sex_male",
    "smoker_yes",
    "region_northwest",
    "region_southeast",
    "region_southwest",
]


def make_clean(rows: int = 200, seed: int = 0) -> pd.DataFrame:
    """Build clean data whose charges follow a known formula plus a little noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 65, rows).astype(float),
            "sex": rng.choice(["female", "male"], rows),
            "bmi": rng.uniform(18, 45, rows),
            "children": rng.integers(0, 5, rows).astype(float),
            "smoker": rng.choice(["no", "yes"], rows),
            "region": rng.choice(["northeast", "northwest", "southeast", "southwest"], rows),
        }
    )
    df[TARGET] = (
        1000
        + 250 * df["age"]
        + 300 * df["bmi"]
        + 20000 * (df["smoker"] == "yes")
        + rng.normal(0, 10, rows)
    )
    return df


def fitted_medians(recipe):
    """Return the medians a fitted recipe's imputer learned, in feature-column order."""
    return recipe.named_transformers_["features"].named_steps["impute"].statistics_


def run_train(df: pd.DataFrame):
    """Train on ``df`` with this module's column roles and seed."""
    return train_model(df, TARGET, NUMERIC, CATEGORICAL, SEED, **SIZES, objective=OBJECTIVE)


def test_split_sizes_and_rows_do_not_overlap():
    """Splits are 10% reserved, then 75/25 train/test, with no row in two splits."""
    df = make_clean()
    splits = split_data(df, SEED, **SIZES)

    assert len(splits.reserved) == 20
    assert len(splits.test) == 45
    assert len(splits.train) == 135
    assert len(splits.development) == 180

    assert set(splits.train.index) | set(splits.test.index) == set(splits.development.index)
    assert not set(splits.train.index) & set(splits.test.index)
    assert not set(splits.development.index) & set(splits.reserved.index)


@pytest.mark.parametrize("sizes, message", [
    ({"reserved_size": 0, "test_size": 0.25}, "split.reserved_size must be a number strictly between 0 and 1"),
    ({"reserved_size": 0.1, "test_size": 1.5}, "split.test_size must be a number strictly between 0 and 1"),
    ({"reserved_size": "10%", "test_size": 0.25}, "split.reserved_size"),
])
def test_split_sizes_outside_zero_and_one_are_rejected(sizes, message):
    """A split size of 0, 1 or more, or not a number, is a clear config error."""
    with pytest.raises(ValueError, match=message):
        split_data(make_clean(), SEED, **sizes)


def test_split_settings_reads_seed_and_sizes_from_the_config():
    """split_settings returns the seed and sizes, and names any missing setting."""
    cfg = {"variables": {"seed": 3}, "split": {"reserved_size": 0.2, "test_size": 0.3}}
    assert split_settings(cfg) == {"seed": 3, "reserved_size": 0.2, "test_size": 0.3}
    with pytest.raises(ValueError, match="split.test_size"):
        split_settings({"variables": {"seed": 3}, "split": {"reserved_size": 0.2}})


def test_split_is_repeatable_and_depends_on_the_seed():
    """The same seed gives the same splits; another seed gives different ones."""
    df = make_clean()
    first = split_data(df, SEED, **SIZES)
    second = split_data(df, SEED, **SIZES)
    other = split_data(df, SEED + 1, **SIZES)

    pdt.assert_frame_equal(first.train, second.train)
    pdt.assert_frame_equal(first.reserved, second.reserved)
    assert set(first.reserved.index) != set(other.reserved.index)


def test_first_level_of_each_category_is_dropped():
    """The alphabetically first level of each category is the dropped reference."""
    assert select_feature_columns(make_clean(), PREDICTORS, CATEGORICAL) == EXPECTED_COLUMNS


def test_prepare_features_ignores_unseen_levels_and_fills_absent_ones():
    """Unseen levels are dropped and absent ones filled with 0, keeping the frozen columns."""
    frame = make_clean(rows=3)
    frame["region"] = ["southeast", "atlantis", "northeast"]
    frame["smoker"] = "no"

    X = prepare_features(frame, PREDICTORS, CATEGORICAL, EXPECTED_COLUMNS)

    assert X.columns.tolist() == EXPECTED_COLUMNS
    assert X["region_southeast"].tolist() == [1.0, 0.0, 0.0]
    assert X["region_southwest"].tolist() == [0.0, 0.0, 0.0]
    assert X["smoker_yes"].tolist() == [0.0, 0.0, 0.0]
    assert (X.dtypes == float).all()


def test_fit_ols_rejects_a_rank_deficient_design():
    """Two columns that always move together stop training with a clear error."""
    X = pd.DataFrame({"age": [20.0, 30.0, 40.0, 50.0], "age_copy": [40.0, 60.0, 80.0, 100.0]})
    with pytest.raises(ValueError, match=r"rank-deficient \(rank 2 of 3 columns\)"):
        fit_linear(X, pd.Series([1.0, 2.0, 3.0, 5.0]), OBJECTIVE)


def test_fit_ols_rejects_a_constant_feature():
    """A feature that never varies duplicates the intercept and is rejected."""
    X = pd.DataFrame({"age": [20.0, 30.0, 40.0], "smoker_yes": [0.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_linear(X, pd.Series([1.0, 2.0, 4.0]), OBJECTIVE)


def test_fit_ols_rejects_mismatched_lengths():
    """Features and target of different lengths are named in the error."""
    with pytest.raises(ValueError, match="3 rows but the target has 2"):
        fit_linear(pd.DataFrame({"age": [1.0, 2.0, 3.0]}), pd.Series([1.0, 2.0]), OBJECTIVE)


def test_fit_recovers_known_coefficients():
    """OLS recovers the coefficients used to generate the data."""
    model, _ = fit_model(make_clean(), TARGET, PREDICTORS, CATEGORICAL, EXPECTED_COLUMNS, OBJECTIVE)

    assert model.params["const"] == pytest.approx(1000, abs=20)
    assert model.params["age"] == pytest.approx(250, abs=1)
    assert model.params["bmi"] == pytest.approx(300, abs=1)
    assert model.params["smoker_yes"] == pytest.approx(20000, abs=10)


def test_imputer_uses_medians_of_the_frame_it_was_fitted_on():
    """The imputer learns the medians of the rows it is fitted on."""
    df = make_clean()
    df.loc[df.index[:5], "bmi"] = np.nan

    model, recipe = fit_model(df, TARGET, PREDICTORS, CATEGORICAL, EXPECTED_COLUMNS, OBJECTIVE)

    position = EXPECTED_COLUMNS.index("bmi")
    assert fitted_medians(recipe)[position] == pytest.approx(df["bmi"].median())
    assert model.nobs == len(df)


def test_train_model_fits_each_model_on_the_right_rows():
    """The train-split model uses train rows; the final model uses all development rows."""
    df = make_clean()
    result = run_train(df)

    assert result.train_model.nobs == len(result.splits.train)
    assert result.final_model.nobs == len(result.splits.development)
    assert result.feature_columns == EXPECTED_COLUMNS


def test_imputers_do_not_learn_from_held_out_rows():
    """Extreme values in test and reserved rows do not move the training medians."""
    df = make_clean()
    splits = split_data(df, SEED, **SIZES)
    # An extreme value in rows outside the fit must not move the train-only median.
    df.loc[splits.test.index, "bmi"] = 1000.0
    df.loc[splits.reserved.index, "bmi"] = 1000.0

    result = run_train(df)

    position = EXPECTED_COLUMNS.index("bmi")
    assert fitted_medians(result.train_preprocessor)[position] == pytest.approx(
        result.splits.train["bmi"].median()
    )
    assert fitted_medians(result.train_preprocessor)[position] < 100


def test_final_model_ignores_reserved_rows():
    """Changing reserved targets does not change either fitted model."""
    df = make_clean()
    baseline = run_train(df)

    changed = df.copy()
    changed.loc[baseline.splits.reserved.index, TARGET] = 1e9
    result = run_train(changed)

    pdt.assert_series_equal(result.final_model.params, baseline.final_model.params)
    pdt.assert_series_equal(result.train_model.params, baseline.train_model.params)


def test_training_is_repeatable():
    """Training twice on the same data gives identical coefficients."""
    df = make_clean()
    pdt.assert_series_equal(run_train(df).final_model.params, run_train(df).final_model.params)


def test_input_is_not_modified():
    """Training leaves the caller's data untouched."""
    df = make_clean()
    original = df.copy()
    run_train(df)
    pdt.assert_frame_equal(df, original)


def write_project(tmp_path, clean: pd.DataFrame):
    """Write ``clean`` as the processed CSV plus a training config; return the config path."""
    (tmp_path / "data" / "processed").mkdir(parents=True)
    clean.to_csv(tmp_path / "data" / "processed" / "processed.csv", index=False)
    cfg = {
        "paths": {
            "processed_data": "data/processed/processed.csv",
            "model": "models/model.joblib",
        },
        "data": {"target": TARGET, "numeric": NUMERIC, "categorical": CATEGORICAL},
        "variables": {"seed": SEED},
        "split": SIZES,
        "model": {"objective": OBJECTIVE},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    return config_path


def test_run_saves_a_bundle_that_reproduces_predictions(tmp_path):
    """run() saves a complete bundle that reproduces the in-memory predictions."""
    config_path = write_project(tmp_path, make_clean())
    result = run(config_path, root=tmp_path)

    bundle = joblib.load(tmp_path / "models" / "model.joblib")
    assert list(bundle) == [
        "model",
        "predictors",
        "categorical",
        "feature_columns",
        "target",
        "preprocessor",
    ]
    assert bundle["predictors"] == PREDICTORS
    assert bundle["categorical"] == CATEGORICAL
    assert bundle["feature_columns"] == EXPECTED_COLUMNS
    assert bundle["target"] == TARGET
    np.testing.assert_allclose(bundle["preprocessor"].transform(result.splits.reserved),
                               result.final_preprocessor.transform(result.splits.reserved))

    reserved = result.splits.reserved
    X = transform_features(bundle["preprocessor"], reserved, EXPECTED_COLUMNS)
    assert np.allclose(predict_linear(bundle["model"], X), predict_linear(result.final_model, X))
    from src.infer import infer

    np.testing.assert_allclose(infer(bundle, reserved).prediction, predict_linear(result.final_model, X))


def test_saved_model_does_not_contain_training_rows(tmp_path):
    """The saved model holds no training rows, keeping personal data out of the file."""
    config_path = write_project(tmp_path, make_clean())
    run(config_path, root=tmp_path)

    bundle = joblib.load(tmp_path / "models" / "model.joblib")
    assert bundle["model"].model.exog is None
    assert bundle["model"].model.endog is None


def test_model_bundle_predicts_like_the_saved_file_without_touching_disk(tmp_path):
    """The in-memory bundle the gate is scored on is the one save_model writes."""
    result = run_train(make_clean())
    bundle = model_bundle(result, TARGET, NUMERIC, CATEGORICAL)
    assert list(bundle) == ["model", "predictors", "categorical", "feature_columns", "target", "preprocessor"]
    assert bundle["model"].model.exog is None
    assert list(tmp_path.iterdir()) == []
    model_path = tmp_path / "model.joblib"
    save_model(result, model_path, TARGET, NUMERIC, CATEGORICAL)
    reserved = result.splits.reserved
    pdt.assert_frame_equal(infer(bundle, reserved), infer(joblib.load(model_path), reserved))


def test_save_model_raises_when_the_saved_file_does_not_reproduce_the_model(tmp_path, monkeypatch):
    """A bundle that reloads with different predictions is rejected, naming the file."""
    result = run_train(make_clean())
    real_load = joblib.load

    def load_with_wrong_model(path):
        """Reload the bundle but swap in the train-split model, which predicts differently."""
        bundle = real_load(path)
        bundle["model"] = result.train_model
        return bundle

    monkeypatch.setattr("src.train.joblib.load", load_with_wrong_model)
    model_path = tmp_path / "model.joblib"
    with pytest.raises(ValueError, match="does not reproduce the fitted model"):
        save_model(result, model_path, TARGET, NUMERIC, CATEGORICAL)


def test_main_cli(tmp_path):
    """The command line entry point trains and saves the model."""
    config_path = write_project(tmp_path, make_clean())
    main(["--config", str(config_path), "--root", str(tmp_path)])
    assert (tmp_path / "models" / "model.joblib").exists()


def test_main_exits_with_an_error_when_processed_data_is_missing(tmp_path):
    """A missing processed CSV exits with code 1 instead of a traceback."""
    config_path = write_project(tmp_path, make_clean())
    (tmp_path / "data" / "processed" / "processed.csv").unlink()

    with pytest.raises(SystemExit) as excinfo:
        main(["--config", str(config_path), "--root", str(tmp_path)])
    assert excinfo.value.code == 1


def test_repo_config_has_training_settings():
    """The project config has the model path, processed data path, seed and columns."""
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    assert cfg["paths"]["model"]
    assert cfg["paths"]["processed_data"]
    assert isinstance(cfg["variables"]["seed"], int)
    assert cfg["data"]["target"] == TARGET
    assert set(cfg["data"]["numeric"] + cfg["data"]["categorical"]) == set(cfg["data"]["feature"])


# ---------- integration: train -> evaluate ----------

def test_train_split_model_is_scored_by_evaluate_on_the_test_split():
    """The train-split model and its preprocessor feed evaluate() on unseen test rows."""
    result = run_train(make_clean())
    test = result.splits.test
    X_test = transform_features(result.train_preprocessor, test, result.feature_columns)
    metrics = evaluate(result.train_model, X_test, test[TARGET])
    assert set(metrics) == {"r2", "mae", "rmse"}
    assert metrics["r2"] > 0.99
    assert metrics["mae"] < 50


def test_saved_bundle_scores_like_the_final_model_on_reserved_rows(tmp_path):
    """Saved bundle -> infer -> scores matches evaluate() on the in-memory final model."""
    result = run_train(make_clean())
    model_path = tmp_path / "model.joblib"
    save_model(result, model_path, TARGET, NUMERIC, CATEGORICAL)
    reserved = result.splits.reserved

    from_bundle = scores(reserved[TARGET], infer(joblib.load(model_path), reserved)["prediction"])
    X_reserved = pd.DataFrame(
        result.final_preprocessor.transform(reserved),
        columns=result.feature_columns,
        index=reserved.index,
    )
    assert from_bundle == pytest.approx(evaluate(result.final_model, X_reserved, reserved[TARGET]))


# ---------- training objective matches the business case ----------

def test_absolute_error_objective_ignores_an_outlier_that_pulls_ols():
    """Median regression keeps the true slope despite one extreme cost; OLS does not."""
    X = pd.DataFrame({"age": np.arange(1.0, 21.0)})
    y = 2 * X["age"] + 1
    y.iloc[-1] = 1000.0
    assert fit_linear(X, y, "absolute_error").params["age"] == pytest.approx(2.0, abs=0.01)
    assert fit_linear(X, y, "squared_error").params["age"] > 10


def test_unknown_objective_is_rejected():
    """An objective name the pipeline does not know is a clear config error."""
    with pytest.raises(ValueError, match="model.objective must be one of"):
        fit_linear(pd.DataFrame({"age": [1.0, 2.0, 3.0]}), pd.Series([1.0, 2.0, 3.0]), "huber")


def test_training_settings_add_the_objective_to_the_split_settings():
    """training_settings returns everything train_model needs and validates the objective."""
    cfg = {"variables": {"seed": 3}, "split": {"reserved_size": 0.2, "test_size": 0.3},
           "model": {"objective": "absolute_error"}}
    assert training_settings(cfg) == {"seed": 3, "reserved_size": 0.2, "test_size": 0.3,
                                      "objective": "absolute_error", "derived": {}}
    cfg["model"]["objective"] = "huber"
    with pytest.raises(ValueError, match="model.objective must be one of"):
        training_settings(cfg)


@pytest.mark.parametrize("metric, objective, mismatch", [
    ("mae", "absolute_error", False), ("mae", "squared_error", True),
    ("rmse", "squared_error", False), ("r2", "absolute_error", True),
    ("underestimation_rate", "absolute_error", False),
])
def test_objective_mismatch_flags_training_that_ignores_the_gate_metric(metric, objective, mismatch):
    """A warning is produced only when the objective is not the right one for the gate metric."""
    cfg = {"quality_gate": {"metric": metric}, "model": {"objective": objective}}
    assert (objective_mismatch(cfg) is not None) is mismatch


def test_project_training_objective_matches_the_quality_gate_metric():
    """The case judges MAE, so the project's model minimises absolute error."""
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    assert cfg["quality_gate"]["metric"] == "mae"
    assert cfg["model"]["objective"] == "absolute_error"
    assert objective_mismatch(cfg) is None
