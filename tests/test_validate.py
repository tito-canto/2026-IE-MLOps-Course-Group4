"""Tests for src/validate.py."""
import logging

import pandas as pd
import pandas.testing as pdt
import pytest
import yaml

import numpy as np

from src import clean_data, train
from src.config import DEFAULT_CONFIG_PATH
from src.validate import (
    category_errors, main, range_errors, run, validate_data, validation_rules,
)

TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
REQUIRED = NUMERIC + CATEGORICAL + [TARGET]


def make_clean() -> pd.DataFrame:
    """Return three valid cleaned rows with every required column."""
    return pd.DataFrame(
        {
            "age": [19, 18, 28],
            "sex": ["female", "male", "male"],
            "bmi": [27.9, 33.77, 33.0],
            "children": [0, 1, 3],
            "smoker": ["yes", "no", "no"],
            "region": ["southwest", "southeast", "southeast"],
            "charges": [16884.92, 1725.55, 4449.46],
        }
    )


def run_validate(df: pd.DataFrame, expected_rows: int | None = None) -> bool:
    """Validate ``df`` with this module's rules and an optional row count."""
    return validate_data(df, REQUIRED, TARGET, NUMERIC, expected_rows=expected_rows)


def test_valid_data_returns_true():
    """Valid data returns True."""
    assert run_validate(make_clean()) is True


def test_matching_row_count_passes():
    """A matching expected row count passes."""
    assert run_validate(make_clean(), expected_rows=3) is True


def test_row_count_is_not_checked_when_not_set():
    """Without expected_rows, any non-empty row count passes."""
    assert run_validate(make_clean().head(1)) is True


def test_wrong_row_count_raises():
    """A different row count raises with both the expected and actual counts."""
    with pytest.raises(ValueError, match="Expected 1338 rows, found 3"):
        run_validate(make_clean(), expected_rows=1338)


def test_empty_data_raises():
    """Data with no rows is rejected."""
    with pytest.raises(ValueError, match="no rows"):
        run_validate(make_clean().head(0))


@pytest.mark.parametrize("column", REQUIRED)
def test_missing_required_column_raises(column):
    """Each missing required column is named in the error."""
    with pytest.raises(ValueError, match=f"Missing required columns: .*{column}"):
        run_validate(make_clean().drop(columns=column))


def test_target_and_numeric_columns_are_required_even_if_not_listed():
    """The target and numeric columns are required even when not in required_columns."""
    with pytest.raises(ValueError, match="Missing required columns: .*charges"):
        validate_data(make_clean().drop(columns=TARGET), [], TARGET, NUMERIC)
    with pytest.raises(ValueError, match="Missing required columns: .*bmi"):
        validate_data(make_clean().drop(columns="bmi"), [], TARGET, NUMERIC)


@pytest.mark.parametrize("column", NUMERIC + [TARGET])
def test_text_in_numeric_column_raises(column):
    """Text in a numeric column is rejected and the column named."""
    df = make_clean().astype({column: "object"})
    df.loc[0, column] = "not a number"
    with pytest.raises(ValueError, match=f"Columns must be numeric: .*{column}"):
        run_validate(df)


def test_missing_target_value_raises():
    """Missing target values are counted in the error."""
    df = make_clean()
    df.loc[[0, 2], TARGET] = None
    with pytest.raises(ValueError, match="'charges' has 2 missing values"):
        run_validate(df)


def test_all_failures_are_reported_together():
    """Every failed rule appears in one error, so one run shows everything to fix."""
    df = make_clean().drop(columns="bmi").astype({"age": "object"})
    df.loc[0, "age"] = "old"
    df.loc[1, TARGET] = None
    with pytest.raises(ValueError) as excinfo:
        run_validate(df, expected_rows=1338)
    message = str(excinfo.value)
    assert "Missing required columns: ['bmi']" in message
    assert "Expected 1338 rows, found 3" in message
    assert "Columns must be numeric: ['age']" in message
    assert "'charges' has 1 missing values" in message


def test_duplicates_are_reported_but_do_not_fail(caplog):
    """Duplicate rows are logged but allowed, as in the notebook."""
    caplog.set_level(logging.INFO, logger="src.validate")
    df = pd.concat([make_clean(), make_clean().head(1)], ignore_index=True)
    assert run_validate(df) is True
    assert "Duplicate rows: 1" in caplog.text


def test_missing_predictors_are_reported_but_do_not_fail(caplog):
    """Missing predictors are logged per column but allowed; training imputes them."""
    caplog.set_level(logging.INFO, logger="src.validate")
    df = make_clean()
    df.loc[0, "bmi"] = None
    df.loc[1, "sex"] = None
    assert run_validate(df) is True
    assert "'bmi': 1" in caplog.text
    assert "'sex': 1" in caplog.text


def test_extra_columns_are_allowed():
    """Columns beyond the required ones are allowed."""
    assert run_validate(make_clean().assign(extra="a")) is True


@pytest.mark.parametrize("expected_rows", [None, 1338])
def test_input_is_not_modified(expected_rows):
    """Validation never changes the data, whether it passes or fails."""
    df = make_clean()
    original = df.copy()
    try:
        run_validate(df, expected_rows=expected_rows)
    except ValueError:
        pass
    pdt.assert_frame_equal(df, original)


def write_project(tmp_path, processed: pd.DataFrame | None, expected_rows: int = 3):
    """Write ``processed`` (if given) and a validation config; return the config path."""
    if processed is not None:
        (tmp_path / "data" / "processed").mkdir(parents=True)
        processed.to_csv(tmp_path / "data" / "processed" / "processed.csv", index=False)
    cfg = {
        "paths": {"processed_data": "data/processed/processed.csv"},
        "data": {"required_columns": REQUIRED, "target": TARGET, "numeric": NUMERIC},
        "validation": {"expected_rows": expected_rows},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    return config_path


def test_run_reads_config_and_validates_processed_csv(tmp_path):
    """run() validates the configured processed CSV."""
    config_path = write_project(tmp_path, make_clean())
    assert run(config_path, root=tmp_path) is True


def test_run_uses_expected_rows_from_config(tmp_path):
    """run() takes the expected row count from the config."""
    config_path = write_project(tmp_path, make_clean(), expected_rows=2)
    with pytest.raises(ValueError, match="Expected 2 rows, found 3"):
        run(config_path, root=tmp_path)


def test_run_does_not_change_the_processed_csv(tmp_path):
    """run() leaves the processed CSV unchanged."""
    config_path = write_project(tmp_path, make_clean())
    processed = tmp_path / "data" / "processed" / "processed.csv"
    before = processed.read_bytes()
    run(config_path, root=tmp_path)
    assert processed.read_bytes() == before


def test_main_cli_passes_on_valid_data(tmp_path):
    """The command line entry point finishes on valid data."""
    config_path = write_project(tmp_path, make_clean())
    main(["--config", str(config_path), "--root", str(tmp_path)])


def test_main_cli_exits_with_error_on_invalid_data(tmp_path, caplog):
    """Invalid data exits with code 1 and logs the failed rule."""
    config_path = write_project(tmp_path, make_clean().drop(columns="bmi"))
    with pytest.raises(SystemExit) as excinfo:
        main(["--config", str(config_path), "--root", str(tmp_path)])
    assert excinfo.value.code == 1
    assert "Missing required columns: ['bmi']" in caplog.text


def test_main_cli_exits_with_error_when_processed_csv_is_missing(tmp_path, caplog):
    """A missing processed CSV exits with code 1 and logs the path."""
    config_path = write_project(tmp_path, None)
    with pytest.raises(SystemExit) as excinfo:
        main(["--config", str(config_path), "--root", str(tmp_path)])
    assert excinfo.value.code == 1
    assert "processed.csv" in caplog.text


def test_repo_config_has_validation_settings():
    """The project config expects 1,338 rows and requires the target and numeric columns."""
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    data = cfg["data"]
    assert cfg["validation"]["expected_rows"] == 1338
    assert data["target"] in data["required_columns"]
    assert set(data["numeric"]).issubset(data["required_columns"])


# ---------- integration: validate -> train (the split) ----------

def test_validated_data_is_split_and_trained(
        messy_raw_frame, column_kwargs, validate_kwargs, split_kwargs):
    """Integration: validated data is split without overlap and the model predicts finite values."""
    cleaned = clean_data.clean_data(messy_raw_frame, **column_kwargs)
    assert validate_data(cleaned, **validate_kwargs)

    result = train.train_model(cleaned, **column_kwargs, **split_kwargs)

    splits = result.splits
    used = splits.train.index.append(splits.test.index)
    assert sorted(used.append(splits.reserved.index)) == list(cleaned.index)
    assert splits.development.index.intersection(splits.reserved.index).empty
    X = pd.DataFrame(result.final_preprocessor.transform(splits.reserved),
                     columns=result.feature_columns)
    assert np.isfinite(train.predict_linear(result.final_model, X)).all()


def test_missing_predictor_allowed_by_validation_is_imputed_in_training(
        raw_frame, column_kwargs, validate_kwargs, split_kwargs):
    """Integration: a missing predictor that passes validation is imputed by training."""
    raw_frame.loc[0:5, "bmi"] = np.nan
    assert validate_data(raw_frame, **validate_kwargs)

    result = train.train_model(raw_frame, **column_kwargs, **split_kwargs)

    assert np.isfinite(result.final_model.params).all()


def test_validate_run_then_train_run_saves_a_model(project):
    """Integration: clean, validate and train run in sequence from one config and save a model."""
    root = project.parent
    clean_data.run(project, root=root)
    assert run(project, root=root) is True

    train.run(project, root=root)

    assert (root / "models" / "model.joblib").exists()


# ---------- business rules: ranges and allowed categories ----------

RANGES = {"age": [18, 100], "bmi": [10, 70], "children": [0, 10], "charges": [0, None]}
ALLOWED = {"sex": ["female", "male"], "smoker": ["yes", "no"],
           "region": ["northeast", "northwest", "southeast", "southwest"]}


def test_values_inside_ranges_and_known_categories_pass():
    """Data within every bound and with only known levels passes."""
    assert validate_data(make_clean(), REQUIRED, TARGET, NUMERIC,
                         ranges=RANGES, allowed_values=ALLOWED) is True


@pytest.mark.parametrize("column, value, bounds", [
    ("age", 7, r"\[18, 100\]"), ("bmi", 250.0, r"\[10, 70\]"),
    ("children", -1, r"\[0, 10\]"), ("charges", -5.0, r"\[0, None\]"),
])
def test_value_outside_a_range_is_rejected(column, value, bounds):
    """A value below the minimum or above the maximum is named with its bounds."""
    df = make_clean()
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"Column '{column}' has 1 values outside {bounds}"):
        validate_data(df, REQUIRED, TARGET, NUMERIC, ranges=RANGES)


def test_unknown_category_is_rejected_and_named():
    """A level outside allowed_values is named in the error."""
    df = make_clean()
    df.loc[1, "region"] = "atlantis"
    with pytest.raises(ValueError, match=r"Column 'region' has values not in .*\['atlantis'\]"):
        validate_data(df, REQUIRED, TARGET, NUMERIC, allowed_values=ALLOWED)


def test_missing_values_are_not_business_rule_failures():
    """Missing predictors are left for imputation, not counted as out of range."""
    df = make_clean()
    df.loc[0, "bmi"] = None
    df.loc[1, "sex"] = None
    assert validate_data(df, REQUIRED, TARGET, NUMERIC, ranges=RANGES, allowed_values=ALLOWED)


def test_open_range_on_both_sides_accepts_everything():
    """A [null, null] range checks nothing instead of crashing."""
    assert range_errors(make_clean(), {"age": [None, None]}) == []


@pytest.mark.parametrize("bounds, message", [
    ([18], r"must be \[min, max\]"), ("18-100", r"must be \[min, max\]"), ([100, 18], "min 100 > max 18"),
])
def test_malformed_range_rule_is_rejected(bounds, message):
    """A range that is not a [min, max] pair, or has min > max, is a config error."""
    with pytest.raises(ValueError, match=message):
        range_errors(make_clean(), {"age": bounds})


def test_validation_rules_reads_the_config_with_defaults():
    """Missing rule sections give None, so only configured rules are checked."""
    assert validation_rules({}) == {"expected_rows": None, "ranges": None, "allowed_values": None}
    rules = validation_rules({"validation": {"expected_rows": 3, "ranges": RANGES}})
    assert rules == {"expected_rows": 3, "ranges": RANGES, "allowed_values": None}


def test_repo_config_business_rules_accept_the_real_value_ranges():
    """The project's rules accept values at the edges of the Kaggle data (age 18-64, bmi 15.96-53.13)."""
    rules = validation_rules(yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()))
    edges = make_clean()
    edges["age"] = [18, 64, 40]
    edges["bmi"] = [15.96, 53.13, 30.0]
    edges["children"] = [0, 5, 2]
    edges["region"] = ["northeast", "northwest", "southwest"]
    assert validate_data(edges, REQUIRED, TARGET, NUMERIC,
                         ranges=rules["ranges"], allowed_values=rules["allowed_values"])
    assert rules["allowed_values"]["smoker"] == ["yes", "no"]


def test_rules_for_absent_or_non_numeric_columns_are_left_to_the_schema_checks():
    """Range and category rules skip columns the schema checks already report."""
    df = make_clean().drop(columns="region").astype({"age": "object"})
    assert range_errors(df, {"age": [18, 100], "policy_id": [0, 10]}) == []
    assert category_errors(df, {"region": ["northeast"]}) == []
