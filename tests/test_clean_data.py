"""Tests for src/clean_data.py."""
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import yaml

from src import validate
from src.clean_data import clean_data, coerce_types, main, run

TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]


def make_raw() -> pd.DataFrame:
    """Return four messy raw rows: numbers as text, mixed-case categories, bad targets."""
    return pd.DataFrame(
        {
            "age": [19, "18", "abc", 33],
            "sex": [" Female", "MALE ", "male", None],
            "bmi": [27.9, "33.77", 33.0, None],
            "children": [0, 1, "3", 0],
            "smoker": ["Yes", " no", "NO", "no"],
            "region": ["SouthWest", "southeast ", "SOUTHEAST", "northwest"],
            "charges": [16884.92, "1725.55", None, "not a number"],
        }
    )


def run_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean ``df`` with this module's column roles."""
    return clean_data(df, TARGET, NUMERIC, CATEGORICAL)


def test_numeric_columns_are_coerced():
    """Numeric columns and the target become numeric dtypes, parsing numbers stored as text."""
    clean = run_clean(make_raw())
    for col in NUMERIC + [TARGET]:
        assert pd.api.types.is_numeric_dtype(clean[col]), col
    assert clean.loc[1, "age"] == 18
    assert clean.loc[1, "bmi"] == pytest.approx(33.77)


def test_unparseable_predictor_becomes_nan_but_row_is_kept():
    """An unparseable predictor becomes NaN, but its row stays because the target is valid."""
    df = make_raw()
    df.loc[2, "charges"] = 4449.46  # give the "abc" age row a valid target
    clean = run_clean(df)
    assert len(clean) == 3
    assert np.isnan(clean.loc[clean["charges"] == 4449.46, "age"]).all()


def test_categoricals_are_stripped_and_lowercased():
    """Category text is stripped of spaces and lower-cased."""
    clean = run_clean(make_raw())
    assert clean["sex"].tolist() == ["female", "male"]
    assert clean["smoker"].tolist() == ["yes", "no"]
    assert clean["region"].tolist() == ["southwest", "southeast"]


def test_missing_categorical_stays_missing():
    """Missing predictors stay missing; imputation happens later, on training data only."""
    df = make_raw()
    df["charges"] = [1.0, 2.0, 3.0, 4.0]
    clean = run_clean(df)
    assert pd.isna(clean.loc[3, "sex"])
    assert pd.isna(clean.loc[3, "bmi"])


def test_rows_with_missing_or_invalid_target_are_dropped():
    """Rows with a missing or unparseable target are dropped and the index is reset."""
    clean = run_clean(make_raw())
    assert len(clean) == 2
    assert clean[TARGET].notna().all()
    assert clean.index.tolist() == [0, 1]


def test_input_is_not_modified():
    """Cleaning returns a new frame and leaves the caller's data untouched."""
    df = make_raw()
    original = df.copy()
    run_clean(df)
    pdt.assert_frame_equal(df, original)


def test_cleaning_is_idempotent():
    """Cleaning already-clean data changes nothing, so reruns are safe."""
    once = run_clean(make_raw())
    twice = run_clean(once)
    pdt.assert_frame_equal(once, twice)


def test_duplicates_and_extra_columns_are_kept():
    """Duplicate rows and unknown columns are kept, as in the notebook."""
    df = pd.concat([make_raw().iloc[[0]]] * 2, ignore_index=True)
    df["extra"] = ["a", "b"]
    clean = run_clean(df)
    assert len(clean) == 2
    assert "extra" in clean.columns


def test_missing_required_column_raises():
    """A missing configured column raises a KeyError naming it."""
    with pytest.raises(KeyError, match="smoker"):
        run_clean(make_raw().drop(columns="smoker"))


def test_coerce_types_formats_columns_without_dropping_rows():
    """coerce_types formats columns but never drops rows or touches other columns."""
    raw = make_raw()
    coerced = coerce_types(raw, NUMERIC, CATEGORICAL)
    assert len(coerced) == len(raw)
    assert coerced["sex"].tolist()[:3] == ["female", "male", "male"]
    assert pd.isna(coerced.loc[2, "age"])
    assert coerced["charges"].tolist() == raw["charges"].tolist()


def test_coerce_types_lists_every_missing_column():
    """coerce_types names every missing column in one error."""
    with pytest.raises(KeyError, match=r"\['bmi', 'smoker'\]"):
        coerce_types(make_raw().drop(columns=["bmi", "smoker"]), NUMERIC, CATEGORICAL)


def write_project(tmp_path, raw: pd.DataFrame):
    """Write ``raw`` and a minimal config under ``tmp_path``; return the config path."""
    (tmp_path / "data" / "raw").mkdir(parents=True)
    raw.to_csv(tmp_path / "data" / "raw" / "insurance.csv", index=False)
    cfg = {
        "paths": {
            "raw_data": "data/raw/insurance.csv",
            "processed_data": "data/processed/processed.csv",
        },
        "data": {"target": TARGET, "numeric": NUMERIC, "categorical": CATEGORICAL},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    return config_path


def test_run_reads_config_and_writes_processed_csv(tmp_path):
    """run() cleans the configured raw CSV and writes the processed CSV."""
    config_path = write_project(tmp_path, make_raw())
    result = run(config_path, root=tmp_path)

    out = tmp_path / "data" / "processed" / "processed.csv"
    assert out.exists()
    written = pd.read_csv(out)
    assert len(written) == len(result) == 2
    assert written["sex"].tolist() == ["female", "male"]


def test_main_cli(tmp_path):
    """The command line entry point writes the processed CSV."""
    config_path = write_project(tmp_path, make_raw())
    main(["--config", str(config_path), "--root", str(tmp_path)])
    written = pd.read_csv(tmp_path / "data" / "processed" / "processed.csv")
    assert len(written) == 2


def test_repo_config_has_cleaning_settings():
    """The project config names the target and splits every feature into numeric or categorical."""
    from src.clean_data import DEFAULT_CONFIG_PATH

    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    data = cfg["data"]
    assert data["target"] == TARGET
    assert set(data["numeric"] + data["categorical"]) == set(data["feature"])


# ---------- integration: clean_data -> validate ----------

def test_cleaned_data_passes_validation(
        messy_raw_frame, column_kwargs, validate_kwargs, expected_clean_rows):
    """Integration: messy data cleaned by clean_data passes validate_data."""
    cleaned = clean_data(messy_raw_frame, **column_kwargs)
    assert validate.validate_data(
        cleaned, **validate_kwargs, expected_rows=expected_clean_rows) is True


def test_uncleaned_data_fails_validation(messy_raw_frame, validate_kwargs):
    """Integration: the same data without cleaning fails validation with every problem listed."""
    with pytest.raises(ValueError, match="must be numeric") as exc:
        validate.validate_data(messy_raw_frame, **validate_kwargs)
    assert "missing values" in str(exc.value)


def test_processed_csv_written_by_run_passes_validate_run(project):
    """Integration: the CSV written by clean_data.run passes validate.run."""
    run(project, root=project.parent)
    assert validate.run(project, root=project.parent) is True


def test_validate_run_fails_when_cleaning_drops_unexpected_rows(project):
    """Integration: validation catches a row count that differs from the config."""
    cfg = yaml.safe_load(project.read_text())
    cfg["validation"]["expected_rows"] += 1
    project.write_text(yaml.safe_dump(cfg))
    run(project, root=project.parent)

    with pytest.raises(ValueError, match="Expected"):
        validate.run(project, root=project.parent)


def test_run_rejects_an_empty_raw_file_with_load_data_message(tmp_path):
    """run() reads through load_data, so an empty raw file gets load_data's clear error."""
    config_path = write_project(tmp_path, make_raw())
    (tmp_path / "data" / "raw" / "insurance.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Raw data file is empty"):
        run(config_path, root=tmp_path)


def test_run_checks_configured_required_columns(tmp_path):
    """run() enforces data.required_columns through load_data."""
    config_path = write_project(tmp_path, make_raw())
    cfg = yaml.safe_load(config_path.read_text())
    cfg["data"]["required_columns"] = ["age", "policy_id"]
    config_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="policy_id"):
        run(config_path, root=tmp_path)


def test_main_cli_exits_cleanly_when_the_raw_file_is_missing(tmp_path, caplog):
    """A missing raw file ends with exit code 1 and a clear message, not a traceback."""
    config_path = write_project(tmp_path, make_raw())
    (tmp_path / "data" / "raw" / "insurance.csv").unlink()
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config_path), "--root", str(tmp_path)])
    assert exc.value.code == 1
    assert "Raw data file not found" in caplog.text
