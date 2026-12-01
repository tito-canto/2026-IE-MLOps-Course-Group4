"""Tests for src/utils.py."""
import logging

import joblib
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from src.infer import infer
from src.load_data import load_data
from src.train import save_model, train_model
from src.utils import (
    PREDICTIONS_FILE, check_output_paths, exit_on_error, load_model, predictions_path, run_command, write_csv,
)


# ---------- write_csv ----------

def test_write_csv_creates_missing_parent_folders(tmp_path):
    """write_csv creates missing parent folders."""
    path = tmp_path / "nested" / "deeper" / "out.csv"
    write_csv(pd.DataFrame({"value": [3]}), path)
    assert pd.read_csv(path).to_dict("list") == {"value": [3]}


def test_write_csv_does_not_write_the_index(tmp_path):
    """write_csv writes only the columns, not the DataFrame index."""
    path = tmp_path / "out.csv"
    write_csv(pd.DataFrame({"value": [1, 2]}, index=[10, 20]), path)
    assert path.read_text().splitlines() == ["value", "1", "2"]


def test_write_csv_overwrites_an_existing_file(tmp_path):
    """write_csv replaces an existing file's contents."""
    path = tmp_path / "out.csv"
    path.write_text("old,content\n1,2\n")
    write_csv(pd.DataFrame({"value": [5]}), path)
    assert pd.read_csv(path).to_dict("list") == {"value": [5]}


def test_write_csv_accepts_a_string_path(tmp_path):
    """A string path works as well as a Path."""
    path = tmp_path / "sub" / "out.csv"
    write_csv(pd.DataFrame({"value": [7]}), str(path))
    assert path.exists()


def test_write_csv_raises_when_parent_is_a_file(tmp_path):
    """A file where a folder is needed raises OSError."""
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("")
    with pytest.raises(OSError):
        write_csv(pd.DataFrame({"value": [1]}), blocker / "out.csv")


# ---------- load_model ----------

def test_load_model_returns_the_saved_object(tmp_path):
    """load_model returns exactly what was saved."""
    path = tmp_path / "bundle.joblib"
    joblib.dump({"model": "m", "feature_columns": ["age"]}, path)
    assert load_model(path) == {"model": "m", "feature_columns": ["age"]}


def test_load_model_missing_file_raises(tmp_path):
    """A missing model file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


# ---------- integration: utils -> load_data and utils -> infer ----------

def test_load_data_reads_write_csv_output_unchanged(tmp_path, raw_frame,
                                                    schema):
    """Integration: load_data reads back what write_csv wrote."""
    path = tmp_path / "data" / "raw" / "insurance.csv"
    write_csv(raw_frame, path)

    loaded = load_data(path, required_columns=schema["required_columns"])

    pdt.assert_frame_equal(loaded, raw_frame, check_dtype=False)


def test_load_data_rejects_empty_frame_from_write_csv(tmp_path, schema):
    """Integration: an empty frame written by write_csv is rejected by load_data."""
    path = tmp_path / "empty.csv"
    write_csv(pd.DataFrame(columns=schema["required_columns"]), path)
    with pytest.raises(ValueError, match="no rows"):
        load_data(path, required_columns=schema["required_columns"])


def test_load_model_bundle_feeds_infer(tmp_path, raw_frame, schema,
                                       column_kwargs, split_kwargs):
    """Integration: a bundle loaded by load_model predicts with infer on new rows."""
    result = train_model(raw_frame, **column_kwargs, **split_kwargs)
    path = tmp_path / "models" / "model.joblib"
    save_model(result, path, **column_kwargs)
    reserved = result.splits.reserved.drop(columns=schema["target"])

    predictions = infer(load_model(path), reserved)

    assert predictions.index.equals(reserved.index)
    assert np.isfinite(predictions["prediction"]).all()


# ---------- output paths ----------

def test_predictions_path_joins_root_folder_and_file_name(tmp_path):
    """predictions_path joins the root, configured folder and predictions.csv."""
    path = predictions_path(tmp_path, {"predictions": "data/inference"})
    assert path == tmp_path / "data" / "inference" / PREDICTIONS_FILE


def test_predictions_path_requires_the_config_entry(tmp_path):
    """A config without paths.predictions raises a KeyError naming it."""
    with pytest.raises(KeyError, match="predictions"):
        predictions_path(tmp_path, {})


def test_check_output_paths_accepts_distinct_paths(tmp_path):
    """Distinct outputs that are not inputs pass the check."""
    check_output_paths([tmp_path / "a.csv", tmp_path / "b.csv"], [tmp_path / "raw.csv"])


def test_check_output_paths_rejects_duplicated_outputs(tmp_path):
    """Two outputs resolving to the same file are rejected and named."""
    same = tmp_path / "out.csv"
    with pytest.raises(ValueError, match=r"duplicated outputs: \['.*out\.csv'\]"):
        check_output_paths([same, tmp_path / "sub" / ".." / "out.csv"], [])


def test_check_output_paths_rejects_overwriting_an_input(tmp_path):
    """An output that is also an input is rejected and named."""
    raw = tmp_path / "raw.csv"
    with pytest.raises(ValueError, match=r"outputs that are inputs: \['.*raw\.csv'\]"):
        check_output_paths([raw], [raw, tmp_path / "config.yaml"])


# ---------- exit_on_error ----------

def test_exit_on_error_returns_the_action_result():
    """A successful action's return value is passed through."""
    assert exit_on_error(lambda: 42, logging.getLogger("test")) == 42


@pytest.mark.parametrize("error", [FileNotFoundError("no file"), ValueError("bad data"), KeyError("col")])
def test_exit_on_error_turns_pipeline_errors_into_exit_code_1(error, caplog):
    """File, data and config errors are logged and end with exit code 1, chaining the cause."""
    def fail():
        """Raise the parametrised pipeline error."""
        raise error

    with pytest.raises(SystemExit) as exc:
        exit_on_error(fail, logging.getLogger("test"))
    assert exc.value.code == 1
    assert exc.value.__cause__ is error
    assert "Stopped:" in caplog.text


def test_exit_on_error_lets_programming_errors_keep_their_traceback():
    """A bug such as a TypeError is not hidden behind a clean exit."""
    def broken():
        """Raise an error that signals a bug, not bad input."""
        raise TypeError("bug")

    with pytest.raises(TypeError, match="bug"):
        exit_on_error(broken, logging.getLogger("test"))


# ---------- run_command ----------

def test_run_command_applies_the_config_logging_level_and_returns_the_result(tmp_path, monkeypatch):
    """The config's logging.level is applied before the action runs."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", root.level)
    config = tmp_path / "config.yaml"
    config.write_text("logging:\n  level: WARNING\n", encoding="utf-8")
    assert run_command(lambda: logging.getLogger().level, config, tmp_path, logging.getLogger("t")) == logging.WARNING


def test_run_command_exits_cleanly_when_the_config_is_missing(tmp_path, caplog):
    """A missing config file ends with exit code 1, and the action never runs."""
    calls = []
    with pytest.raises(SystemExit) as exc:
        run_command(lambda: calls.append(1), tmp_path / "missing.yaml", tmp_path, logging.getLogger("t"))
    assert exc.value.code == 1
    assert calls == []
    assert "missing.yaml" in caplog.text
