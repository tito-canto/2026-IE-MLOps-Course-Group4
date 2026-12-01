"""Tests for src/config.py."""
import pytest

from src.config import DEFAULT_CONFIG_PATH, load_config, require_settings


def test_load_config_reads_yaml(tmp_path):
    """load_config parses the YAML file into a dictionary."""
    path = tmp_path / "config.yaml"
    path.write_text("paths:\n  model: models/model.joblib\n", encoding="utf-8")
    assert load_config(path) == {"paths": {"model": "models/model.joblib"}}


def test_load_config_empty_file_gives_empty_dict(tmp_path):
    """An empty config file gives an empty dictionary, not None."""
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == {}


def test_load_config_missing_file_raises(tmp_path):
    """A missing config file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_require_settings_passes_when_every_setting_is_present():
    """Present nested settings, including falsy values like 0 or [], pass."""
    cfg = {"paths": {"model": "m.joblib"}, "variables": {"seed": 0}, "data": {"numeric": []}}
    require_settings(cfg, ["paths.model", "variables.seed", "data.numeric"])


def test_require_settings_lists_every_missing_or_null_setting():
    """Missing sections, missing keys and null values are all reported together."""
    cfg = {"paths": {"model": None}, "data": "not a section"}
    with pytest.raises(ValueError, match=r"\['paths.model', 'data.target', 'variables.seed'\]"):
        require_settings(cfg, ["paths.model", "data.target", "variables.seed"])


def test_project_config_does_not_use_the_protected_sex_field():
    """sex is a protected characteristic the case decided not to use (README, "Personal data")."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    used = [*cfg["data"]["required_columns"], *cfg["data"]["feature"], *cfg["data"]["categorical"],
            *cfg["validation"].get("allowed_values", {})]
    assert "sex" not in used
