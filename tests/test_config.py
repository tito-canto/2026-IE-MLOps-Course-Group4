"""Tests for src/config.py."""
import logging

import pytest

from src.config import DEFAULT_CONFIG_PATH, load_config, require_settings, setup_logging


@pytest.fixture
def bare_root_logger(monkeypatch):
    """Return a function that empties the root logger's handlers for one test.

    pytest attaches its capture handler after fixtures run, so the test calls
    the returned function itself. monkeypatch restores the handlers and level.
    """
    root = logging.getLogger()
    opened = []

    def clear():
        """Empty the root logger's handlers until the test ends; return the root logger."""
        monkeypatch.setattr(root, "handlers", [])
        monkeypatch.setattr(root, "level", root.level)
        opened.append(root)
        return root

    yield clear
    for logger in opened:
        for handler in logger.handlers:
            handler.close()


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


def test_setup_logging_defaults_to_info_on_the_console(bare_root_logger):
    """Without a logging section, logs go to the console at INFO."""
    root = bare_root_logger()
    assert setup_logging({}) == logging.INFO
    assert root.level == logging.INFO
    assert [type(h) for h in root.handlers] == [logging.StreamHandler]


def test_setup_logging_writes_to_the_configured_file(bare_root_logger, tmp_path):
    """logging.level and logging.log_file set the level and add a file handler."""
    root = bare_root_logger()
    cfg = {"logging": {"level": "debug", "log_file": "logs/pipeline.log"}}
    assert setup_logging(cfg, root=tmp_path) == logging.DEBUG
    logging.getLogger("src.test").debug("hello file")
    for handler in root.handlers:
        handler.flush()
    text = (tmp_path / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert "DEBUG src.test: hello file" in text


def test_setup_logging_keeps_existing_handlers_and_sets_level(bare_root_logger):
    """Existing handlers are kept (no duplicates, no file opened); only the level changes."""
    root = bare_root_logger()
    existing = logging.NullHandler()
    root.handlers.append(existing)
    assert setup_logging({"logging": {"level": "WARNING", "log_file": "x.log"}}) == logging.WARNING
    assert root.handlers == [existing]
    assert root.level == logging.WARNING


def test_setup_logging_rejects_an_unknown_level():
    """An unknown level name raises a ValueError listing the valid names."""
    with pytest.raises(ValueError, match="logging.level must be one of"):
        setup_logging({"logging": {"level": "LOUD"}})


def test_require_settings_passes_when_every_setting_is_present():
    """Present nested settings, including falsy values like 0 or [], pass."""
    cfg = {"paths": {"model": "m.joblib"}, "variables": {"seed": 0}, "data": {"numeric": []}}
    require_settings(cfg, ["paths.model", "variables.seed", "data.numeric"])


def test_require_settings_lists_every_missing_or_null_setting():
    """Missing sections, missing keys and null values are all reported together."""
    cfg = {"paths": {"model": None}, "data": "not a section"}
    with pytest.raises(ValueError, match=r"\['paths.model', 'data.target', 'variables.seed'\]"):
        require_settings(cfg, ["paths.model", "data.target", "variables.seed"])


def test_project_config_logs_to_an_ignored_file_at_a_valid_level():
    """config.yaml sets a standard level and a log file inside the git-ignored logs/ folder."""
    settings = load_config(DEFAULT_CONFIG_PATH)["logging"]
    assert isinstance(logging.getLevelName(settings["level"]), int)
    assert settings["log_file"].startswith("logs/")
    assert "logs/**" in (DEFAULT_CONFIG_PATH.parent / ".gitignore").read_text(encoding="utf-8")


def test_project_config_does_not_use_the_protected_sex_field():
    """sex is a protected characteristic the case decided not to use (README, "Personal data")."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    used = [*cfg["data"]["required_columns"], *cfg["data"]["feature"], *cfg["data"]["categorical"],
            *cfg["validation"].get("allowed_values", {})]
    assert "sex" not in used
