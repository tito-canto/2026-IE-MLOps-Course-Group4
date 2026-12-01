"""Tests for src/config.py."""
import logging

import pytest

from src.config import load_config, setup_logging


@pytest.fixture
def bare_root_logger(monkeypatch):
    """Return a function that empties the root logger's handlers for one test.

    pytest attaches its capture handler after fixtures run, so the test calls
    the returned function itself. monkeypatch restores the handlers and level.
    """
    root = logging.getLogger()
    opened = []

    def clear():
        monkeypatch.setattr(root, "handlers", [])
        monkeypatch.setattr(root, "level", root.level)
        opened.append(root)
        return root

    yield clear
    for logger in opened:
        for handler in logger.handlers:
            handler.close()


def test_load_config_reads_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("paths:\n  model: models/model.joblib\n", encoding="utf-8")
    assert load_config(path) == {"paths": {"model": "models/model.joblib"}}


def test_load_config_empty_file_gives_empty_dict(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == {}


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_setup_logging_defaults_to_info_on_the_console(bare_root_logger):
    root = bare_root_logger()
    assert setup_logging({}) == logging.INFO
    assert root.level == logging.INFO
    assert [type(h) for h in root.handlers] == [logging.StreamHandler]


def test_setup_logging_writes_to_the_configured_file(bare_root_logger, tmp_path):
    root = bare_root_logger()
    cfg = {"logging": {"level": "debug", "log_file": "logs/pipeline.log"}}
    assert setup_logging(cfg, root=tmp_path) == logging.DEBUG
    logging.getLogger("src.test").debug("hello file")
    for handler in root.handlers:
        handler.flush()
    text = (tmp_path / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert "DEBUG src.test: hello file" in text


def test_setup_logging_keeps_existing_handlers_and_sets_level(bare_root_logger):
    root = bare_root_logger()
    existing = logging.NullHandler()
    root.handlers.append(existing)
    assert setup_logging({"logging": {"level": "WARNING", "log_file": "x.log"}}) == logging.WARNING
    assert root.handlers == [existing]
    assert root.level == logging.WARNING


def test_setup_logging_rejects_an_unknown_level():
    with pytest.raises(ValueError, match="logging.level must be one of"):
        setup_logging({"logging": {"level": "LOUD"}})
