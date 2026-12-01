"""Tests for src/logging.py and for how every module shares its configuration."""
import ast
import logging
from pathlib import Path

import pytest

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.logging import LOG_FILE_MODE, logging_settings, reset_logging, setup_logging

SRC = Path(__file__).resolve().parent.parent / "src"
HANDLER_CALLS = {"basicConfig", "addHandler", "FileHandler", "StreamHandler", "dictConfig", "fileConfig"}


def owned_handlers() -> list[logging.Handler]:
    """Return the root handlers that setup_logging installed."""
    return [h for h in logging.getLogger().handlers if getattr(h, "_pipeline_handler", False)]


def flush_logs() -> None:
    """Flush every root handler so file contents can be read back."""
    for handler in logging.getLogger().handlers:
        handler.flush()


def test_defaults_are_info_on_the_console_only():
    """Without a logging section: INFO level, one console handler, no file."""
    assert setup_logging({}) == logging.INFO
    assert logging.getLogger().level == logging.INFO
    assert [type(h) for h in owned_handlers()] == [logging.StreamHandler]


def test_level_output_path_and_format_come_from_the_config(tmp_path):
    """logging.level, log_file and format all take effect."""
    cfg = {"logging": {"level": "debug", "log_file": "logs/run.log", "format": "%(levelname)s|%(message)s"}}
    assert setup_logging(cfg, root=tmp_path) == logging.DEBUG
    logging.getLogger("src.test").debug("hello file")
    flush_logs()
    assert (tmp_path / "logs" / "run.log").read_text(encoding="utf-8") == "DEBUG|hello file\n"


def test_log_file_is_opened_in_append_mode_so_runs_accumulate(tmp_path):
    """A second run adds to the log file instead of erasing the first run's messages."""
    log_file = tmp_path / "pipeline.log"
    log_file.write_text("earlier run\n", encoding="utf-8")
    cfg = {"logging": {"log_file": "pipeline.log", "format": "%(message)s"}}
    for run in ("first run", "second run"):
        setup_logging(cfg, root=tmp_path)
        logging.getLogger("src.main").info(run)
    flush_logs()
    assert LOG_FILE_MODE == "a"
    assert [h.mode for h in owned_handlers() if isinstance(h, logging.FileHandler)] == ["a"]
    assert log_file.read_text(encoding="utf-8").splitlines() == ["earlier run", "first run", "second run"]


def test_calling_setup_twice_never_duplicates_messages(tmp_path):
    """Reconfiguring replaces the pipeline's handlers, so each message is written once."""
    cfg = {"logging": {"log_file": "pipeline.log", "format": "%(message)s"}}
    setup_logging(cfg, root=tmp_path)
    setup_logging(cfg, root=tmp_path)
    logging.getLogger("src.train").info("once")
    flush_logs()
    assert len(owned_handlers()) == 2
    assert (tmp_path / "pipeline.log").read_text(encoding="utf-8") == "once\n"


def test_handlers_from_elsewhere_are_kept():
    """Handlers the pipeline did not install (e.g. pytest's capture) survive setup and reset."""
    foreign = logging.NullHandler()
    logging.getLogger().addHandler(foreign)
    try:
        setup_logging({})
        reset_logging()
        assert foreign in logging.getLogger().handlers
        assert owned_handlers() == []
    finally:
        logging.getLogger().removeHandler(foreign)


@pytest.mark.parametrize("settings, message", [
    ({"level": "LOUD"}, "logging.level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL"),
    ({"format": ""}, "logging.format must be a non-empty string"),
    ({"format": 42}, "logging.format must be a non-empty string"),
])
def test_invalid_logging_settings_are_rejected(settings, message):
    """A bad level or format is a clear config error, raised before any handler changes."""
    with pytest.raises(ValueError, match=message):
        setup_logging({"logging": settings})


def test_project_config_logs_to_an_ignored_file_in_append_mode():
    """config.yaml sets a valid level and format and a log file in the git-ignored logs/ folder."""
    settings = logging_settings(load_config(DEFAULT_CONFIG_PATH), DEFAULT_CONFIG_PATH.parent)
    assert settings["level"] == logging.INFO
    assert settings["log_file"] == DEFAULT_CONFIG_PATH.parent / "logs" / "pipeline.log"
    assert "%(name)s" in settings["format"]
    assert "logs/**" in (DEFAULT_CONFIG_PATH.parent / ".gitignore").read_text(encoding="utf-8")


# ---------- every module shares the one configuration ----------

def logging_calls(path: Path) -> tuple[list[str], list[str]]:
    """List a module's getLogger arguments and any handler-configuring calls.

    Args:
        path: Python source file.

    Returns:
        ``(getLogger argument sources, handler-configuring call names)``.
    """
    get_logger_args, handler_calls = [], []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "getLogger":
                get_logger_args.append(ast.unparse(node.args[0]) if node.args else "")
            elif node.func.attr in HANDLER_CALLS:
                handler_calls.append(node.func.attr)
    return get_logger_args, handler_calls


@pytest.mark.parametrize("path", sorted(p for p in SRC.glob("*.py") if p.name != "logging.py"),
                         ids=lambda p: p.name)
def test_modules_get_their_logger_by_name_and_never_configure_logging(path):
    """Modules call getLogger(__name__) only; handlers and levels are set by src/logging.py alone."""
    get_logger_args, handler_calls = logging_calls(path)
    assert set(get_logger_args) <= {"__name__"}
    assert handler_calls == []


def uses_module_logger(path: Path) -> bool:
    """Tell whether any function uses a ``logger`` it did not receive as a parameter.

    Args:
        path: Python source file.

    Returns:
        ``True`` if some function refers to a module-level ``logger``.
    """
    for func in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(func, ast.FunctionDef):
            continue
        params = {arg.arg for arg in func.args.args + func.args.kwonlyargs}
        used = any(isinstance(n, ast.Name) and n.id == "logger" for n in ast.walk(func))
        if used and "logger" not in params:
            return True
    return False


def test_every_module_that_logs_has_a_module_logger():
    """A module whose functions log through `logger` defines it with getLogger(__name__).

    utils.exit_on_error is the exception by design: it logs through the
    calling stage's logger, passed in as a parameter, so messages keep the
    stage's name.
    """
    for path in SRC.glob("*.py"):
        if uses_module_logger(path):
            assert "logger = logging.getLogger(__name__)" in path.read_text(encoding="utf-8"), path.name


def test_module_loggers_write_to_the_configured_file(tmp_path):
    """A message from a module logger such as src.train lands in the configured log file."""
    import src.train

    setup_logging({"logging": {"log_file": "pipeline.log"}}, root=tmp_path)
    src.train.logger.info("trained")
    flush_logs()
    assert "INFO src.train: trained" in (tmp_path / "pipeline.log").read_text(encoding="utf-8")


def test_src_logging_does_not_shadow_the_standard_library():
    """Inside the package, `import logging` still resolves to the standard library."""
    import src.main
    import src.logging as pipeline_logging

    assert src.main.logging is logging
    assert Path(logging.__file__).parent.name == "logging"
    assert pipeline_logging.logging is logging


@pytest.mark.parametrize("path", sorted(SRC.glob("*.py")), ids=lambda p: p.name)
def test_pipeline_code_never_prints(path):
    """Output goes through logging (console and log file), never print()."""
    calls = [n.lineno for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"]
    assert calls == [], f"print() at lines {calls}"
