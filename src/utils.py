"""Shared helpers: pipeline output files and command line error handling."""
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, TypeVar

import joblib
import pandas as pd

from src.config import load_config, setup_logging

PREDICTIONS_FILE = "predictions.csv"
# Errors a user can fix (bad file, bad data, bad config); anything else is a bug and keeps its traceback.
PIPELINE_ERRORS = (OSError, ValueError, KeyError)
T = TypeVar("T")


def exit_on_error(action: Callable[[], T], logger: logging.Logger) -> T:
    """Run a command line action, turning expected pipeline errors into a clean exit.

    Every ``python -m src.<module>`` entry point uses this, so a missing file,
    invalid data or bad config always ends the same way: one logged message
    and exit code 1, never a raw traceback.

    Args:
        action: Zero-argument callable doing the work, e.g. ``lambda: run(path)``.
        logger: Logger of the calling module, so the message names the stage.

    Returns:
        Whatever ``action`` returns.

    Raises:
        SystemExit: With code 1 if ``action`` raises one of ``PIPELINE_ERRORS``;
            the original error is chained as the cause.
    """
    try:
        return action()
    except PIPELINE_ERRORS as exc:
        logger.error("Stopped: %s", exc)
        raise SystemExit(1) from exc


def run_command(action: Callable[[], T], config_path: Path, root: Path, logger: logging.Logger) -> T:
    """Run a command line stage: configure logging from the config, then run the action.

    Every ``python -m src.<module>`` entry point goes through this, so all
    stages log with the same level, format and file (``logging`` section of
    the config) and stop the same way on errors (see :func:`exit_on_error`).

    Args:
        action: Zero-argument callable doing the work, e.g. ``lambda: run(path)``.
        config_path: YAML settings file whose ``logging`` section is applied.
        root: Folder that a relative ``logging.log_file`` resolves against.
        logger: Logger of the calling module.

    Returns:
        Whatever ``action`` returns.

    Raises:
        SystemExit: With code 1 if the config cannot be read or ``action``
            raises one of ``PIPELINE_ERRORS``.
    """
    def configured() -> T:
        """Apply the config's logging settings, then run the action.

        Returns:
            Whatever ``action`` returns.
        """
        setup_logging(load_config(Path(config_path)), root)
        return action()

    return exit_on_error(configured, logger)


def predictions_path(root: Path, paths: Mapping[str, Any]) -> Path:
    """Return where batch predictions are written for a configured project.

    Args:
        root: Folder that the relative paths in the config resolve against.
        paths: The ``paths`` section of the config; ``predictions`` names the
            output folder.

    Returns:
        ``root / paths["predictions"] / "predictions.csv"``.

    Raises:
        KeyError: If ``paths`` has no ``predictions`` entry.
    """
    if "predictions" not in paths:
        raise KeyError("Config 'paths' section needs a 'predictions' folder")
    return Path(root) / paths["predictions"] / PREDICTIONS_FILE


def check_output_paths(outputs: Iterable[Path], inputs: Iterable[Path]) -> None:
    """Stop a run before it overwrites one of its own inputs or outputs.

    Paths are compared after resolving, so ``data/../data/x.csv`` and
    ``data/x.csv`` count as the same file.

    Args:
        outputs: Files the run is about to write.
        inputs: Files the run reads and must never overwrite (data, model,
            configuration).

    Returns:
        None when every output is distinct and no output is an input.

    Raises:
        ValueError: Naming the outputs that collide with each other or with an input.
    """
    resolved = [Path(path).resolve() for path in outputs]
    protected = {Path(path).resolve() for path in inputs}
    duplicates = sorted({str(path) for path in resolved if resolved.count(path) > 1})
    overwrites = sorted({str(path) for path in resolved if path in protected})
    if duplicates or overwrites:
        raise ValueError(
            "Output paths must be distinct and must not overwrite input data, model or "
            f"configuration; duplicated outputs: {duplicates}, outputs that are inputs: {overwrites}"
        )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV without its index, creating missing parent folders.

    Pipeline outputs (processed data, predictions) go to folders that may not
    exist on a fresh clone, so the folder is created first.

    Args:
        frame: Data to write.
        path: Destination CSV file; an existing file is overwritten.

    Returns:
        None. The file is written to ``path``.

    Raises:
        OSError: If the folder cannot be created or the file cannot be written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def load_model(path: Path):
    """Load a saved model bundle written by :func:`src.train.save_model`.

    joblib files can run code when loaded, so only load files this team produced.

    Args:
        path: Location of the trusted ``.joblib`` file.

    Returns:
        The saved object, normally the bundle dictionary with ``model``,
        ``preprocessor``, ``predictors``, ``categorical``, ``feature_columns``
        and ``target``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    return joblib.load(path)
