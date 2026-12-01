"""Run the insurance training and held-out prediction workflow."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from src.baseline import BASELINE_SETTINGS, compare_to_baseline
from src.clean_data import clean_data
from src.config import COLUMN_SETTINGS, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, require_settings
from src.evaluate import enforce_quality_gate, metrics_from_config, scores
from src.infer import infer
from src.load_data import audit_data, load_data
from src.train import (
    TRAINING_SETTINGS, model_bundle, objective_mismatch, save_model, train_model, training_settings,
)
from src.logging import setup_logging
from src.utils import check_output_paths, exit_on_error, write_csv
from src.validate import validate_data, validation_rules

logger = logging.getLogger(__name__)


def run(config_path: Path, root: Path = PROJECT_ROOT, raw_path: Path | None = None) -> dict[str, float]:
    """Train on development data, score the reserved sample and apply the quality gate.

    The model is scored in memory and saved only if it passes the quality
    gate, so a model that is not good enough never reaches ``paths.model``.
    The similar-customers baseline is scored on the same reserved rows and
    logged next to the model, so every run shows whether the model beats it.

    Args:
        config_path: YAML settings file (paths, data, evaluation, quality_gate).
        root: Directory that relative configured paths resolve against.
        raw_path: Optional raw CSV overriding ``paths.raw_data``.

    Returns:
        Reserved-sample metrics, e.g. ``{"mae": 2100.0}``, when the gate passes
        and the model has been saved.

    Raises:
        ValueError: If a required setting is missing, paths collide, data is
            invalid, the gate is misconfigured, or the model fails the quality gate.
    """
    cfg = load_config(config_path)
    require_settings(cfg, [*COLUMN_SETTINGS, 'data.required_columns', *TRAINING_SETTINGS, *BASELINE_SETTINGS,
                           'paths.processed_data', 'paths.model', 'paths.predictions',
                           *([] if raw_path is not None else ['paths.raw_data'])])
    paths, data = cfg['paths'], cfg['data']
    source = raw_path if raw_path is not None else root / paths['raw_data']
    processed_path, model_path = root / paths['processed_data'], root / paths['model']
    output_path = root / paths['predictions']
    check_output_paths([processed_path, model_path, output_path], [source, config_path])

    mismatch = objective_mismatch(cfg)
    if mismatch:
        logger.warning(mismatch)
    raw = load_data(source, required_columns=data['required_columns'])
    audit_data(raw)
    clean = clean_data(raw, data['target'], data['numeric'], data['categorical'])
    validate_data(clean, data['required_columns'], data['target'], data['numeric'],
                  **validation_rules(cfg))
    write_csv(clean, processed_path)
    result = train_model(clean, data['target'], data['numeric'], data['categorical'],
                         **training_settings(cfg))
    columns = (data['target'], data['numeric'], data['categorical'])
    reserved = result.splits.reserved
    predictions = infer(model_bundle(result, *columns), reserved)
    metrics = scores(reserved[data['target']], predictions['prediction'], metrics_from_config(cfg))
    write_csv(predictions, output_path)
    logger.info('Reserved-sample metrics: %s', metrics)
    baseline = compare_to_baseline(result.splits.development, reserved, cfg)['similar_customers']
    logger.info('Similar-customers baseline on the same rows: %s', baseline)
    # The gate raises when the model is not good enough, so a failing model is never saved.
    logger.info('Quality gate passed: %s', enforce_quality_gate(metrics, cfg))
    save_model(result, model_path, *columns)
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    """Run the full training pipeline from the command line.

    Run: ``python -m src.main [--config config.yaml] [--root .] [--data raw.csv]``.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        None. Outputs are written to the configured paths.

    Raises:
        SystemExit: With code 1 if a file is missing, data is invalid or the
            model fails the quality gate.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--data', type=Path, help='Override the configured raw CSV path')
    args = parser.parse_args(argv)

    def configure_and_run() -> dict[str, float]:
        """Configure logging from config.yaml, then run every stage.

        Returns:
            Reserved-sample metrics from :func:`run`.
        """
        setup_logging(load_config(args.config), args.root)
        return run(args.config, args.root, args.data)

    exit_on_error(configure_and_run, logger)


if __name__ == '__main__':
    main()
