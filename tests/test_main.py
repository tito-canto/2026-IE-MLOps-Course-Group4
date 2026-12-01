"""Exercise the complete pipeline using temporary files."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.main import main


def _write_pipeline_inputs(tmp_path: Path, threshold: float) -> Path:
    """Write a small raw CSV and a config gated on mae; return the config path."""
    rows = 80
    frame = pd.DataFrame({
        'age': range(20, 20 + rows), 'sex': ['female', 'male'] * 40,
        'bmi': [20 + i % 13 for i in range(rows)], 'children': [i % 4 for i in range(rows)],
        'smoker': ['yes' if i % 3 == 0 else 'no' for i in range(rows)],
        # Period 5 keeps region independent of sex, children and smoker, so the
        # OLS design has full rank.
        'region': ['north' if i % 5 < 2 else 'south' for i in range(rows)],
        # Seeded noise: an exact or patterned line gives median regression degenerate residuals.
        'charges': 1000 + 50 * np.arange(rows) + np.random.default_rng(47).normal(0, 200, rows),
    })
    raw = tmp_path / 'raw.csv'
    frame.to_csv(raw, index=False)
    cfg = {'paths': {'raw_data': 'raw.csv', 'processed_data': 'out/clean.csv',
                     'model': 'out/model.joblib', 'predictions': 'out/predictions.csv'},
           'data': {'required_columns': list(frame.columns), 'target': 'charges',
                    'numeric': ['age', 'bmi', 'children'], 'categorical': ['sex', 'smoker', 'region']},
           'validation': {'expected_rows': rows}, 'variables': {'seed': 47},
           'split': {'reserved_size': 0.10, 'test_size': 0.25}, 'model': {'objective': 'absolute_error'},
           'baseline': {'group_by': ['smoker'], 'bands': {'age': [30, 40, 50], 'bmi': [18.5, 25, 30]}},
           'evaluation': {'metrics': ['mae']},
           'quality_gate': {'metric': 'mae', 'threshold': threshold}}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    return config


def test_main_runs_pipeline(tmp_path: Path, caplog):
    """A passing gate runs every stage and writes the clean data, model and predictions."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)
    with caplog.at_level('INFO'):
        main(['--root', str(tmp_path), '--config', str(config)])
    assert 'Quality gate passed' in caplog.text
    assert 'Similar-customers baseline on the same rows' in caplog.text
    assert (tmp_path / 'out/model.joblib').is_file()
    assert len(pd.read_csv(tmp_path / 'out/clean.csv')) == 80
    assert len(pd.read_csv(tmp_path / 'out/predictions.csv')) == 8


def test_main_stops_when_quality_gate_fails(tmp_path: Path, caplog):
    """A failing gate exits with code 1 and logs that the quality gate failed."""
    config = _write_pipeline_inputs(tmp_path, threshold=0.0)
    with pytest.raises(SystemExit) as exc:
        main(['--root', str(tmp_path), '--config', str(config)])
    assert exc.value.code == 1
    assert 'Quality gate failed' in caplog.text


def _edit_config(config: Path, edit) -> None:
    """Load ``config``, apply ``edit(cfg)`` in place and write it back."""
    cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    edit(cfg)
    config.write_text(yaml.safe_dump(cfg), encoding='utf-8')


def test_main_missing_input_stops(tmp_path: Path, caplog):
    """A missing raw file exits with code 1 and a clear message instead of a traceback."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)
    _edit_config(config, lambda cfg: cfg['paths'].update(raw_data='missing.csv'))
    with pytest.raises(SystemExit) as exc:
        main(['--root', str(tmp_path), '--config', str(config)])
    assert exc.value.code == 1
    assert 'Raw data file not found' in caplog.text


def test_main_refuses_to_overwrite_raw_data(tmp_path: Path, caplog):
    """An output path equal to the raw data stops the run before anything is written."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)
    _edit_config(config, lambda cfg: cfg['paths'].update(processed_data='raw.csv'))
    raw = tmp_path / 'raw.csv'
    before = raw.read_bytes()
    with pytest.raises(SystemExit):
        main(['--root', str(tmp_path), '--config', str(config)])
    assert raw.read_bytes() == before
    assert 'must not overwrite' in caplog.text


def test_main_lists_every_missing_setting(tmp_path: Path, caplog):
    """A config without required settings names all of them in one message."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)

    def drop_settings(cfg):
        """Remove the seed and the numeric column list."""
        del cfg['variables']['seed'], cfg['data']['numeric']

    _edit_config(config, drop_settings)
    with pytest.raises(SystemExit) as exc:
        main(['--root', str(tmp_path), '--config', str(config)])
    assert exc.value.code == 1
    assert "missing required settings: ['data.numeric', 'variables.seed']" in caplog.text


def test_main_warns_when_training_does_not_optimise_the_gate_metric(tmp_path: Path, caplog):
    """Training on squared error while the gate judges MAE is logged as a warning."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)
    _edit_config(config, lambda cfg: cfg['model'].update(objective='squared_error'))
    main(['--root', str(tmp_path), '--config', str(config)])
    assert "Training minimises 'squared_error' but the quality gate judges 'mae'" in caplog.text


def test_main_configures_logging_from_config_and_appends_each_run(tmp_path: Path):
    """main.py applies config.yaml's logging; two runs append to one file with every module's messages."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)
    _edit_config(config, lambda cfg: cfg.update(logging={'level': 'INFO', 'log_file': 'logs/pipeline.log'}))
    for _ in range(2):
        main(['--root', str(tmp_path), '--config', str(config)])
    text = (tmp_path / 'logs' / 'pipeline.log').read_text(encoding='utf-8')
    assert text.count('INFO __main__: Quality gate passed') + text.count('INFO src.main: Quality gate passed') == 2
    for module in ('src.load_data', 'src.clean_data', 'src.validate', 'src.train'):
        assert f' {module}: ' in text, module


# ---------- quality gate: a model that fails it is never saved ----------

def test_failed_quality_gate_saves_no_model(tmp_path: Path, caplog):
    """When the gate fails, the run stops and no model file is written."""
    config = _write_pipeline_inputs(tmp_path, threshold=0.0)
    with pytest.raises(SystemExit) as exc:
        main(['--root', str(tmp_path), '--config', str(config)])
    assert exc.value.code == 1
    assert 'Quality gate failed' in caplog.text
    assert not (tmp_path / 'out' / 'model.joblib').exists()
    assert (tmp_path / 'out' / 'predictions.csv').exists()  # evaluation output is kept for diagnosis


def test_failed_quality_gate_keeps_the_previously_approved_model(tmp_path: Path):
    """A failing run leaves the model from the last passing run untouched."""
    config = _write_pipeline_inputs(tmp_path, threshold=1e9)
    main(['--root', str(tmp_path), '--config', str(config)])
    model = tmp_path / 'out' / 'model.joblib'
    approved = model.read_bytes()
    # A different seed gives a different model, so an overwrite would change the file.
    _edit_config(config, lambda cfg: (cfg['quality_gate'].update(threshold=0.0),
                                      cfg['variables'].update(seed=48)))
    with pytest.raises(SystemExit):
        main(['--root', str(tmp_path), '--config', str(config)])
    assert model.read_bytes() == approved
