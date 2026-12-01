"""Inference parity with the notebook and saved-artifact CLI integration."""
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import yaml

from src.features import build_feature_recipe, transform_features
from src.infer import infer, main


def fitted_medians(bundle):
    """Return the medians the bundle's preprocessor learned during training."""
    return bundle["preprocessor"].named_transformers_["features"].named_steps["impute"].statistics_


@pytest.fixture
def bundle():
    """Return a small saved-style bundle: OLS on age and sex with its fitted preprocessor."""
    train = pd.DataFrame({"age": [20., 30., 40., 50.], "sex": ["f", "m", "f", "m"]})
    preprocessor = build_feature_recipe(["age", "sex"], ["sex"], ["age", "sex_m"]).fit(train)
    features = transform_features(preprocessor, train, ["age", "sex_m"])
    y = 10 * features.age + 50 * features.sex_m + 100
    model = sm.OLS(y, sm.add_constant(features, has_constant="add")).fit()
    model.remove_data()
    return dict(model=model, preprocessor=preprocessor, predictors=["age", "sex"],
                categorical=["sex"], feature_columns=["age", "sex_m"], target="charges")


def test_notebook_parity_cleaning_and_saved_imputation(bundle):
    """infer() cleans, encodes and imputes like the notebook without refitting or changing input."""
    frame = pd.DataFrame({"sex": [" M ", "f", "new", None],
                          "age": ["25", "bad", 45., np.nan],
                          "id": [1, 2, 3, 4]}, index=[7, 2, 2, 9])
    original = frame.copy(deep=True)
    statistics = fitted_medians(bundle).copy()
    expected_X = pd.DataFrame({"age": [25., 35., 45., 35.], "sex_m": [1., 0., 0., 0.]})
    expected = bundle["model"].predict(sm.add_constant(expected_X, has_constant="add"))
    result = infer(bundle, frame)
    np.testing.assert_allclose(result.prediction, expected)
    assert result.index.tolist() == frame.index.tolist()
    assert list(result) == ["prediction"]
    pd.testing.assert_frame_equal(frame, original)
    np.testing.assert_array_equal(fitted_medians(bundle), statistics)


def test_bundle_without_a_preprocessor_must_be_retrained(bundle):
    """An old-format bundle without a fitted preprocessor is rejected with the fix."""
    del bundle["preprocessor"]
    with pytest.raises(ValueError, match="retrain it with: python -m src.train"):
        infer(bundle, pd.DataFrame({"age": [25.], "sex": ["m"]}))


def test_single_row_and_unused_target(bundle):
    """One row predicts correctly, and a target column in the input is ignored."""
    result = infer(bundle, pd.DataFrame({"age": [25.], "sex": ["m"], "charges": [np.nan]}))
    assert result.prediction.iloc[0] == pytest.approx(400.)


@pytest.mark.parametrize("frame,message", [
    (pd.DataFrame({"age": [25.]}), "Missing required predictors"),
    (pd.DataFrame(columns=["age", "sex"]), "empty dataset"),
])
def test_invalid_input(bundle, frame, message):
    """Missing predictors or an empty frame raise a clear ValueError."""
    with pytest.raises(ValueError, match=message):
        infer(bundle, frame)


def test_nonfinite_model_output_rejected(bundle, monkeypatch):
    """Infinite predictions are rejected instead of being written out."""
    monkeypatch.setattr(bundle["model"], "predict", lambda X: np.full(len(X), np.inf))
    with pytest.raises(ValueError, match="finite prediction"):
        infer(bundle, pd.DataFrame({"age": [25.], "sex": ["m"]}))


@pytest.fixture
def files(tmp_path, bundle):
    """Write the bundle, a new-records CSV and a config to disk; return their paths."""
    model = tmp_path / "model.joblib"
    joblib.dump(bundle, model)
    data = tmp_path / "new.csv"
    pd.DataFrame({"age": [25., 35.], "sex": ["m", "f"]}).to_csv(data, index=False)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"paths": {"model": "model.joblib", "predictions": "output/predictions.csv"}}))
    return model, data, config


def test_cli_config_defaults_and_roundtrip(files, tmp_path):
    """The CLI writes predictions to the configured folder and leaves its inputs unchanged."""
    model, data, config = files
    original_model = model.read_bytes()
    original_data = data.read_bytes()
    result = main(["--config", str(config), "--root", str(tmp_path), "--data", str(data)])
    saved = pd.read_csv(tmp_path / "output" / "predictions.csv")
    pd.testing.assert_frame_equal(saved, result)
    np.testing.assert_allclose(saved.prediction, [400., 450.])
    assert model.read_bytes() == original_model
    assert data.read_bytes() == original_data


def test_module_entrypoint_with_overrides(files, tmp_path):
    """python -m src.infer honours --model and --output overrides."""
    model, data, config = files
    output = tmp_path / "nested" / "results.csv"
    completed = subprocess.run(
        [sys.executable, "-m", "src.infer", "--config", str(config),
         "--data", str(data), "--model", str(model), "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )
    assert "Wrote 2 predictions" in completed.stderr
    np.testing.assert_allclose(pd.read_csv(output).prediction, [400., 450.])


@pytest.mark.parametrize("protected", [0, 1, 2])
def test_cli_does_not_overwrite_inputs(files, protected, caplog):
    """The CLI refuses an --output that would overwrite the model, data or config."""
    model, data, config = files
    path = files[protected]
    before = path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config), "--data", str(data),
              "--model", str(model), "--output", str(path)])
    assert exc.value.code == 1
    assert "must not overwrite" in caplog.text
    assert path.read_bytes() == before


def test_cli_requires_explicit_data():
    """The CLI exits with a usage error when --data is missing."""
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_single_prediction_meets_the_one_second_response_limit(bundle):
    """README limit: one prediction in under 1 second (measured: about 7 ms on a laptop)."""
    import time

    row = pd.DataFrame({"age": [25.], "sex": ["m"]})
    infer(bundle, row)  # warm-up, as a running service would be
    durations = []
    for _ in range(20):
        start = time.perf_counter()
        infer(bundle, row)
        durations.append(time.perf_counter() - start)
    assert sorted(durations)[len(durations) // 2] < 1.0
