"""Tests for src/baseline.py, the similar-customers business baseline."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.baseline import compare_to_baseline, fit_baseline, group_keys, main, predict_baseline, run

BANDS = {"age": [30, 40, 50], "bmi": [18.5, 25, 30]}


def past_customers() -> pd.DataFrame:
    """Return six past customers in three groups with known mean charges."""
    return pd.DataFrame({
        "smoker": ["yes", "yes", "no", "no", "no", "no"],
        "age": [35, 39, 20, 29, 55, 60],
        "bmi": [31.0, 40.0, 22.0, 24.9, 26.0, 29.0],
        "charges": [30000.0, 34000.0, 2000.0, 4000.0, 11000.0, 13000.0],
    })


def test_bands_are_closed_on_the_left_so_edges_start_the_higher_band():
    """Age 30 and bmi 25.0 fall in the 30-39 and 25-30 bands, as in the README."""
    frame = pd.DataFrame({"smoker": ["no", "no"], "age": [29, 30], "bmi": [24.99, 25.0]})
    assert group_keys(frame, ["smoker"], BANDS) == [("no", 0, 1), ("no", 1, 2)]


def test_missing_banded_value_gets_its_own_band():
    """A missing bmi is band -1 rather than silently joining the top band."""
    frame = pd.DataFrame({"smoker": ["no"], "age": [40], "bmi": [np.nan]})
    assert group_keys(frame, ["smoker"], BANDS) == [("no", 2, -1)]


def test_band_edges_must_be_strictly_ascending():
    """Unsorted or repeated edges are a config error naming the column."""
    with pytest.raises(ValueError, match="baseline.bands.age must be strictly ascending"):
        group_keys(past_customers(), ["smoker"], {"age": [40, 30]})


def test_estimate_is_the_mean_of_similar_past_customers():
    """Each row gets the mean charges of past customers in its group."""
    baseline = fit_baseline(past_customers(), "charges", ["smoker"], BANDS)
    new = pd.DataFrame({"smoker": ["yes", "no", "no"], "age": [31, 25, 52], "bmi": [35.0, 20.0, 27.0]})
    np.testing.assert_allclose(predict_baseline(baseline, new), [32000.0, 3000.0, 12000.0])


def test_unseen_group_falls_back_to_the_overall_mean():
    """A group with no past customers is estimated with the overall development mean."""
    baseline = fit_baseline(past_customers(), "charges", ["smoker"], BANDS)
    new = pd.DataFrame({"smoker": ["yes"], "age": [70], "bmi": [17.0]})
    assert predict_baseline(baseline, new)[0] == pytest.approx(past_customers()["charges"].mean())


def test_baseline_needs_past_customers():
    """An empty development set raises instead of estimating from nothing."""
    with pytest.raises(ValueError, match="at least one past customer"):
        fit_baseline(past_customers().head(0), "charges", ["smoker"], BANDS)


def test_compare_to_baseline_scores_both_estimates_with_the_configured_metrics():
    """Both the similar-customers and overall-mean estimates get the configured metrics."""
    cfg = {"data": {"target": "charges"}, "baseline": {"group_by": ["smoker"], "bands": BANDS},
           "evaluation": {"metrics": ["mae", "underestimation_rate"]}}
    reserved = pd.DataFrame({"smoker": ["yes", "no"], "age": [31, 25], "bmi": [35.0, 20.0],
                             "charges": [33000.0, 2500.0]})
    result = compare_to_baseline(past_customers(), reserved, cfg)
    assert result["similar_customers"] == {"mae": pytest.approx(750.0), "underestimation_rate": 0.5}
    assert set(result["overall_mean"]) == {"mae", "underestimation_rate"}


def test_compare_to_baseline_requires_its_settings():
    """A config without the baseline section names the missing settings."""
    with pytest.raises(ValueError, match="baseline.group_by"):
        compare_to_baseline(past_customers(), past_customers(), {"data": {"target": "charges"}})


# ---------- integration: raw data -> clean -> split -> baseline ----------

def test_run_scores_the_baseline_on_the_reserved_sample(project):
    """run() cleans and splits like training, and similar customers beat the overall mean."""
    result = run(project, root=project.parent)
    assert result["similar_customers"]["mae"] < result["overall_mean"]["mae"]


def test_cli_exits_cleanly_without_a_baseline_section(project, caplog):
    """A config without the baseline section ends with exit code 1 and names the setting."""
    cfg = yaml.safe_load(project.read_text())
    del cfg["baseline"]
    project.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(project), "--root", str(project.parent)])
    assert exc.value.code == 1
    assert "baseline.group_by" in caplog.text
