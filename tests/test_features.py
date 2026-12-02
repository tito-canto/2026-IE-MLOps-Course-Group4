"""Tests for the notebook-compatible feature recipe."""
import joblib
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
from sklearn.exceptions import NotFittedError

from conftest import make_raw
from src.config import DEFAULT_CONFIG_PATH, load_config
from src.features import (
    build_feature_recipe, derived_columns, prepare_features, select_feature_columns,
    transform_features,
)
from src.infer import infer
from src.train import model_bundle, save_model, train_model
from src.utils import load_model


def test_recipe_matches_notebook_and_keeps_training_medians(tmp_path):
    """The recipe encodes like the notebook, imputes training medians and survives a save."""
    train = pd.DataFrame({'age': [20., 30., np.nan], 'sex': ['f', 'm', 'f']}, index=[5, 2, 8])
    held_out = pd.DataFrame({'age': [np.nan, 1000., 40.], 'sex': ['m', 'new', None]}, index=[4, 7, 9])
    before = train.copy(deep=True)
    columns = select_feature_columns(train, ['age', 'sex'], ['sex'])
    assert columns == ['age', 'sex_m']
    recipe = build_feature_recipe(['age', 'sex'], ['sex'], columns)
    with pytest.raises(NotFittedError):
        recipe.transform(held_out)
    np.testing.assert_allclose(recipe.fit_transform(train), [[20., 0.], [30., 1.], [25., 0.]])
    expected = [[25., 1.], [1000., 0.], [40., 0.]]
    np.testing.assert_allclose(recipe.transform(held_out), expected)
    pdt.assert_frame_equal(train, before)
    path = tmp_path / 'recipe.joblib'
    joblib.dump(recipe, path)
    np.testing.assert_allclose(joblib.load(path).transform(held_out), expected)


def test_encoding_keeps_index_and_original_data():
    """Encoding keeps the input index, ignores unseen levels and leaves the input unchanged."""
    data = pd.DataFrame({'age': [31., 40.], 'sex': ['f', 'new']}, index=[9, 3])
    original = data.copy(deep=True)
    result = prepare_features(data, ['age', 'sex'], ['sex'], ['age', 'sex_m'])
    pdt.assert_frame_equal(result, pd.DataFrame({'age': [31., 40.], 'sex_m': [0., 0.]}, index=[9, 3]))
    pdt.assert_frame_equal(data, original)


def test_recipe_rejects_missing_columns():
    """Fitting on data without a predictor raises an error naming the missing column."""
    recipe = build_feature_recipe(['age', 'sex'], ['sex'], ['age', 'sex_m'])
    with pytest.raises((KeyError, ValueError)) as exc:
        recipe.fit(pd.DataFrame({'age': [20.]}))
    # Recent scikit-learn names the missing column in the chained KeyError.
    assert 'sex' in str(exc.value) + str(exc.value.__cause__)


# ---------- derived features ----------

DERIVED = {"thresholds": {"bmi": 30}, "interactions": [["smoker_yes", "bmi"], ["smoker_yes", "bmi_ge_30"]]}


def test_derived_features_are_flags_and_products_of_the_encoded_columns():
    """A threshold is inclusive, and an interaction may use a threshold flag."""
    train = pd.DataFrame({"bmi": [29.9, 30.0, 40.0], "smoker": ["no", "yes", "yes"]})
    base = select_feature_columns(train, ["bmi", "smoker"], ["smoker"])
    columns = [*base, *derived_columns(base, DERIVED)]
    recipe = build_feature_recipe(["bmi", "smoker"], ["smoker"], base, DERIVED).fit(train)
    result = transform_features(recipe, train, columns)
    assert columns == ["bmi", "smoker_yes", "bmi_ge_30", "smoker_yes_x_bmi", "smoker_yes_x_bmi_ge_30"]
    assert result["bmi_ge_30"].tolist() == [0.0, 1.0, 1.0]
    assert result["smoker_yes_x_bmi"].tolist() == [0.0, 30.0, 40.0]
    assert result["smoker_yes_x_bmi_ge_30"].tolist() == [0.0, 1.0, 1.0]


def test_missing_value_is_imputed_before_it_is_compared_with_a_threshold():
    """A missing bmi takes the median (36 here) and counts as above 30, not silently below it."""
    train = pd.DataFrame({"bmi": [35.0, 36.0, 37.0]})
    recipe = build_feature_recipe(["bmi"], [], ["bmi"], {"thresholds": {"bmi": 30}}).fit(train)
    np.testing.assert_allclose(recipe.transform(pd.DataFrame({"bmi": [np.nan]})), [[36.0, 1.0]])


@pytest.mark.parametrize("derived, message", [
    ({"thresholds": {"bmi": "high"}}, "features.thresholds.bmi must be a number"),
    ({"thresholds": {"height": 2}}, "unknown columns .*height"),
    ({"interactions": ["bmi"]}, "must be pairs of columns"),
    ({"interactions": [["bmi", "age", "bmi"]]}, "must be pairs of columns"),
    ({"interactions": [["smoker_maybe", "bmi"]]}, "unknown columns .*smoker_maybe"),
])
def test_invalid_derived_features_are_config_errors(derived, message):
    """A malformed entry or an unknown column is named, before any model is fitted."""
    with pytest.raises(ValueError, match=message):
        derived_columns(["bmi", "age"], derived)


# ---------- integration: features -> train -> saved model -> infer ----------

def test_project_derived_features_train_save_and_infer(tmp_path, column_kwargs, split_kwargs):
    """The project's configured features survive training, saving and inference on raw records."""
    derived = load_config(DEFAULT_CONFIG_PATH)["features"]
    result = train_model(make_raw(rows=400), **column_kwargs, **split_kwargs, derived=derived)
    expected = {"bmi_ge_30", "smoker_yes_x_age", "smoker_yes_x_bmi", "smoker_yes_x_bmi_ge_30"}
    assert expected <= set(result.feature_columns)
    path = tmp_path / "model.joblib"
    save_model(result, path, **column_kwargs)
    reserved = result.splits.reserved
    pdt.assert_frame_equal(infer(load_model(path), reserved), infer(model_bundle(result, **column_kwargs), reserved))
