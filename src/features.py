"""Notebook-compatible feature encoding and an unfitted preprocessing recipe.

Choose feature columns from the training split only. Fit the returned recipe
on training data, or on development data using that same frozen design.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)


def raw_features(frame: pd.DataFrame, predictors: Sequence[str], categorical: Sequence[str]) -> pd.DataFrame:
    """One-hot encode every level of each categorical predictor.

    Nothing is learned, so the result depends only on the rows given. Which
    dummy columns are kept is decided later by :func:`select_feature_columns`.

    Args:
        frame: Data containing every column in ``predictors``; not modified.
        predictors: Predictor columns to keep, numeric and categorical.
        categorical: Subset of ``predictors`` to one-hot encode.

    Returns:
        A float DataFrame with numeric predictors and one ``<column>_<level>``
        dummy per categorical level, on the same index as ``frame``.

    Raises:
        KeyError: If a predictor column is missing from ``frame``.
    """
    return pd.get_dummies(
        frame[list(predictors)], columns=list(categorical), drop_first=False, dtype=float
    ).astype(float)


def select_feature_columns(
    train: pd.DataFrame, predictors: Sequence[str], categorical: Sequence[str]
) -> list[str]:
    """Freeze the model's feature columns using the training split only.

    The alphabetically first dummy of each categorical becomes the reference
    level and is dropped, which avoids perfect collinearity with the model's
    intercept. Choosing it on training rows keeps test data out of the design.

    Args:
        train: Training split rows.
        predictors: Predictor columns, numeric and categorical.
        categorical: Subset of ``predictors`` that are categorical.

    Returns:
        Ordered feature column names, e.g. ``["age", ..., "smoker_yes", ...]``.

    Raises:
        KeyError: If a predictor column is missing from ``train``.
    """
    encoded = raw_features(train, predictors, categorical)
    reference = {}
    for column in categorical:
        dummy_columns = sorted(name for name in encoded.columns if name.startswith(f"{column}_"))
        reference[column] = dummy_columns[0] if dummy_columns else None
    logger.info("Reference categories: %s", reference)
    return [name for name in encoded.columns if name not in reference.values()]


def prepare_features(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    categorical: Sequence[str],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Encode rows into the frozen feature design chosen on the training split.

    New rows may lack a level or contain one never seen in training; both are
    aligned to the frozen columns so the model always receives the same shape.

    Args:
        frame: Rows to encode; not modified.
        predictors: Predictor columns, numeric and categorical.
        categorical: Subset of ``predictors`` that are categorical.
        feature_columns: Column order from :func:`select_feature_columns`.

    Returns:
        A float DataFrame with exactly ``feature_columns``. Absent levels are 0
        and dummies for unseen levels are dropped.

    Raises:
        KeyError: If a predictor column is missing from ``frame``.
    """
    return (
        raw_features(frame, predictors, categorical)
        .reindex(columns=list(feature_columns), fill_value=0)
        .astype(float)
    )


class NotebookEncoder(TransformerMixin, BaseEstimator):
    """scikit-learn transformer that applies :func:`prepare_features`.

    Wrapping the encoding as a transformer lets it be saved in one pipeline
    with the median imputer, so inference repeats exactly what training did.

    Args:
        predictors: Predictor columns, numeric and categorical.
        categorical: Subset of ``predictors`` that are categorical.
        feature_columns: Frozen column order from :func:`select_feature_columns`.
    """

    def __init__(self, predictors: Sequence[str], categorical: Sequence[str], feature_columns: Sequence[str]):
        """Store the frozen design; scikit-learn requires ``__init__`` to do nothing else.

        Args:
            predictors: Predictor columns, numeric and categorical.
            categorical: Subset of ``predictors`` that are categorical.
            feature_columns: Frozen column order from :func:`select_feature_columns`.

        Returns:
            None.
        """
        self.predictors = predictors
        self.categorical = categorical
        self.feature_columns = feature_columns

    def fit(self, X: pd.DataFrame, y=None):
        """Check that ``X`` can be encoded and mark the encoder as fitted.

        The encoder learns nothing; the design was frozen beforehand.

        Args:
            X: Rows containing every predictor column.
            y: Ignored; present for scikit-learn compatibility.

        Returns:
            This encoder, so calls can be chained.

        Raises:
            KeyError: If a predictor column is missing from ``X``.
        """
        prepare_features(X, self.predictors, self.categorical, self.feature_columns)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode rows into the frozen feature design.

        Args:
            X: Rows containing every predictor column.

        Returns:
            A float DataFrame with exactly ``feature_columns``.

        Raises:
            sklearn.exceptions.NotFittedError: If :meth:`fit` was not called.
            KeyError: If a predictor column is missing from ``X``.
        """
        check_is_fitted(self, 'is_fitted_')
        return prepare_features(X, self.predictors, self.categorical, self.feature_columns)


def derived_columns(base_columns: Sequence[str], derived: Mapping[str, Any] | None) -> list[str]:
    """Name the features derived from the encoded columns, checking the config.

    Args:
        base_columns: Encoded columns from :func:`select_feature_columns`.
        derived: The config's ``features`` section: ``thresholds``
            (``{column: edge}``) and ``interactions`` (pairs of columns);
            ``None`` derives nothing.

    Returns:
        Names in output order, e.g. ``["bmi_ge_30", "smoker_yes_x_bmi"]``.

    Raises:
        ValueError: If an entry is malformed or names a column that does not exist.
    """
    derived = derived or {}
    available, names = list(base_columns), []
    for column, edge in (derived.get("thresholds") or {}).items():
        if isinstance(edge, bool) or not isinstance(edge, (int, float)):
            raise ValueError(f"features.thresholds.{column} must be a number, got {edge!r}")
        names.append((f"{column}_ge_{edge:g}", [column]))
    for pair in derived.get("interactions") or []:
        if not isinstance(pair, Sequence) or isinstance(pair, str) or len(pair) != 2:
            raise ValueError(f"features.interactions entries must be pairs of columns, got {pair!r}")
        names.append((f"{pair[0]}_x_{pair[1]}", list(pair)))
    for name, sources in names:
        unknown = [source for source in sources if source not in available]
        if unknown:
            raise ValueError(f"Derived feature {name!r} uses unknown columns {unknown}; available: {available}")
        available.append(name)
    return [name for name, _ in names]


class DerivedFeatures(TransformerMixin, BaseEstimator):
    """Append threshold flags and interactions to the imputed, encoded columns.

    It runs after imputation, so a missing value is imputed before it is
    compared with a threshold instead of silently counting as below it.

    Args:
        base_columns: Encoded columns, in the order they arrive.
        derived: The config's ``features`` section, see :func:`derived_columns`.
    """

    def __init__(self, base_columns: Sequence[str], derived: Mapping[str, Any] | None = None):
        """Store the design; scikit-learn requires ``__init__`` to do nothing else.

        Args:
            base_columns: Encoded columns, in the order they arrive.
            derived: The config's ``features`` section.

        Returns:
            None.
        """
        self.base_columns = base_columns
        self.derived = derived

    def fit(self, X, y=None):
        """Check the configured features exist; nothing is learned from the rows.

        Args:
            X: Imputed rows, one column per ``base_columns``.
            y: Ignored; present for scikit-learn compatibility.

        Returns:
            This transformer, so calls can be chained.

        Raises:
            ValueError: If a configured feature is malformed or unknown.
        """
        derived_columns(self.base_columns, self.derived)
        self.is_fitted_ = True
        return self

    def transform(self, X) -> np.ndarray:
        """Append the derived features to the imputed columns.

        Args:
            X: Imputed rows, one column per ``base_columns``.

        Returns:
            An array of the base columns followed by :func:`derived_columns`.

        Raises:
            sklearn.exceptions.NotFittedError: If :meth:`fit` was not called.
        """
        check_is_fitted(self, "is_fitted_")
        frame = pd.DataFrame(np.asarray(X, dtype=float), columns=list(self.base_columns))
        derived = self.derived or {}
        for column, edge in (derived.get("thresholds") or {}).items():
            frame[f"{column}_ge_{edge:g}"] = (frame[column] >= edge).astype(float)
        for left, right in derived.get("interactions") or []:
            frame[f"{left}_x_{right}"] = frame[left] * frame[right]
        return frame.to_numpy()


def build_feature_recipe(
    predictors: Sequence[str], categorical: Sequence[str], feature_columns: Sequence[str],
    derived: Mapping[str, Any] | None = None,
) -> ColumnTransformer:
    """Build the shared, unfitted preprocessing recipe: encode, median-impute, derive.

    Training fits this recipe and saves it inside the model bundle, so
    inference reuses the same encoding and the medians learned on fit data.

    Args:
        predictors: Predictor columns, numeric and categorical.
        categorical: Subset of ``predictors`` that are categorical.
        feature_columns: Frozen column order from :func:`select_feature_columns`.
        derived: Optional derived features, see :func:`derived_columns`.

    Returns:
        An unfitted ``ColumnTransformer`` that outputs ``feature_columns``
        followed by the derived columns, and drops every other input column
        (including the target).
    """
    encoder = NotebookEncoder(predictors, categorical, feature_columns)
    pipeline = Pipeline([('encode', encoder), ('impute', SimpleImputer(strategy='median')),
                         ('derive', DerivedFeatures(list(feature_columns), derived))])
    return ColumnTransformer([('features', pipeline, list(predictors))], remainder='drop')


def transform_features(
    preprocessor: ColumnTransformer, frame: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Apply a fitted recipe and label the result with the frozen feature columns.

    Args:
        preprocessor: Recipe from :func:`build_feature_recipe`, already fitted.
        frame: Cleaned rows containing every predictor column.
        feature_columns: Frozen column order the recipe outputs.

    Returns:
        Imputed features with columns ``feature_columns`` and the same index
        as ``frame``.

    Raises:
        sklearn.exceptions.NotFittedError: If ``preprocessor`` was not fitted.
        KeyError: If ``frame`` lacks a predictor column.
    """
    return pd.DataFrame(preprocessor.transform(frame), columns=list(feature_columns), index=frame.index)


def transform_saved_features(bundle: Mapping[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Turn rows into model-ready features with a saved bundle's fitted recipe.

    Args:
        bundle: Saved bundle from :func:`src.train.save_model`, holding the
            fitted ``preprocessor`` and the frozen ``feature_columns``.
        frame: Cleaned rows containing every predictor column.

    Returns:
        Imputed features with columns ``bundle["feature_columns"]`` and the
        same index as ``frame``.

    Raises:
        ValueError: If the bundle has no fitted ``preprocessor`` (an old
            bundle format), so it must be retrained.
        KeyError: If ``frame`` lacks a predictor column.
    """
    if "preprocessor" not in bundle:
        raise ValueError(
            "Model bundle has no fitted 'preprocessor' (old bundle format); "
            "retrain it with: python -m src.train"
        )
    return transform_features(bundle["preprocessor"], frame, bundle["feature_columns"])
