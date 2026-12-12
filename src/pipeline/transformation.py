"""Fitted transformations: imputation, encoding and scaling.

Everything here *learns from data* (medians, means, categories), so it must be
fitted on the training rows only. ``Transformation.build`` returns an unfitted
scikit-learn ``ColumnTransformer``; each model puts it inside its own
``Pipeline`` so it is refitted correctly in every cross-validation fold and
during hyper-parameter search.

Scaling options (see course notes, "Feature Scaling"):
  * ``standard``: (x - mean) / std
  * ``minmax``:   (x - min) / (max - min)
  * ``robust``:   uses median and IQR, less sensitive to outliers
  * ``none``:     leave values as they are (tree models do not need scaling)
"""

import logging
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

# Writes status messages that show which file they came from.
logger = logging.getLogger(__name__)

# The only values the config may use. Anything else is rejected with a clear message.
_VALID_IMPUTER_STRATEGIES = {"mean", "median", "most_frequent", "sample"}
_VALID_SCALERS = {"standard", "minmax", "robust", "none"}


class SampleImputer(BaseEstimator, TransformerMixin):
    """Fill each missing value with a random draw from the known training values.

    A single fill value (mean, median) puts every filled row on the same number
    and creates a spike in the distribution. Drawing from the known values keeps
    the shape of the column. ``fit`` stores the known values of each column from
    the training rows; ``transform`` draws from them, so a row is filled without
    looking at any other row. It does not depend on row order.

    Args:
        random_state: Seed of the draws, so the same input is always filled the
            same way.
        add_indicator: Append a 0/1 column per column that had missing values
            in the training data (same behaviour as ``SimpleImputer``).
    """

    def __init__(self, random_state: int = 0, add_indicator: bool = False) -> None:
        # scikit-learn requires the settings to be stored under the same names.
        self.random_state = random_state
        self.add_indicator = add_indicator

    def fit(self, X: Any, y: Any = None) -> "SampleImputer":
        """Store the known (non-null) values of each column."""
        # Work on a plain table of numbers. Each row of values.T is one column.
        values = np.asarray(X, dtype=float)
        # scikit-learn asks for the output names without arguments in pandas mode.
        columns = getattr(X, "columns", range(values.shape[1]))
        self.feature_names_in_ = np.array([str(col) for col in columns], dtype=object)
        # Positions of the columns that have at least one missing value (NaN).
        self.indicator_columns_ = [
            j for j, col in enumerate(values.T) if np.isnan(col).any()
        ]
        # Only a column that had missing values in training needs its known values
        # stored (keeps the saved model small). Any other column falls back to its
        # median if a missing value shows up later, as SimpleImputer would do.
        self.known_values_ = [
            col[~np.isnan(col)] if j in self.indicator_columns_ else np.empty(0)
            for j, col in enumerate(values.T)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing column
            self.fallback_ = np.nanmedian(values, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Return ``X`` with each missing value replaced by a random known value."""
        # np.array makes a copy, so the caller's data is never changed.
        # missing is True wherever a value is NaN.
        values = np.array(X, dtype=float)
        missing = np.isnan(values)
        # The seeded generator makes the same input get the same fill every time.
        rng = np.random.default_rng(self.random_state)
        for j, known in enumerate(self.known_values_):
            # Nothing to fill in this column.
            if not missing[:, j].any():
                continue
            if known.size:
                # Draw one known value for each missing row (with repeats allowed).
                values[missing[:, j], j] = rng.choice(known, int(missing[:, j].sum()))
            elif np.isnan(self.fallback_[j]):
                # The column was empty in training, so there is nothing to fill from.
                raise ValueError(f"Column {j} has no known values to fill from.")
            else:
                # No values were stored for this column, so use its median instead.
                values[missing[:, j], j] = self.fallback_[j]
        # Optionally add a 0/1 column that marks which values were filled.
        if self.add_indicator and self.indicator_columns_:
            values = np.hstack([values, missing[:, self.indicator_columns_]])
        return values

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Column names after transform: the inputs, then ``missingindicator_*``."""
        # Use the names given, or the ones remembered from fit.
        names = list(self.feature_names_in_ if input_features is None else input_features)
        # The indicator columns come last, in the same order that transform adds them.
        if self.add_indicator:
            names += [f"missingindicator_{names[j]}" for j in self.indicator_columns_]
        return np.array(names, dtype=object)


class _NumericSelector:
    """Pick numeric/bool columns, skipping id, timestamp and target.

    A class (not a lambda) so a fitted pipeline can be saved with joblib.
    """

    def __init__(self, excluded: List[str]) -> None:
        # A tuple cannot be changed by accident later.
        self.excluded = tuple(excluded)

    def __call__(self, X: pd.DataFrame) -> List[str]:
        """Return numeric/boolean column names excluding those in ``self.excluded``."""
        # Keep only the number and 0/1 columns, then remove the ones that must not be scaled.
        numeric = X.select_dtypes(include=["number", "bool"]).columns
        return [col for col in numeric if col not in self.excluded]


class Transformation:
    """Builds the imputation + encoding + scaling step.

    Args:
        id_column: Machine identifier. One-hot encoded if ``encode_machine_id``
            is True, otherwise dropped before modelling.
        timestamp_column: Never used as a model input (dropped).
        target_column: Never transformed (safety net; it should already be
            separated from the features).
        imputer_strategy: ``"mean"``, ``"median"`` or ``"most_frequent"`` (one
            fill value per column), or ``"sample"`` (a random known value, which
            keeps the shape of the column).
        add_missing_indicator: Add a 0/1 column for each column that had
            missing values in the training data.
        scaler: ``"standard"``, ``"minmax"``, ``"robust"`` or ``"none"``.
        encode_machine_id: One-hot encode ``id_column`` when True.
    """

    def __init__(
        self,
        id_column: str = "machine_id",
        timestamp_column: str = "timestamp",
        target_column: str = "maintenance_required",
        imputer_strategy: str = "median",
        add_missing_indicator: bool = False,
        scaler: str = "standard",
        encode_machine_id: bool = False,
    ) -> None:
        # Check the two text settings first, so a typo in the config fails with a clear message.
        # sorted() lists the allowed values in the error.
        if imputer_strategy not in _VALID_IMPUTER_STRATEGIES:
            raise ValueError(
                f"Invalid imputer_strategy '{imputer_strategy}'. "
                f"Expected one of {sorted(_VALID_IMPUTER_STRATEGIES)}."
            )
        if scaler not in _VALID_SCALERS:
            raise ValueError(
                f"Invalid scaler '{scaler}'. Expected one of {sorted(_VALID_SCALERS)}."
            )
        # Keep the settings for build() to use later.
        self.id_column = id_column
        self.timestamp_column = timestamp_column
        self.target_column = target_column
        self.imputer_strategy = imputer_strategy
        self.add_missing_indicator = add_missing_indicator
        self.scaler = scaler
        self.encode_machine_id = encode_machine_id

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "Transformation":
        """Create a ``Transformation`` from the parsed ``config.yaml``."""
        # The target name is required, so a missing "features" section stops here.
        try:
            target = config["features"]["target"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Invalid config structure for Transformation.from_config."
            ) from exc
        # The other settings are optional: .get(key, default) falls back to the default.
        tr_cfg = config.get("transformation", {})
        return cls(
            id_column=config.get("preprocessing", {}).get("id_column", "machine_id"),
            timestamp_column=config.get("data", {}).get(
                "timestamp_column", "timestamp"
            ),
            target_column=target,
            imputer_strategy=tr_cfg.get("imputer_strategy", "median"),
            add_missing_indicator=bool(tr_cfg.get("add_missing_indicator", False)),
            scaler=tr_cfg.get("scaler", "standard"),
            encode_machine_id=bool(tr_cfg.get("encode_machine_id", False)),
        )

    @staticmethod
    def _make_scaler(name: str) -> Any:
        """Return a scikit-learn scaler instance for ``name``, or ``'passthrough'``."""
        # "none" (or anything else) returns "passthrough", which leaves the values as they are.
        if name == "standard":
            return StandardScaler()
        if name == "minmax":
            return MinMaxScaler()
        if name == "robust":
            return RobustScaler()
        return "passthrough"

    def _make_imputer(self) -> Any:
        """Return the imputer for ``imputer_strategy``."""
        # "sample" uses our own imputer (random draw). The others use scikit-learn's.
        if self.imputer_strategy == "sample":
            return SampleImputer(add_indicator=self.add_missing_indicator)
        return SimpleImputer(
            strategy=self.imputer_strategy,
            add_indicator=self.add_missing_indicator,
        )

    def build(self, scaler: Optional[str] = None) -> ColumnTransformer:
        """Return a new, unfitted ``ColumnTransformer``.

        Args:
            scaler: Override the configured scaler for one model, e.g. a tree
                model passes ``"none"``. ``None`` keeps the configured one.
        """
        # A model can override the configured scaler. None means keep the configured one.
        scaler_name = self.scaler if scaler is None else scaler
        if scaler_name not in _VALID_SCALERS:
            raise ValueError(
                f"Invalid scaler '{scaler_name}'. Expected one of {sorted(_VALID_SCALERS)}."
            )

        # The numbers go through two steps in order: fill the nulls, then scale.
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", self._make_imputer()),
                ("scaler", self._make_scaler(scaler_name)),
            ]
        )
        # The id, the time and the target are never imputed or scaled.
        excluded = [self.id_column, self.timestamp_column, self.target_column]
        transformers = [("num", numeric_pipeline, _NumericSelector(excluded))]

        # Optional: turn machine_id into one 0/1 column per machine. Unseen machines get all zeros.
        if self.encode_machine_id:
            transformers.append(
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    [self.id_column],
                )
            )

        # remainder="drop" removes the timestamp (and machine_id when not encoded).
        transformer = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        # Return a DataFrame with column names (not a bare array), so the importances can be named.
        transformer.set_output(transform="pandas")
        return transformer
