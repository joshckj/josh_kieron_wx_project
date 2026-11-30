"""Logistic Regression model for predicting ``maintenance_required``.

Uses scikit-learn's ``LogisticRegression`` wrapped in the shared ``BaseModel``
pipeline (imputation + scaling -> estimator).

Why this model is configured this way (see eda.ipynb, Steps 5 and 6):
  * Linear models depend on feature magnitudes for both optimization and
    regularization, so ``scaler_override`` stays ``None`` to use the scaler
    configured in ``transformation`` (``standard`` by default).
  * Engineered threshold flags (``temperature_over_90``, ``vibration_over_80``)
    supply the non-linear cut-off jumps that a linear boundary cannot learn.
  * ``class_weight: balanced`` in config.yaml compensates for the ~19.7%
    positive class rate.

Hyper-parameters (``params``) and tuning candidates (``param_grid``) are read
from ``models.logistic_regression`` in config.yaml.
"""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from src.models.base_model import MODEL_STEP, BaseModel

logger = logging.getLogger(__name__)


class LogisticRegressionModel(BaseModel):
    """Logistic Regression classifier with the shared ``BaseModel`` interface."""

    #: Key of this model under ``models:`` in config.yaml.
    name: str = "logistic_regression"

    #: Keep the configured scaler (``None`` uses ``transformation.scaler``).
    scaler_override: Optional[str] = None

    def _make_estimator(self, **params: Any) -> LogisticRegression:
        """Return a new, unfitted ``LogisticRegression`` estimator.

        Args:
            **params: Hyper-parameters from config.yaml (such as ``C``,
                ``max_iter``, ``class_weight``, and ``solver``).

        Returns:
            Configured, unfitted ``LogisticRegression`` instance.
        """
        estimator_params = dict(params)
        # Ensure sufficient iterations for convergence if omitted from config.
        estimator_params.setdefault("max_iter", 1000)
        return LogisticRegression(random_state=self.random_state, **estimator_params)

    def feature_importances(self) -> Optional[pd.Series]:
        """Return absolute coefficient magnitudes per transformed feature.

        Returns:
            Series of ``|coef_|`` sorted descending, indexed by transformed
            feature names.

        Raises:
            ValueError: If the pipeline has not been fitted yet.
        """
        estimator: LogisticRegression = self.pipeline.named_steps[MODEL_STEP]
        try:
            coefficients = np.abs(estimator.coef_[0])
        except (AttributeError, NotFittedError) as exc:
            raise ValueError(
                f"{self.name} must be fitted before reading feature importances."
            ) from exc

        return pd.Series(
            coefficients,
            index=self.feature_names(),
            name=f"{self.name}_importance",
        ).sort_values(ascending=False)
