"""Gradient Boosting model for predicting ``maintenance_required``.

Uses scikit-learn's ``HistGradientBoostingClassifier``. All the shared work
(building the pipeline, tuning, cross-validation, saving) is done by
``BaseModel``, so this class only says which estimator to use.

Why this model suits the data (see eda.ipynb, Steps 5 and 6):
  * It is tree-based, so it can find the cut-offs at 90 degrees and 80 mm/s on
    its own.
  * Trees only compare a value with a cut-off, so the sensors do not need to be
    scaled. ``scaler_override = "none"`` turns the scaler off for this model;
    only Logistic Regression uses the scaler.
  * Boosting gives a higher weight to the minority class. ``class_weight:
    balanced`` in config.yaml does the same, because only 19.7% of the
    readings need maintenance.

The hyper-parameters (``params``) and the search values (``param_grid``) are
read from ``models.gradient_boosting`` in config.yaml, so nothing is
hard-coded here.
"""

import logging
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier

from src.models.base_model import BaseModel

# Writes status messages that show which file they came from.
logger = logging.getLogger(__name__)


class GradientBoostingModel(BaseModel):
    """Gradient Boosting classifier with the shared ``BaseModel`` interface."""

    #: Key of this model under ``models:`` in config.yaml.
    # BaseModel.from_config uses this name to find the right settings section.
    name = "gradient_boosting"

    #: Trees do not need scaled inputs, so the scaler is switched off.
    scaler_override = "none"

    def _make_estimator(self, **params: Any) -> BaseEstimator:
        """Return a new, unfitted gradient boosting classifier.

        Args:
            **params: Hyper-parameters from config.yaml (``learning_rate``,
                ``max_iter``, ``max_depth`` and ``class_weight``). In a search,
                scikit-learn sets them on the estimator directly.
        """
        # The histogram version groups each feature into bins, which is much faster than
        # the older GradientBoostingClassifier on 100,000 rows. random_state makes the
        # result repeatable, and "**params" passes every setting from config.yaml.
        return HistGradientBoostingClassifier(random_state=self.random_state, **params)
