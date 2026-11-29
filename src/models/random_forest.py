"""Random Forest classifier for predicting ``maintenance_required``.

Why Random Forest for this dataset:
  * The EDA showed the target depends on cut-offs (temperature >= 90,
    vibration >= 80). Decision trees learn cut-offs on their own, so the
    forest picks them up without needing a linear relationship.
  * Averaging many trees, each trained on a bootstrap sample and a random
    subset of features, lowers variance compared with a single tree.
  * It handles a mix of weak and strong features well, and gives a
    feature-importance score, which the problem statement asks for.
  * Trees split on thresholds, so feature scaling has no effect and is
    skipped (``scaler_override = "none"``).

Overfitting control: an unrestricted forest memorises the training data
(train balanced accuracy 1.0 vs about 0.70 on test). ``max_depth`` and
``min_samples_leaf`` in config.yaml limit tree growth so the train and
cross-validation scores stay close, with the same test score and faster
training.

All hyper-parameters and the tuning grid live under ``models.random_forest``
in config.yaml.
"""

from typing import Any, Optional

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.models.base_model import MODEL_STEP, BaseModel


class RandomForestModel(BaseModel):
    """Random Forest wrapped in the shared transform -> model pipeline."""

    name = "random_forest"
    # Tree splits do not depend on feature scale, so skip the scaler.
    scaler_override = "none"

    def _make_estimator(self, **params: Any) -> RandomForestClassifier:
        """Build an unfitted ``RandomForestClassifier``.

        ``random_state`` comes from the shared models config so results are
        reproducible; ``n_jobs`` defaults to all CPU cores unless set in
        config. Any other key in ``params`` is passed straight through.
        """
        params.setdefault("n_jobs", -1)
        return RandomForestClassifier(random_state=self.random_state, **params)

    def feature_importances(self) -> Optional[pd.Series]:
        """Mean decrease in impurity per feature, highest first.

        Note: impurity-based importance favours continuous features with many
        possible split points, even when they carry no signal. Check the
        ranking against permutation importance on the test set before drawing
        conclusions.
        """
        estimator: RandomForestClassifier = self.pipeline.named_steps[MODEL_STEP]
        return pd.Series(
            estimator.feature_importances_,
            index=self.feature_names(),
            name=f"{self.name}_importance",
        ).sort_values(ascending=False)
