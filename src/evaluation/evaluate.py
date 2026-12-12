"""Evaluation of the maintenance models.

The target is imbalanced (about 19.7% of the readings need maintenance), so
accuracy alone is not enough: a model that always predicts "No" is 80.3%
accurate and finds no machine that needs maintenance. ``Evaluator`` reports:

  * recall for the "Yes" class: the main metric, because a missed maintenance
    is an unplanned breakdown
  * precision and F1: the cost of false alarms
  * PR-AUC (average precision): suited to a rare positive class
  * ROC-AUC and balanced accuracy: overall ranking and class-balanced accuracy
  * the confusion matrix counts (tn, fp, fn, tp)

It also gives a threshold table (precision and recall at different cut-offs)
and permutation importance (which features the model really relies on).
Works with any model built on ``BaseModel``.
"""

import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Writes status messages that show which file they came from.
logger = logging.getLogger(__name__)

# Probability cut-offs shown in the threshold table.
DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class Evaluator:
    """Scores a fitted model on held-out data.

    Args:
        threshold: Probability at or above which a reading is predicted as
            "maintenance required".
        permutation_repeats: How many times each feature is shuffled when
            measuring permutation importance.
        permutation_scoring: scikit-learn scoring name used for the
            permutation importance (for example ``"average_precision"``).
        random_state: Seed for the shuffling.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        permutation_repeats: int = 5,
        permutation_scoring: str = "average_precision",
        random_state: int = 42,
    ) -> None:
        # Check the settings first, so a bad value fails with a clear message.
        # "0.0 < x < 1.0" is a chained comparison: both parts must be True.
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}.")
        if permutation_repeats < 1:
            raise ValueError("permutation_repeats must be at least 1.")
        # Keep the settings for the other methods to use.
        self.threshold = threshold
        self.permutation_repeats = permutation_repeats
        self.permutation_scoring = permutation_scoring
        self.random_state = random_state

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "Evaluator":
        """Create an ``Evaluator`` from the ``evaluation`` section of config.yaml."""
        # .get(key, default) uses the default if the section or key is missing.
        eval_cfg = config.get("evaluation", {})
        # The shuffling seed is shared with the models, so one seed controls the run.
        return cls(
            threshold=float(eval_cfg.get("threshold", 0.5)),
            permutation_repeats=int(eval_cfg.get("permutation_repeats", 5)),
            permutation_scoring=eval_cfg.get("permutation_scoring", "average_precision"),
            random_state=int(config.get("models", {}).get("random_state", 42)),
        )

    @staticmethod
    def _probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
        """Return the model's predicted probability of "maintenance required" per row."""
        # predict_proba gives one column per class; column 1 is the "Yes" class.
        return model.predict_proba(X)[:, 1]

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #
    def metrics(self, y_true: pd.Series, y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate the metrics from the true labels and predicted probabilities.

        Args:
            y_true: True labels (0 or 1).
            y_proba: Predicted probability of class 1 for each row.

        Returns:
            Dict with accuracy, balanced_accuracy, precision, recall, f1,
            roc_auc, pr_auc and the confusion matrix counts tn, fp, fn, tp.
        """
        # A probability at or above the threshold becomes a "Yes" (1), anything below "No" (0).
        y_pred = (y_proba >= self.threshold).astype(int)
        # Count the four outcomes. labels=[0, 1] keeps the order even if one class is missing.
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        # zero_division=0 gives 0 instead of an error when a model flags no readings.
        # ROC-AUC and PR-AUC use the probabilities, so they do not depend on the threshold.
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
            "pr_auc": float(average_precision_score(y_true, y_proba)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    def evaluate(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        y_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Score a fitted ``BaseModel`` on ``X`` and ``y`` (usually the test split)."""
        # Reuse probabilities that were already calculated, otherwise predict them now.
        if y_proba is None:
            y_proba = self._probabilities(model, X)
        scores = self.metrics(y, y_proba)
        # One summary line in the log. getattr falls back to "model" if there is no name.
        logger.info(
            "%s (threshold %.2f): recall %.3f | precision %.3f | F1 %.3f | "
            "PR-AUC %.3f | ROC-AUC %.3f | balanced accuracy %.3f",
            getattr(model, "name", "model"),
            self.threshold,
            scores["recall"],
            scores["precision"],
            scores["f1"],
            scores["pr_auc"],
            scores["roc_auc"],
            scores["balanced_accuracy"],
        )
        return scores

    # ------------------------------------------------------------------ #
    # Threshold table
    # ------------------------------------------------------------------ #
    def threshold_table(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
        y_proba: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Show precision, recall and F1 for a range of probability cut-offs.

        A lower cut-off catches more of the machines that need maintenance
        (higher recall) but gives more false alarms (lower precision).
        """
        if y_proba is None:
            y_proba = self._probabilities(model, X)
        # One row per cut-off: apply it to the probabilities, then score the result.
        rows = []
        for cutoff in thresholds:
            y_pred = (y_proba >= cutoff).astype(int)
            rows.append(
                {
                    "threshold": cutoff,
                    "precision": precision_score(y, y_pred, zero_division=0),
                    "recall": recall_score(y, y_pred, zero_division=0),
                    "f1": f1_score(y, y_pred, zero_division=0),
                    # How many readings this cut-off would send to the maintenance team.
                    "flagged": int(y_pred.sum()),
                }
            )
        # Use the cut-off as the row label so the table reads top to bottom.
        return pd.DataFrame(rows).set_index("threshold")

    # ------------------------------------------------------------------ #
    # Feature importance
    # ------------------------------------------------------------------ #
    def feature_importance(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        scoring: Optional[str] = None,
    ) -> pd.Series:
        """Permutation importance of each input column on held-out data.

        Each column is shuffled in turn and the drop in the score is measured.
        A large drop means the model relies on that column. The columns that the
        transformation drops (``machine_id``, ``timestamp``) show about zero.

        Returns:
            Series of the mean score drop per column, largest first.
        """
        # The whole pipeline is shuffled, so the importance is measured on the raw
        # input columns (before imputing and scaling). Each column is shuffled
        # n_repeats times and the score drop is averaged.
        result = permutation_importance(
            model.pipeline,
            X,
            y,
            scoring=scoring or self.permutation_scoring,
            n_repeats=self.permutation_repeats,
            random_state=self.random_state,
            n_jobs=-1,
        )
        # Label each score with its column name, biggest drop first.
        importance = pd.Series(result.importances_mean, index=X.columns)
        return importance.sort_values(ascending=False)

    # ------------------------------------------------------------------ #
    # Report
    # ------------------------------------------------------------------ #
    def format_report(
        self,
        model_name: str,
        metrics: Dict[str, float],
        thresholds: pd.DataFrame,
        importance: pd.Series,
    ) -> str:
        """Build a readable text report of the results, to print or save.

        Args:
            model_name: Name of the model, shown in the title.
            metrics: Output of ``metrics`` or ``evaluate``.
            thresholds: Output of ``threshold_table``.
            importance: Output of ``feature_importance``.
        """
        # Pull the four confusion matrix counts out of the metrics dict.
        tn, fp, fn, tp = (metrics[key] for key in ("tn", "fp", "fn", "tp"))
        # The share of "Yes" readings gives the "always predict No" baselines.
        total = tn + fp + fn + tp
        yes_share = (tp + fn) / total
        line = "=" * 64

        # The report is built as a list of text lines, then joined at the end.
        lines = [
            line,
            f"EVALUATION REPORT: {model_name} (test split, threshold {self.threshold:.2f})",
            line,
            "Metrics for the 'maintenance required' (Yes) class:",
        ]
        # One line per metric: the label shown, then the key in the metrics dict.
        for label, key in [
            ("Recall", "recall"),
            ("Precision", "precision"),
            ("F1", "f1"),
            ("PR-AUC", "pr_auc"),
            ("ROC-AUC", "roc_auc"),
            ("Balanced accuracy", "balanced_accuracy"),
            ("Accuracy", "accuracy"),
        ]:
            lines.append(f"  {label:<20}{metrics[key]:.3f}")
        # Show what a model that always says "No" would score, so the numbers have context.
        lines.append(
            f"  (always predicting No gives accuracy {1 - yes_share:.3f} "
            f"and PR-AUC {yes_share:.3f})"
        )
        # Plain-language summary, the confusion matrix, the threshold table and the importance.
        lines += [
            "",
            f"Found {tp} of {tp + fn} readings that need maintenance, with {fp} false alarms.",
            "Confusion matrix:",
            "                  predicted No   predicted Yes",
            f"  actual No       {tn:>12}   {fp:>13}",
            f"  actual Yes      {fn:>12}   {tp:>13}",
            "",
            "Precision and recall at other thresholds:",
            thresholds.to_string(float_format=lambda value: f"{value:.3f}"),
            "",
            f"Permutation importance (drop in {self.permutation_scoring}), largest first:",
            importance.round(4).to_string(),
            line,
        ]
        return "\n".join(lines)
