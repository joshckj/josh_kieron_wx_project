"""Predict ``maintenance_required`` for new machine readings with a saved model.

The input is a CSV with one or more readings that have no label yet. Each row
gets a predicted class and the predicted probability of "Yes", and the result is
written to a new CSV next to the input columns.

Run from the project root:

  python -m src.inference.predict                                  uses the inference section of config.yaml
  python -m src.inference.predict --input my_rows.csv              predict other rows
  python -m src.inference.predict --model logistic_regression      use another saved model

The rows go through the same steps as in training, so the model sees the same
kind of input:
  1. Preprocessor.clean: drops the leakage columns if they are present and
     converts negative vibration with abs(). Duplicate rows are kept and the
     original row order is restored, so the output lines up with the input.
  2. FeatureEngineer.transform: adds the same threshold flags as in training.
  3. The saved pipeline imputes and scales the rows with the values it learned
     from the training split, then predicts. Nothing is refitted on the new rows.
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.base_model import BaseModel
from src.pipeline.feature_engineering import FeatureEngineer
from src.pipeline.preprocessing import Preprocessor
from src.utils.config_loader import PROJECT_ROOT, load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"

#: Temporary column that remembers the input order while cleaning sorts the rows.
_ROW_ORDER = "_input_row"


class Predictor:
    """Loads a saved model and predicts new readings.

    Args:
        pipeline: A fitted pipeline saved by ``BaseModel.save`` (transformation + model).
        preprocessor: Cleans the rows the same way as in training.
        engineer: Adds the same features as in training.
        threshold: Probability at or above which a reading is predicted as "Yes".
        target_column: Name of the target, used to name the output columns.
        model_name: Shown in the log and written to the output.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        preprocessor: Preprocessor,
        engineer: FeatureEngineer,
        threshold: float = 0.5,
        target_column: str = "maintenance_required",
        model_name: str = "model",
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}.")
        if engineer.add_rolling_features:
            # A rolling mean needs the earlier readings of the same machine,
            # which a CSV of a few new rows does not have.
            logger.warning(
                "Rolling features are switched on. They are computed from the "
                "rows in the input file only, so predictions for machines with "
                "few rows may differ from training."
            )
        self.pipeline = pipeline
        self.preprocessor = preprocessor
        self.engineer = engineer
        self.threshold = threshold
        self.target_column = target_column
        self.model_name = model_name

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        model_name: Optional[str] = None,
        models_dir: Union[str, Path] = SAVED_MODELS_DIR,
    ) -> "Predictor":
        """Build a ``Predictor`` from ``config.yaml`` and a saved model.

        Args:
            config: Full configuration dictionary.
            model_name: Saved model to use (e.g. ``"random_forest"``).
                Defaults to ``inference.model`` in the config.
            models_dir: Folder that holds ``<model_name>.joblib``.
        """
        inference_cfg = config.get("inference", {})
        name = model_name or inference_cfg.get("model", "random_forest")
        model_path = Path(models_dir) / f"{name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"No saved model found at {model_path}. "
                "Train one first with 'python -m src.main' (or 'make deploy')."
            )

        # Duplicates are kept: every input row must get a prediction.
        preprocessor = Preprocessor.from_config(config)
        preprocessor.drop_duplicates = False

        return cls(
            pipeline=BaseModel.load(model_path),
            preprocessor=preprocessor,
            engineer=FeatureEngineer.from_config(config),
            threshold=float(config.get("evaluation", {}).get("threshold", 0.5)),
            target_column=config["features"]["target"],
            model_name=name,
        )

    def required_columns(self) -> List[str]:
        """Raw columns the input CSV must have.

        These are the columns the saved pipeline was trained on, minus the ones
        that feature engineering adds.
        """
        trained_on = list(getattr(self.pipeline, "feature_names_in_", []))
        engineered = self._engineered_columns()
        return [col for col in trained_on if col not in engineered]

    def _engineered_columns(self) -> List[str]:
        """Names of the columns that ``FeatureEngineer`` adds (e.g. ``temperature_over_90``)."""
        names = []
        if self.engineer.add_threshold_flags:
            for col, cutoff in self.engineer.thresholds.items():
                label = int(cutoff) if float(cutoff).is_integer() else cutoff
                names.append(f"{col}_over_{label}")
        names += [f"{col}_bin" for col in self.engineer.bin_edges]
        if self.engineer.add_rolling_features:
            names += [
                f"{col}_roll{window}_mean"
                for col in self.engineer.rolling_columns
                for window in self.engineer.rolling_windows
            ]
        return names

    def prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Clean the rows and add the features, keeping the input order.

        Args:
            rows: Raw readings, one per row, without the target.

        Returns:
            The model inputs, in the same order as ``rows``.
        """
        if rows.empty:
            raise ValueError("The input file has no rows to predict.")
        missing = [col for col in self.required_columns() if col not in rows.columns]
        if missing:
            raise ValueError(
                f"The input is missing column(s) {missing}. "
                f"It needs: {self.required_columns()}"
            )

        # clean() sorts by machine and time, so remember the original order.
        numbered = rows.reset_index(drop=True)
        numbered[_ROW_ORDER] = range(len(numbered))
        cleaned = self.preprocessor.clean(numbered)
        cleaned = cleaned.sort_values(_ROW_ORDER).drop(columns=_ROW_ORDER)
        cleaned = cleaned.reset_index(drop=True)

        featured = self.engineer.transform(cleaned)
        # Same columns, in the same order, as the training data.
        trained_on = list(getattr(self.pipeline, "feature_names_in_", featured.columns))
        return featured[trained_on]

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Predict each row and return the input with two extra columns.

        Args:
            rows: Raw readings, one per row, without the target.

        Returns:
            ``rows`` with ``<target>_probability`` (probability of "Yes") and
            ``predicted_<target>`` (1 when the probability is at or above the
            threshold, else 0).
        """
        if self.target_column in rows.columns:
            logger.warning(
                "The input has a '%s' column. It is ignored and not used for the prediction.",
                self.target_column,
            )
        model_input = self.prepare(rows.drop(columns=[self.target_column], errors="ignore"))
        probability = self.pipeline.predict_proba(model_input)[:, 1]

        result = rows.reset_index(drop=True).copy()
        result[f"{self.target_column}_probability"] = probability.round(4)
        result[f"predicted_{self.target_column}"] = (probability >= self.threshold).astype(int)

        flagged = int(result[f"predicted_{self.target_column}"].sum())
        logger.info(
            "%s predicted %d of %d row(s) as needing maintenance (threshold %.2f).",
            self.model_name,
            flagged,
            len(result),
            self.threshold,
        )
        return result


def run(
    config_path: Optional[str] = None,
    input_path: Optional[str] = None,
    output_path: Optional[str] = None,
    model_name: Optional[str] = None,
) -> pd.DataFrame:
    """Read the input CSV, predict every row and write the output CSV.

    Arguments left as ``None`` are read from the ``inference`` section of the config.
    Relative paths are resolved from the project root.

    Returns:
        The predictions (the same table that is written to the output CSV).
    """
    config = load_config(config_path)
    setup_logging(config.get("logging", {}).get("level", "INFO"))
    inference_cfg = config.get("inference", {})

    source = _resolve(input_path or inference_cfg.get("input_path", "inference/input.csv"))
    target = _resolve(output_path or inference_cfg.get("output_path", "inference/predictions.csv"))
    if not source.exists():
        raise FileNotFoundError(f"Input file not found: {source}")

    predictor = Predictor.from_config(config, model_name)
    rows = pd.read_csv(source)
    logger.info("Read %d row(s) from %s.", len(rows), source)

    result = predictor.predict(rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    logger.info("Saved the predictions to %s.", target)
    return result


def _resolve(path: Union[str, Path]) -> Path:
    """Return ``path`` as is if absolute, otherwise relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(
        description="Predict maintenance_required for new readings with a saved model."
    )
    parser.add_argument("--input", default=None, help="CSV of readings to predict (default: inference.input_path)")
    parser.add_argument("--output", default=None, help="Where to write the predictions (default: inference.output_path)")
    parser.add_argument("--model", default=None, help="Saved model to use (default: inference.model)")
    parser.add_argument("--config", default=None, help="Path to a config file (default: config/config.yaml)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run(args.config, args.input, args.output, args.model)
