"""Entry point for the pipeline.

Run from the project root, in one of two modes:

  python -m src.main                   train a new model on the data, evaluate it,
                                       and save it to saved_models/
  python -m src.main --mode evaluate   load the saved model from saved_models/ and
                                       evaluate it on the test split (nothing is retrained)

Order of the steps:
  1. data_loader: load the readings from SQLite
  2. preprocessing.clean: stateless cleaning
  3. feature_engineering: row-level features, then keep the chosen columns
  4. preprocessing.split: train/test split (the same rows every run, see the seed in config.yaml)
  5. transformation: impute / encode / scale, fitted on the train split only (train mode)
  6. models: train gradient boosting (train mode) or load the saved one (evaluate mode)
  7. evaluation: recall, precision, F1, PR-AUC and feature importance on the test split
  8. save the trained model to saved_models/ (train mode)
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from src.evaluation.evaluate import Evaluator
from src.models.base_model import BaseModel
from src.models.gradient_boosting import GradientBoostingModel
from src.pipeline.data_loader import DataLoader
from src.pipeline.feature_engineering import FeatureEngineer
from src.pipeline.preprocessing import Preprocessor
from src.pipeline.transformation import Transformation
from src.utils.config_loader import PROJECT_ROOT, load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"

#: "train" builds a new model, "evaluate" tests the model that is already saved.
MODES = ("train", "evaluate")


def load_saved_model(path: Path):
    """Load a saved model pipeline, with a clear message if there is none yet.

    Args:
        path: Location of the ``.joblib`` file written by train mode.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model found at {path}. "
            "Train one first with 'python -m src.main' (or 'make deploy')."
        )
    return BaseModel.load(path)


def run(config_path: Optional[str] = None, mode: str = "train") -> Dict[str, Any]:
    """Run the pipeline and return the main results.

    Args:
        config_path: Config file to use (default: config/config.yaml).
        mode: ``"train"`` trains a new model and saves it to ``saved_models/``.
            ``"evaluate"`` loads the saved model and only evaluates it.
    """
    if mode not in MODES:
        raise ValueError(f"Invalid mode '{mode}'. Expected one of {list(MODES)}.")

    # Config paths such as data/... are relative to the project root.
    os.chdir(PROJECT_ROOT)

    config = load_config(config_path)
    setup_logging(config.get("logging", {}).get("level", "INFO"))
    logger.info("Mode: %s", mode)

    loader = DataLoader.from_config(config)
    preprocessor = Preprocessor.from_config(config)
    engineer = FeatureEngineer.from_config(config)
    transformation = Transformation.from_config(config)

    # 1-3. Load, clean, then add row-level features and choose the columns.
    raw = loader.load()
    cleaned = preprocessor.clean(raw)
    featured = engineer.transform(cleaned)

    # 4. Split before anything is fitted.
    X_train, X_test, y_train, y_test = preprocessor.split(featured)
    logger.info(
        "Split: train %s, test %s; positive rate train %.3f, test %.3f.",
        X_train.shape,
        X_test.shape,
        y_train.mean(),
        y_test.mean(),
    )

    models_cfg = config.get("models", {})
    model = GradientBoostingModel.from_config(config, transformation)
    model_path = SAVED_MODELS_DIR / f"{model.name}.joblib"
    scores = None

    if mode == "train":
        # 5. Fit the transformation on train only, then check the result.
        transformer = transformation.build()
        train_ready = transformer.fit_transform(X_train)
        test_ready = transformer.transform(X_test)
        logger.info(
            "Transformed: train %s, test %s; NaN left: train %d, test %d.",
            train_ready.shape,
            test_ready.shape,
            int(train_ready.isna().sum().sum()),
            int(test_ready.isna().sum().sum()),
        )
        logger.info("Model input columns: %s", list(train_ready.columns))

        # 6. Train gradient boosting and cross-validate it on the training split.
        model.fit(X_train, y_train, tuning=models_cfg.get("tuning"))
        scores = model.cross_validate(X_train, y_train)
        logger.info(
            "%s %s: train(CV) %.4f | CV %.4f (+/- %.4f)",
            model.name,
            models_cfg.get("scoring", "balanced_accuracy"),
            scores["train_score"],
            scores["cv_score"],
            scores["cv_std"],
        )
    else:
        # 6. Use the model that is already saved. Nothing is trained.
        model.pipeline = load_saved_model(model_path)
        logger.info("Loaded the saved model from %s (no training).", model_path)

    # 7. Evaluate on the test split.
    evaluator = Evaluator.from_config(config)
    metrics = evaluator.evaluate(model, X_test, y_test)
    importance = evaluator.feature_importance(model, X_test, y_test)
    thresholds = evaluator.threshold_table(model, X_test, y_test)
    logger.info("\n%s", evaluator.format_report(model.name, metrics, thresholds, importance))

    # 8. Save the new model so it can be tested later with --mode evaluate.
    if mode == "train":
        model.save(model_path)
        logger.info("To test this saved model without retraining, run: python -m src.main --mode evaluate")

    # TODO: add random_forest / logistic_regression here when they are implemented.
    return {
        "model": model,
        "cv": scores,
        "metrics": metrics,
        "thresholds": thresholds,
        "importance": importance,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description="Run the maintenance prediction pipeline.")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="train",
        help="train: build a new model and save it. evaluate: test the saved model (default: train)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a config file (default: config/config.yaml)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run(args.config, args.mode)
