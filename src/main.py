"""Entry point for the pipeline.

Run from the project root, in one of two modes:

  python -m src.main                   train a new model on the data, evaluate it,
                                       and save it to saved_models/
  python -m src.main --mode evaluate   load the saved model from saved_models/ and
                                       evaluate it on the test split (nothing is retrained)

Add --models to run only some of the models, e.g.
  python -m src.main --models random_forest logistic_regression

Order of the steps:
  1. data_loader: load the readings from SQLite
  2. preprocessing.clean: stateless cleaning
  3. feature_engineering: row-level features, then keep the chosen columns
  4. preprocessing.split: train/test split (the same rows every run, see the seed in config.yaml)
  5. transformation: impute / encode / scale, fitted on the train split only (train mode)
  6. models: train each model in MODEL_CLASSES (train mode) or load the saved ones (evaluate mode)
  7. evaluation: recall, precision, F1, PR-AUC and feature importance on the test split
  8. save each trained model to saved_models/<name>.joblib (train mode)

All models use the same train/test split (preprocessing.split.random_state) and
the same model seed (models.random_state), both in config.yaml.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Type

import pandas as pd

from src.evaluation.evaluate import Evaluator
from src.models.base_model import BaseModel
from src.models.gradient_boosting import GradientBoostingModel
from src.models.logistic_regression import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.pipeline.data_loader import DataLoader
from src.pipeline.feature_engineering import FeatureEngineer
from src.pipeline.preprocessing import Preprocessor
from src.pipeline.transformation import Transformation
from src.utils.config_loader import load_config
from src.utils.logger import setup_logging
from src.utils.paths import LOGS_DIR, SAVED_MODELS_DIR

# Writes status messages that show which file they came from.
logger = logging.getLogger(__name__)

# Evaluation reports go here. The model folder (SAVED_MODELS_DIR) comes from src/utils/paths.py,
# so both work from any directory.
REPORTS_DIR = LOGS_DIR / "evaluations"

#: "train" builds a new model, "evaluate" tests the model that is already saved.
MODES = ("train", "evaluate")

#: Models trained and evaluated on the same train/test split, in this order.
#: Each is saved to saved_models/<name>.joblib.
MODEL_CLASSES: List[Type[BaseModel]] = [
    LogisticRegressionModel,
    GradientBoostingModel,
    RandomForestModel,
]

#: Names accepted by --models (the key of each model under ``models:`` in config.yaml).
MODEL_NAMES = tuple(model_cls.name for model_cls in MODEL_CLASSES)


def load_saved_model(path: Path):
    """Load a saved model pipeline, with a clear message if there is none yet.

    Args:
        path: Location of the ``.joblib`` file written by train mode.
    """
    # Fail early with the fix in the message, instead of a vague joblib error later.
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model found at {path}. "
            "Train one first with 'python -m src.main' (or 'make deploy')."
        )
    return BaseModel.load(path)


def run(
    config_path: Optional[str] = None,
    mode: str = "train",
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run the pipeline and return the main results.

    Args:
        config_path: Config file to use (default: config/config.yaml).
        mode: ``"train"`` trains each model and saves it to ``saved_models/``.
            ``"evaluate"`` loads the saved models and only evaluates them.
        model_names: Names of the models to run (see ``MODEL_NAMES``).
            ``None`` runs all of them.

    Returns:
        One result dict per model, keyed by model name (see ``run_model``).
    """
    # Check the inputs first, so a typo stops the run before any data is loaded.
    if mode not in MODES:
        raise ValueError(f"Invalid mode '{mode}'. Expected one of {list(MODES)}.")
    model_classes = select_models(model_names)

    # Read the config, then start logging with the level it asks for (INFO by default).
    config = load_config(config_path)
    setup_logging(config.get("logging", {}).get("level", "INFO"))
    logger.info("Mode: %s; models: %s", mode, [m.name for m in model_classes])

    # Each step builds itself from its own section of config.yaml, so no setting is hard-coded.
    loader = DataLoader.from_config(config)
    preprocessor = Preprocessor.from_config(config)
    engineer = FeatureEngineer.from_config(config)
    transformation = Transformation.from_config(config)

    # 1-3. Load, clean, then add row-level features and choose the columns.
    raw = loader.load()
    cleaned = preprocessor.clean(raw)
    featured = engineer.transform(cleaned)

    # 4. Split before anything is fitted, so the test rows never influence the training.
    X_train, X_test, y_train, y_test = preprocessor.split(featured)
    logger.info(
        "Split: train %s, test %s; positive rate train %.3f, test %.3f.",
        X_train.shape,
        X_test.shape,
        y_train.mean(),
        y_test.mean(),
    )

    models_cfg = config.get("models", {})

    # Only runs when the log level is DEBUG, because it fits the transformation an extra time.
    if mode == "train" and logger.isEnabledFor(logging.DEBUG):
        # 5. Optional debug check: fit the transformation on train only.
        transformer = transformation.build()
        train_ready = transformer.fit_transform(X_train)
        test_ready = transformer.transform(X_test)
        logger.debug(
            "Transformed: train %s, test %s; NaN left: train %d, test %d.",
            train_ready.shape,
            test_ready.shape,
            int(train_ready.isna().sum().sum()),
            int(test_ready.isna().sum().sum()),
        )
        logger.debug("Model input columns: %s", list(train_ready.columns))

    # 6-8. Train (or load), evaluate and save each model on the same split.
    # One evaluator and one split are shared, so the models are compared fairly.
    evaluator = Evaluator.from_config(config)
    results: Dict[str, Dict[str, Any]] = {}
    for model_cls in model_classes:
        model = model_cls.from_config(config, transformation)
        results[model.name] = run_model(
            model, mode, models_cfg, evaluator, X_train, X_test, y_train, y_test
        )

    if mode == "train":
        logger.info("To test the saved models without retraining, run: python -m src.main --mode evaluate")
    return results


def select_models(model_names: Optional[Sequence[str]] = None) -> List[Type[BaseModel]]:
    """Return the model classes to run, in the order of ``MODEL_CLASSES``.

    Args:
        model_names: Names from ``MODEL_NAMES``. ``None`` or empty selects all models.
    """
    # No names given means run everything.
    if not model_names:
        return list(MODEL_CLASSES)
    # Set difference: the names asked for that are not real models.
    unknown = sorted(set(model_names) - set(MODEL_NAMES))
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Expected any of {list(MODEL_NAMES)}.")
    # Filter MODEL_CLASSES (not model_names), so the order is always the same.
    return [model_cls for model_cls in MODEL_CLASSES if model_cls.name in model_names]


def run_model(
    model: BaseModel,
    mode: str,
    models_cfg: Dict[str, Any],
    evaluator: Evaluator,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Train (or load) one model, evaluate it on the test split and save it.

    Args:
        model: An unfitted model built with ``from_config``.
        mode: ``"train"`` or ``"evaluate"`` (see ``run``).
        models_cfg: The ``models`` section of config.yaml.
        evaluator: Computes the test-split metrics and report.
        X_train, X_test, y_train, y_test: The shared train/test split.

    Returns:
        Dict with the model, its CV scores (``None`` in evaluate mode), test
        metrics, threshold table and feature importance.
    """
    # Each model saves to its own file, named after the model.
    model_path = SAVED_MODELS_DIR / f"{model.name}.joblib"
    scores = None

    if mode == "train":
        # 6. Train the model and cross-validate it on the training split.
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
        logger.info("Loaded the saved %s from %s (no training).", model.name, model_path)

    # 7. Evaluate on the test split (compute predicted probabilities once and reuse them
    #    for the metrics and the threshold table, instead of predicting three times).
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluator.evaluate(model, X_test, y_test, y_proba=y_proba)
    importance = evaluator.feature_importance(model, X_test, y_test)
    thresholds = evaluator.threshold_table(model, X_test, y_test, y_proba=y_proba)
    report = evaluator.format_report(model.name, metrics, thresholds, importance)
    logger.info("\n%s", report)

    save_evaluation_report(model.name, report, metrics, thresholds)

    # 8. Save the new model so it can be tested later with --mode evaluate.
    if mode == "train":
        model.save(model_path)

    return {
        "model": model,
        "cv": scores,
        "metrics": metrics,
        "thresholds": thresholds,
        "importance": importance,
    }


def save_evaluation_report(
    model_name: str,
    report: str,
    metrics: Dict[str, float],
    thresholds: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Save the text report, metrics JSON, and threshold table to ``logs/evaluations/``."""
    # Create the folder if needed, then write three files per model: text, JSON and CSV.
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{model_name}_report.txt").write_text(report, encoding="utf-8")
    (reports_dir / f"{model_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    thresholds.to_csv(reports_dir / f"{model_name}_thresholds.csv")
    logger.info("Saved evaluation report for %s to %s", model_name, reports_dir)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Read the command line options."""
    # argparse builds the --help text and rejects invalid values (for example a wrong mode).
    parser = argparse.ArgumentParser(description="Run the maintenance prediction pipeline.")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="train",
        help="train: build a new model and save it. evaluate: test the saved model (default: train)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=None,
        metavar="MODEL",
        help=f"Models to run, any of: {', '.join(MODEL_NAMES)} (default: all)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a config file (default: config/config.yaml)",
    )
    return parser.parse_args(argv)


# Runs only when started as "python -m src.main", not when another file imports this one.
if __name__ == "__main__":
    args = parse_args()
    run(args.config, args.mode, args.models)
