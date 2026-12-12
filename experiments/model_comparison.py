"""Experiments behind the choices in readme/MODELS.md. Nothing here is saved.

Run from the project root:

    python -m experiments.model_comparison                 # both experiments
    python -m experiments.model_comparison --only others   # only the other models
    python -m experiments.model_comparison --only scoring  # only the tuning metric
    python -m experiments.model_comparison --only split    # only the split check

Both experiments use the same cleaning, features, train/test split and
transformation as the pipeline (``config/config.yaml``), so the numbers can be
compared with the results in readme/METRICS.md. The test split is only used for
the final scores, never for choosing anything.

1. ``others``: models that are NOT in the pipeline, trained with sensible
   settings and no tuning, on the same 7 inputs.
2. ``scoring``: the three pipeline models tuned with ``balanced_accuracy``
   (the setting in ``config.yaml``) and with ``average_precision`` (PR-AUC).
3. ``split``: Logistic Regression and Random Forest with the random stratified
   split and with a time-based split (train on the earlier readings, test on the
   later ones), to check that the random split does not flatter the scores.
"""

import argparse
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.models.gradient_boosting import GradientBoostingModel
from src.models.logistic_regression import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.pipeline.data_loader import DataLoader
from src.pipeline.feature_engineering import FeatureEngineer
from src.pipeline.preprocessing import Preprocessor
from src.pipeline.transformation import Transformation
from src.utils.config_loader import load_config

try:  # XGBoost is optional: it is not a pipeline dependency.
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

#: Rows used to train the RBF SVM. Its training time grows with the square of the
#: rows, so the full 80,000 training rows would take far too long.
SVM_ROWS = 10_000


def load_split(config: Dict[str, Any]):
    """Return the shared train/test split and the unfitted ``Transformation``."""
    featured = FeatureEngineer.from_config(config).transform(
        Preprocessor.from_config(config).clean(DataLoader.from_config(config).load())
    )
    X_train, X_test, y_train, y_test = Preprocessor.from_config(config).split(featured)
    return X_train, X_test, y_train, y_test, Transformation.from_config(config)


def score(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Metrics on the test split at the 0.5 threshold, plus PR-AUC."""
    predicted = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        ranking = model.predict_proba(X_test)[:, 1]
    else:  # LinearSVC and SVC(probability=False) only have a decision function
        ranking = model.decision_function(X_test)
    return {
        "Recall": recall_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "F1": f1_score(y_test, predicted, zero_division=0),
        "PR-AUC": average_precision_score(y_test, ranking),
        "Balanced accuracy": balanced_accuracy_score(y_test, predicted),
    }


def other_models(seed: int) -> Dict[str, Dict[str, Any]]:
    """The models that are not in the pipeline: (estimator, scaled, row limit)."""
    models: Dict[str, Dict[str, Any]] = {
        "Decision Tree (depth 10, leaf 20)": dict(
            estimator=DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, class_weight="balanced", random_state=seed),
            scaled=False),
        "Extra Trees (200 trees, depth 10)": dict(
            estimator=ExtraTreesClassifier(200, max_depth=10, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=seed),
            scaled=False),
        "AdaBoost (100 stumps)": dict(
            estimator=AdaBoostClassifier(n_estimators=100, random_state=seed), scaled=False),
        "k-Nearest Neighbours (k=25)": dict(
            estimator=KNeighborsClassifier(n_neighbors=25, n_jobs=-1), scaled=True),
        "Gaussian Naive Bayes": dict(estimator=GaussianNB(), scaled=True),
        "Linear SVM": dict(
            estimator=LinearSVC(class_weight="balanced", random_state=seed), scaled=True),
        f"RBF SVM ({SVM_ROWS:,} training rows)": dict(
            estimator=SVC(kernel="rbf", class_weight="balanced", random_state=seed), scaled=True, rows=SVM_ROWS),
        "Neural network (64, 32)": dict(
            estimator=MLPClassifier((64, 32), max_iter=200, early_stopping=True, random_state=seed), scaled=True),
    }
    if XGBClassifier is not None:
        models["XGBoost (depth 6, 200 trees)"] = dict(
            estimator=XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=4.0,
                                    n_jobs=-1, random_state=seed, verbosity=0),
            scaled=False)
    return models


def run_others(config: Dict[str, Any], split) -> pd.DataFrame:
    """Train each model that is not in the pipeline and score it on the test split."""
    X_train, X_test, y_train, y_test, transformation = split
    seed = int(config.get("models", {}).get("random_state", 42))
    rows: List[Dict[str, Any]] = []
    for name, spec in other_models(seed).items():
        X_fit, y_fit = X_train, y_train
        if spec.get("rows") and spec["rows"] < len(X_train):
            keep = X_train.sample(spec["rows"], random_state=seed).index
            X_fit, y_fit = X_train.loc[keep], y_train.loc[keep]
        pipeline = Pipeline([
            ("transform", transformation.build(scaler=None if spec["scaled"] else "none")),
            ("model", spec["estimator"]),
        ])
        start = time.perf_counter()
        pipeline.fit(X_fit, y_fit)
        seconds = time.perf_counter() - start
        rows.append({"Model": name, **score(pipeline, X_test, y_test), "Train seconds": seconds})
        print(f"  done: {name} ({seconds:.1f} s)", flush=True)
    return pd.DataFrame(rows).set_index("Model")


def run_scoring(config: Dict[str, Any], split) -> pd.DataFrame:
    """Tune each pipeline model with two different scoring metrics."""
    X_train, X_test, y_train, y_test, transformation = split
    tuning = dict(config.get("models", {}).get("tuning", {}), enabled=True)
    rows: List[Dict[str, Any]] = []
    for model_cls in (LogisticRegressionModel, GradientBoostingModel, RandomForestModel):
        for scoring in ("balanced_accuracy", "average_precision"):
            model = model_cls.from_config(config, transformation)
            model.scoring = scoring
            model.fit(X_train, y_train, tuning=tuning)
            rows.append({"Model": model.name, "Tuned with": scoring, **score(model.pipeline, X_test, y_test),
                         "Chosen settings": getattr(model, "best_params_", {})})
            print(f"  done: {model.name} tuned with {scoring}", flush=True)
    return pd.DataFrame(rows).set_index(["Model", "Tuned with"])


def run_split(config: Dict[str, Any]) -> pd.DataFrame:
    """Train two pipeline models on a random split and on a time-based split."""
    tuning = config.get("models", {}).get("tuning", {})
    rows: List[Dict[str, Any]] = []
    for strategy in ("stratified", "time"):
        changed = {**config, "preprocessing": {**config["preprocessing"],
                   "split": {**config["preprocessing"]["split"], "strategy": strategy}}}
        X_train, X_test, y_train, y_test, transformation = load_split(changed)
        for model_cls in (LogisticRegressionModel, RandomForestModel):
            model = model_cls.from_config(changed, transformation)
            model.fit(X_train, y_train, tuning=tuning)
            rows.append({"Model": model.name, "Split": strategy, **score(model.pipeline, X_test, y_test)})
            print(f"  done: {model.name}, {strategy} split", flush=True)
    return pd.DataFrame(rows).set_index(["Model", "Split"])


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the experiments and print the tables."""
    parser = argparse.ArgumentParser(description="Experiments behind readme/MODELS.md.")
    parser.add_argument("--only", choices=["others", "scoring", "split"], help="run one experiment only")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250, "display.max_colwidth", 80)

    config = load_config()
    split = load_split(config)
    print(f"Train {split[0].shape}, test {split[1].shape}, inputs: {list(split[0].columns)}")

    if args.only in (None, "others"):
        print("\nModels that are not in the pipeline (test split, threshold 0.5):")
        print(run_others(config, split).round(3).to_string())
    if args.only in (None, "scoring"):
        print("\nTuning metric (random search, test split, threshold 0.5):")
        print(run_scoring(config, split).round(3).to_string())
    if args.only in (None, "split"):
        print("\nRandom split against time-based split (test split, threshold 0.5):")
        print(run_split(config).round(3).to_string())


if __name__ == "__main__":
    main()
