"""Shared interface for every model.

A model is a scikit-learn ``Pipeline`` of two steps:

  ``transform`` -> imputation, encoding and scaling (from ``Transformation``)
  ``model``     -> the estimator itself (made by the subclass)

Because the transformation sits inside the pipeline, it is refitted on the
training rows only: in ``fit``, in every cross-validation fold, and in every
hyper-parameter search candidate. Nothing is learned from the test set.

To add a model, subclass ``BaseModel``, set ``name`` (the key under ``models:``
in config.yaml) and implement ``_make_estimator``.
"""

import logging
import shutil
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from src.pipeline.transformation import Transformation

# Writes status messages that show which file they came from.
logger = logging.getLogger(__name__)

# Pipeline step names. Search grids use "model__<param>" for the estimator.
TRANSFORM_STEP = "transform"
MODEL_STEP = "model"


class BaseModel(ABC):
    """Base class: builds, tunes, fits, scores and saves one model.

    Args:
        transformation: Builds the imputation/encoding/scaling step.
        params: Estimator hyper-parameters (passed to ``_make_estimator``).
        param_grid: Candidate values per parameter, used when tuning.
        cv_folds: Number of folds for cross-validation and tuning.
        scoring: scikit-learn scoring name, e.g. ``"balanced_accuracy"``.
        random_state: Seed for the folds and the search.
    """

    #: Key of this model under ``models:`` in config.yaml (set by subclasses).
    name: str = "base"
    #: Scaler to use instead of the configured one (``None`` keeps the config).
    scaler_override: Optional[str] = None

    def __init__(
        self,
        transformation: Transformation,
        params: Optional[Dict[str, Any]] = None,
        param_grid: Optional[Dict[str, List[Any]]] = None,
        cv_folds: int = 5,
        scoring: str = "balanced_accuracy",
        random_state: int = 42,
    ) -> None:
        # Cross-validation needs at least two folds, so stop early with a clear message.
        if cv_folds < 2:
            raise ValueError(f"cv_folds must be at least 2, got {cv_folds}.")
        # Keep the settings for the other methods. "dict(x or {})" makes a copy and
        # turns None into an empty dict, so changing it later never changes the config.
        self.transformation = transformation
        self.params = dict(params or {})
        self.param_grid = dict(param_grid or {})
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state

        # Build the (unfitted) transform + model pipeline now, so it exists straight away.
        self.pipeline: Pipeline = self._build_pipeline()
        # Filled in by _tune with the settings the search chose (None if not tuned).
        self.best_params_: Optional[Dict[str, Any]] = None

    @classmethod
    def from_config(
        cls, config: Dict[str, Any], transformation: Transformation
    ) -> "BaseModel":
        """Create a model from the ``models`` section of config.yaml."""
        # The shared settings, then this model's own section (found by its class name).
        # .get(key, {}) gives an empty dict instead of an error if a section is missing.
        models_cfg = config.get("models", {})
        model_cfg = models_cfg.get(cls.name, {})
        # cls is the subclass that was called, so each model builds itself.
        return cls(
            transformation=transformation,
            params=model_cfg.get("params", {}),
            param_grid=model_cfg.get("param_grid", {}),
            cv_folds=int(models_cfg.get("cv_folds", 5)),
            scoring=models_cfg.get("scoring", "balanced_accuracy"),
            random_state=int(models_cfg.get("random_state", 42)),
        )

    # ------------------------------------------------------------------ #
    # To implement in each model
    # ------------------------------------------------------------------ #
    @abstractmethod
    def _make_estimator(self, **params: Any) -> BaseEstimator:
        """Return a new, unfitted estimator built from ``params``."""

    # ------------------------------------------------------------------ #
    # Building
    # ------------------------------------------------------------------ #
    def _build_pipeline(self) -> Pipeline:
        """Assemble the transformation and estimator steps into a scikit-learn Pipeline."""
        # Step 1 cleans and scales the inputs. Step 2 is the model itself, made by the
        # subclass. "**" passes every item of self.params as a named setting.
        return Pipeline(
            steps=[
                (TRANSFORM_STEP, self.transformation.build(self.scaler_override)),
                (MODEL_STEP, self._make_estimator(**self.params)),
            ]
        )

    def _cv(self) -> StratifiedKFold:
        """Create the stratified K-fold splitter used for cross-validation and tuning."""
        # Stratified keeps the share of "Yes" the same in every fold. The shuffle is
        # seeded, so the folds are the same on every run.
        return StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        tuning: Optional[Dict[str, Any]] = None,
    ) -> "BaseModel":
        """Fit on the training split, tuning hyper-parameters first if asked.

        Args:
            X_train: Training features (after feature engineering and split).
            y_train: Training target.
            tuning: The ``models.tuning`` config section. Tuning runs only when
                ``enabled`` is true and the model has a ``param_grid``.
        """
        tuning = tuning or {}
        # Search for the best settings only if tuning is switched on and there is a grid.
        # Otherwise fit once with the settings from the config.
        if tuning.get("enabled") and self.param_grid:
            self._tune(X_train, y_train, tuning)
        else:
            self.pipeline.fit(X_train, y_train)
        # Returning self lets calls be chained, e.g. model.fit(...).predict(...).
        return self

    def _tune(
        self, X_train: pd.DataFrame, y_train: pd.Series, tuning: Dict[str, Any]
    ) -> None:
        """Search the param grid with cross-validation on the training data."""
        method = tuning.get("method", "random")
        # Pipeline settings are named "<step>__<setting>", so "max_depth" becomes
        # "model__max_depth" to reach the estimator inside the pipeline.
        grid = {f"{MODEL_STEP}__{key}": values for key, values in self.param_grid.items()}
        # Settings that both search types use, so they are written once.
        search_args = dict(
            cv=self._cv(), scoring=self.scoring, n_jobs=-1  # n_jobs=-1: use every CPU core
        )

        if method == "grid":
            # Grid search tries every combination in the grid.
            search: Union[GridSearchCV, RandomizedSearchCV] = GridSearchCV(
                self.pipeline, grid, **search_args
            )
        elif method == "random":
            # Random search tries n_iter combinations, but never more than the grid holds.
            n_candidates = int(np.prod([len(values) for values in grid.values()]))
            n_iter = min(int(tuning.get("n_iter", 10)), n_candidates)
            search = RandomizedSearchCV(
                self.pipeline,
                grid,
                n_iter=n_iter,
                random_state=self.random_state,
                **search_args,
            )
        else:
            raise ValueError(f"Unknown tuning method '{method}'. Use 'grid' or 'random'.")

        search.fit(X_train, y_train)
        # refit=True (default): best_estimator_ is refitted on all training rows.
        self.pipeline = search.best_estimator_
        # Remember the chosen settings, without the "model__" prefix.
        self.best_params_ = {
            key.removeprefix(f"{MODEL_STEP}__"): value
            for key, value in search.best_params_.items()
        }
        logger.info(
            "%s tuning (%s) best %s=%.4f with %s",
            self.name,
            method,
            self.scoring,
            search.best_score_,
            self.best_params_,
        )

    # ------------------------------------------------------------------ #
    # Prediction and scoring
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the class of each row."""
        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities (one column per class)."""
        return self.pipeline.predict_proba(X)

    def cross_validate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Cross-validate on the training data to check bias and variance.

        The pipeline is cloned, so the fitted model is left untouched.

        Returns:
            Dict with ``train_score``, ``cv_score`` and ``cv_std``. A train
            score far above the CV score suggests overfitting; both low and
            close together suggests underfitting.
        """
        # clone() makes a fresh unfitted copy, so each fold trains from scratch.
        # return_train_score=True also scores each fold's training rows.
        results = cross_validate(
            clone(self.pipeline),
            X,
            y,
            cv=self._cv(),
            scoring=self.scoring,
            return_train_score=True,
            n_jobs=-1,
        )
        # Average over the folds. The standard deviation shows how much the score varies.
        return {
            "train_score": float(np.mean(results["train_score"])),
            "cv_score": float(np.mean(results["test_score"])),
            "cv_std": float(np.std(results["test_score"])),
        }

    def feature_importances(self) -> Optional[pd.Series]:
        """Importance of each transformed feature, or ``None`` if unsupported."""
        # Subclasses that have built-in importances override this.
        return None

    def feature_names(self) -> List[str]:
        """Names of the columns the estimator sees (after transformation)."""
        return list(self.pipeline.named_steps[TRANSFORM_STEP].get_feature_names_out())

    # ------------------------------------------------------------------ #
    # Saving
    # ------------------------------------------------------------------ #
    def save(self, path: Union[str, Path], archive: bool = True) -> Path:
        """Save the fitted pipeline with joblib and return the path.

        If ``archive`` is True and ``path`` already exists, the previous file
        is moved to ``<parent>/archive/<stem>_<timestamp><suffix>`` first.
        """
        # Accept a text path or a Path, and make sure the folder exists.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the old model instead of overwriting it, named with the time it was replaced.
        if archive and path.exists():
            archive_dir = path.parent / "archive"
            archive_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archived_path = archive_dir / f"{path.stem}_{timestamp}{path.suffix}"
            shutil.move(str(path), str(archived_path))
            logger.info("Archived previous %s to %s.", self.name, archived_path)
        # joblib saves the whole pipeline, so the saved model also holds the transformation.
        joblib.dump(self.pipeline, path)
        logger.info("Saved %s to %s.", self.name, path)
        return path

    @staticmethod
    def load(path: Union[str, Path]) -> Pipeline:
        """Load a saved pipeline (it can ``predict`` on raw split features)."""
        # A static method needs no object: call it as BaseModel.load(path).
        return joblib.load(path)
