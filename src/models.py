"""Regression models, search spaces and ensembles.

Every model predicts log1p(SalePrice). Search spaces are small and documented; tuning uses
5-fold (shuffled) CV scored by RMSE on the log price.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from xgboost import XGBRegressor

from . import config
from .preprocessing import build_pipeline, transformed_feature_names


@dataclass
class ModelSpec:
    name: str
    factory: Callable[[], object]
    param_grid: dict = field(default_factory=dict)
    search: str = "grid"
    n_iter: int = 10
    poly: bool = False
    is_ensemble: bool = False

    def build(self):
        est = self.factory()
        return est if self.is_ensemble else build_pipeline(est, poly=self.poly)


COMPLEXITY = {"Linear Regression": 0, "Ridge": 0, "Lasso": 0, "Polynomial": 1, "Random Forest": 2,
              "XGBoost": 2, "Average Ensemble": 3, "Stacking": 4}


def complexity_rank(name: str) -> int:
    return next((r for p, r in COMPLEXITY.items() if name.startswith(p)), 9)


def get_model_specs(fitted: dict) -> list[ModelSpec]:
    """`fitted` is filled by the training loop; ensembles reuse the tuned base pipelines."""
    def base(names):
        return [(n.split()[0].lower(), clone(fitted[n])) for n in names]

    ensemble_members = ["Ridge", "Lasso", "Random Forest", "XGBoost"]
    return [
        ModelSpec("Linear Regression", LinearRegression),
        ModelSpec("Ridge", lambda: Ridge(random_state=config.RANDOM_STATE),
                  {"model__alpha": list(np.logspace(-1, 3, 13))}),
        ModelSpec("Lasso", lambda: Lasso(max_iter=50000, random_state=config.RANDOM_STATE),
                  {"model__alpha": list(np.logspace(-4.5, -1.5, 13))}),
        ModelSpec("Polynomial (degree 2) + Ridge", lambda: Ridge(random_state=config.RANDOM_STATE),
                  {"model__alpha": list(np.logspace(0, 3.5, 12))}, poly=True),
        ModelSpec("Random Forest", lambda: RandomForestRegressor(n_estimators=400, n_jobs=1,
                                                                 random_state=config.RANDOM_STATE),
                  {"model__max_features": [0.2, 0.33, 0.5, "sqrt"], "model__min_samples_leaf": [1, 2, 4],
                   "model__max_depth": [None, 20, 30]}, search="random", n_iter=10),
        ModelSpec("XGBoost", lambda: XGBRegressor(tree_method="hist", n_jobs=1, random_state=config.RANDOM_STATE),
                  {"model__n_estimators": [600, 1000, 1500], "model__learning_rate": [0.02, 0.03, 0.05],
                   "model__max_depth": [2, 3, 4], "model__subsample": [0.7, 0.85],
                   "model__colsample_bytree": [0.3, 0.5, 0.7], "model__min_child_weight": [1, 3, 5],
                   "model__reg_lambda": [1.0, 5.0]}, search="random", n_iter=15),
        ModelSpec("Average Ensemble (Ridge, Lasso, RF, XGBoost)",
                  lambda: VotingRegressor(base(ensemble_members), n_jobs=1), is_ensemble=True),
        ModelSpec("Stacking (Ridge, Lasso, RF, XGBoost -> linear)",
                  lambda: StackingRegressor(base(ensemble_members), final_estimator=LinearRegression(positive=True),
                                            cv=5, n_jobs=1), is_ensemble=True),
    ]


def native_importance(model) -> pd.Series | None:
    """Gain/impurity importance for tree pipelines, |coefficient| for linear pipelines."""
    if not hasattr(model, "named_steps"):
        return None
    est = model.named_steps["model"]
    names = transformed_feature_names(model)
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=names).sort_values(ascending=False)
    if hasattr(est, "coef_"):
        return pd.Series(np.abs(est.coef_), index=names).sort_values(ascending=False)
    return None
