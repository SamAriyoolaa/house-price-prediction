"""Preprocessing pipeline, fitted on training folds only.

features -> lot frontage imputation -> neighborhood $/sqft + tiers -> column transformer -> model

Column transformer:
* numeric: median imputation -> log1p of right-skewed columns (learned) -> StandardScaler.
  Scaling matters for Ridge/Lasso/polynomial models; trees are unaffected.
* nominal categoricals: most-frequent imputation -> one-hot with min_frequency=10. Levels seen
  fewer than 10 times in training (e.g. neighborhoods Blueste, NPkVill) are pooled into one
  "infrequent" column, and unseen levels at inference map to it instead of failing.
* polynomial variant: degree-2 terms (squares + pairwise interactions) for 10 key numeric
  features; everything else enters linearly.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from . import config
from .features import (ENGINEERED_NUMERIC, NEIGHBORHOOD_CATEGORICAL, NEIGHBORHOOD_NUMERIC, ORDINAL_MAPS,
                       HouseFeatureEngineer, LotFrontageImputer, NeighborhoodPriceEncoder, SkewLogTransformer)
from mltoolkit.utils import onehot_name_combiner

POLY_FEATURES = ["OverallQual", "total_sf", "GrLivArea", "house_age", "total_bathrooms", "GarageCars",
                 "KitchenQual", "ExterQual", "nbhd_price_per_sqft", "log_nbhd_implied_price"]


def model_columns() -> tuple[list[str], list[str]]:
    drop = set(config.DROP_FEATURES)
    ordinal = [c for c in ORDINAL_MAPS if c not in drop]
    numeric = ([c for c in config.NUMERIC_FEATURES if c not in drop] + ordinal
               + ENGINEERED_NUMERIC + NEIGHBORHOOD_NUMERIC)
    categorical = [c for c in config.CATEGORICAL_FEATURES if c not in drop and c not in ORDINAL_MAPS]
    return numeric, categorical + NEIGHBORHOOD_CATEGORICAL


def _numeric_branch():
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("skew", SkewLogTransformer()),
                     ("scale", StandardScaler())])


def _categorical_branch():
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                              sparse_output=False, feature_name_combiner=onehot_name_combiner))])


def build_encoder(poly: bool = False) -> ColumnTransformer:
    numeric, categorical = model_columns()
    branches = []
    if poly:
        linear_numeric = [c for c in numeric if c not in POLY_FEATURES]
        branches.append(("poly", Pipeline([("num", _numeric_branch()),
                                           ("poly", PolynomialFeatures(degree=2, include_bias=False))]), POLY_FEATURES))
    else:
        linear_numeric = numeric
    branches += [("num", _numeric_branch(), linear_numeric), ("cat", _categorical_branch(), categorical)]
    return ColumnTransformer(branches, remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")


def build_pipeline(model, poly: bool = False) -> Pipeline:
    return Pipeline([
        ("features", HouseFeatureEngineer(drop=config.DROP_FEATURES)),
        ("lot_frontage", LotFrontageImputer()),
        ("neighborhood", NeighborhoodPriceEncoder(smoothing=config.NEIGHBORHOOD_SMOOTHING,
                                                  n_tiers=config.NEIGHBORHOOD_TIERS,
                                                  random_state=config.RANDOM_STATE)),
        ("encode", build_encoder(poly=poly)),
        ("model", model),
    ])


def transformed_feature_names(fitted_pipeline) -> list[str]:
    return list(fitted_pipeline.named_steps["encode"].get_feature_names_out())
