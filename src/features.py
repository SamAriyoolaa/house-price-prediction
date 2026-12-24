"""Feature engineering for house prices.

Three transformers, all used inside the Pipeline:

* HouseFeatureEngineer (stateless): structural absences -> 'None', ordinal quality/condition
  scales -> numbers, and domain features (age, total area, bathrooms, ...).
* LotFrontageImputer (learned): median lot frontage per neighborhood, from training rows only.
* NeighborhoodPriceEncoder (learned from the target): smoothed median price per square foot per
  neighborhood, pooled into price tiers. Training rows are encoded out-of-fold (cross-fitting)
  so no house ever sees its own price, which would leak the target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold

from . import config

QUALITY = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
ORDINAL_MAPS = {
    **{c: QUALITY for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual",
                            "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]},
    "BsmtExposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0},
    "BsmtFinType1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "BsmtFinType2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "GarageFinish": {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0},
    "Functional": {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0},
    "LandSlope": {"Gtl": 2, "Mod": 1, "Sev": 0},
    "LotShape": {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0},
    "PavedDrive": {"Y": 2, "P": 1, "N": 0},
    "CentralAir": {"Y": 1, "N": 0},
}
ENGINEERED_NUMERIC = [
    "house_age", "years_since_remodel", "is_remodeled", "total_sf", "total_bathrooms", "total_porch_sf",
    "has_garage", "has_basement", "has_fireplace", "has_pool", "has_2nd_floor", "quality_x_area",
]
NEIGHBORHOOD_NUMERIC = ["nbhd_price_per_sqft", "log_nbhd_implied_price"]
NEIGHBORHOOD_CATEGORICAL = ["nbhd_tier"]


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless domain features.

    * house_age = YrSold - YearBuilt; years_since_remodel = YrSold - YearRemodAdd (floored at 0).
    * total_sf = basement + 1st + 2nd floor area; total_bathrooms counts half baths as 0.5.
    * total_porch_sf sums deck and porch areas; has_* flags mark presence of a feature.
    * quality_x_area = OverallQual x GrLivArea (quality is worth more on a bigger house).
    * Ordinal quality/condition/finish scales are mapped to integers that preserve their order;
      they are not one-hot encoded because the order carries the information.
    """

    def __init__(self, drop: list[str] | None = None):
        self.drop = drop

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HouseFeatureEngineer expects a pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HouseFeatureEngineer expects a pandas DataFrame.")
        X = X.copy()
        for col in config.NONE_MEANS_ABSENT:
            if col in X:
                X[col] = X[col].astype(object).where(X[col].notna(), "None")
        if "MSSubClass" in X:
            X["MSSubClass"] = X["MSSubClass"].map(lambda v: v if pd.isna(v) else str(int(float(v))))
        for col, mapping in ORDINAL_MAPS.items():
            if col in X:
                X[col] = X[col].map(mapping).astype(float)  # unknown level -> NaN -> imputed
        num = lambda c: pd.to_numeric(X[c], errors="coerce")  # noqa: E731
        X["house_age"] = (num("YrSold") - num("YearBuilt")).clip(lower=0)
        X["years_since_remodel"] = (num("YrSold") - num("YearRemodAdd")).clip(lower=0)
        X["is_remodeled"] = (num("YearRemodAdd") > num("YearBuilt")).astype(int)
        X["total_sf"] = num("TotalBsmtSF").fillna(0) + num("1stFlrSF").fillna(0) + num("2ndFlrSF").fillna(0)
        X["total_bathrooms"] = (num("FullBath").fillna(0) + 0.5 * num("HalfBath").fillna(0)
                                + num("BsmtFullBath").fillna(0) + 0.5 * num("BsmtHalfBath").fillna(0))
        X["total_porch_sf"] = sum(num(c).fillna(0) for c in
                                  ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"])
        X["has_garage"] = (num("GarageCars").fillna(0) > 0).astype(int)
        X["has_basement"] = (num("TotalBsmtSF").fillna(0) > 0).astype(int)
        X["has_fireplace"] = (num("Fireplaces").fillna(0) > 0).astype(int)
        X["has_pool"] = (num("PoolArea").fillna(0) > 0).astype(int)
        X["has_2nd_floor"] = (num("2ndFlrSF").fillna(0) > 0).astype(int)
        X["quality_x_area"] = num("OverallQual") * num("GrLivArea")
        if self.drop:
            X = X.drop(columns=[c for c in self.drop if c in X.columns])
        return X

    def get_feature_names_out(self, input_features=None):
        drop = set(self.drop or [])
        return np.asarray([c for c in list(self.feature_names_in_) + ENGINEERED_NUMERIC if c not in drop], dtype=object)


class LotFrontageImputer(BaseEstimator, TransformerMixin):
    """Fill LotFrontage with the training median of the same neighborhood (global median fallback)."""

    def fit(self, X: pd.DataFrame, y=None):
        lf = pd.to_numeric(X["LotFrontage"], errors="coerce")
        self.global_median_ = float(lf.median())
        self.by_neighborhood_ = lf.groupby(X["Neighborhood"]).median().dropna().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        lf = pd.to_numeric(X["LotFrontage"], errors="coerce")
        fill = X["Neighborhood"].map(self.by_neighborhood_).astype(float).fillna(self.global_median_)
        X["LotFrontage"] = lf.fillna(fill)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object) if input_features is not None else None


class NeighborhoodPriceEncoder(BaseEstimator, TransformerMixin):
    """Neighborhood price per square foot (smoothed) and pooled price tiers.

    For each neighborhood: median of SalePrice / GrLivArea over training houses, shrunk toward the
    global median with `smoothing` pseudo-houses, so a neighborhood with 2 sales is mostly the global
    value and one with 200 sales is mostly its own. Neighborhoods are then pooled into `n_tiers`
    price tiers (quantiles of the smoothed value), which merges small neighborhoods with similar ones.

    Outputs: nbhd_price_per_sqft, log_nbhd_implied_price (= log(price_per_sqft x GrLivArea)), nbhd_tier.
    `y` is log1p(SalePrice) (the modelling target), converted back to dollars internally.
    """

    def __init__(self, smoothing: float = 10.0, n_tiers: int = 5, n_splits: int = 5, random_state: int = 42):
        self.smoothing = smoothing
        self.n_tiers = n_tiers
        self.n_splits = n_splits
        self.random_state = random_state

    @staticmethod
    def _stats(X, y, smoothing):
        ppsf = np.expm1(np.asarray(y, dtype=float)) / pd.to_numeric(X["GrLivArea"], errors="coerce").to_numpy()
        ppsf = pd.Series(ppsf, index=X.index)
        glob = float(ppsf.median())
        grp = ppsf.groupby(X["Neighborhood"])
        med, cnt = grp.median(), grp.size()
        smoothed = (cnt * med + smoothing * glob) / (cnt + smoothing)
        return glob, smoothed.to_dict()

    def _tiers(self, smoothed: dict, glob: float):
        values = np.array(list(smoothed.values()) + [glob])
        edges = np.unique(np.quantile(values, np.linspace(0, 1, self.n_tiers + 1)))
        return edges

    def _encode(self, X, glob, smoothed, edges):
        out = X.copy()
        ppsf = X["Neighborhood"].map(smoothed).astype(float).fillna(glob)
        out["nbhd_price_per_sqft"] = ppsf
        area = pd.to_numeric(X["GrLivArea"], errors="coerce")
        out["log_nbhd_implied_price"] = np.log1p(ppsf * area)
        tier = np.clip(np.searchsorted(edges, ppsf.to_numpy(), side="right"), 1, len(edges) - 1)
        out["nbhd_tier"] = [f"tier_{t}" for t in tier]
        return out

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise ValueError("NeighborhoodPriceEncoder needs the target y to fit.")
        self.global_ppsf_, self.neighborhood_ppsf_ = self._stats(X, y, self.smoothing)
        self.tier_edges_ = self._tiers(self.neighborhood_ppsf_, self.global_ppsf_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._encode(X, self.global_ppsf_, self.neighborhood_ppsf_, self.tier_edges_)

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        """Cross-fitted encoding for the training rows (no row sees its own price)."""
        self.fit(X, y)
        y = np.asarray(y, dtype=float)
        parts = []
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, va in kf.split(X):
            glob, smoothed = self._stats(X.iloc[tr], y[tr], self.smoothing)
            parts.append(self._encode(X.iloc[va], glob, smoothed, self.tier_edges_))
        return pd.concat(parts).loc[X.index]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(input_features) + NEIGHBORHOOD_NUMERIC + NEIGHBORHOOD_CATEGORICAL, dtype=object)


class SkewLogTransformer(BaseEstimator, TransformerMixin):
    """log1p-transform numeric columns that are right-skewed (|skew| > threshold) in the training data."""

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        skew = X.skew(numeric_only=True)
        self.columns_ = [c for c in skew.index if skew[c] > self.threshold and X[c].min() >= 0]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.columns_:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
