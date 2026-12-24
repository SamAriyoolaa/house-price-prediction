import numpy as np
import pandas as pd
import pytest

from src.features import (HouseFeatureEngineer, LotFrontageImputer, NeighborhoodPriceEncoder,
                          SkewLogTransformer)


def engineer(df, drop=None):
    fe = HouseFeatureEngineer(drop=drop)
    return fe.fit(df).transform(df)


def test_ordinal_scales_preserve_order(houses):
    X, _ = houses
    df = X.head(4).copy()
    df["ExterQual"] = ["Ex", "Gd", "TA", "Fa"]
    df["BsmtQual"] = [np.nan, "Gd", "Po", "Unknown"]   # NaN = no basement, Unknown = bad input
    out = engineer(df)
    assert out["ExterQual"].tolist() == [5, 4, 3, 2]
    assert out["BsmtQual"].iloc[0] == 0          # structural absence -> 'None' -> 0
    assert out["BsmtQual"].iloc[2] == 1
    assert np.isnan(out["BsmtQual"].iloc[3])      # unknown level -> NaN -> imputed later


def test_domain_features(houses):
    X, _ = houses
    row = X.head(1).copy()
    row[["YearBuilt", "YearRemodAdd", "YrSold"]] = [1990, 2000, 2008]
    row[["TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "GrLivArea", "OverallQual"]] = [800, 900, 700, 1600, 7]
    row[["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"]] = [2, 1, 1, 0]
    row[["GarageCars", "Fireplaces", "PoolArea"]] = [2, 0, 0]
    out = engineer(row).iloc[0]
    assert out["house_age"] == 18
    assert out["years_since_remodel"] == 8
    assert out["is_remodeled"] == 1
    assert out["total_sf"] == 2400
    assert out["total_bathrooms"] == pytest.approx(3.5)
    assert (out["has_garage"], out["has_fireplace"], out["has_pool"], out["has_2nd_floor"]) == (1, 0, 0, 1)
    assert out["quality_x_area"] == 7 * 1600


def test_age_is_never_negative(houses):
    X, _ = houses
    row = X.head(1).copy()
    row[["YearBuilt", "YrSold"]] = [2010, 2009]   # sold before completion
    assert engineer(row).iloc[0]["house_age"] == 0


def test_drop_and_names(houses):
    X, _ = houses
    fe = HouseFeatureEngineer(drop=["Street", "GarageArea"]).fit(X)
    out = fe.transform(X)
    assert "Street" not in out and "GarageArea" not in out
    assert list(fe.get_feature_names_out()) == list(out.columns)


def test_lot_frontage_imputer_uses_neighborhood_median():
    train = pd.DataFrame({"Neighborhood": ["A", "A", "A", "B", "B"], "LotFrontage": [50, 60, np.nan, 100, 120]})
    imp = LotFrontageImputer().fit(train)
    test = pd.DataFrame({"Neighborhood": ["A", "B", "Z"], "LotFrontage": [np.nan, np.nan, np.nan]})
    out = imp.transform(test)["LotFrontage"].tolist()
    assert out == [55.0, 110.0, 80.0]   # unseen neighborhood Z -> global training median (50,60,100,120)


def toy_market():
    # neighborhood N1: 40 houses at $100/sqft, N2: 40 at $200/sqft, N3: one house at $1,000/sqft
    rows = [("N1", 1000, 100_000)] * 40 + [("N2", 1000, 200_000)] * 40 + [("N3", 1000, 1_000_000)]
    df = pd.DataFrame(rows, columns=["Neighborhood", "GrLivArea", "price"])
    return df[["Neighborhood", "GrLivArea"]], np.log1p(df["price"])


def test_neighborhood_encoder_smoothing_and_unseen():
    X, y = toy_market()
    enc = NeighborhoodPriceEncoder(smoothing=10, n_tiers=3).fit(X, y)
    glob = enc.global_ppsf_
    assert enc.neighborhood_ppsf_["N1"] == pytest.approx((40 * 100 + 10 * glob) / 50)
    # a single sale is shrunk most of the way to the global value
    assert enc.neighborhood_ppsf_["N3"] == pytest.approx((1 * 1000 + 10 * glob) / 11)
    out = enc.transform(pd.DataFrame({"Neighborhood": ["Unseen"], "GrLivArea": [1500]}))
    assert out["nbhd_price_per_sqft"].iloc[0] == pytest.approx(glob)
    assert out["log_nbhd_implied_price"].iloc[0] == pytest.approx(np.log1p(glob * 1500))
    assert set(enc.transform(X)["nbhd_tier"]) <= {f"tier_{i}" for i in range(1, 4)}


def test_neighborhood_encoder_cross_fits_training_rows():
    X, y = toy_market()
    enc = NeighborhoodPriceEncoder(smoothing=10, n_tiers=3, n_splits=5, random_state=0)
    train_enc = enc.fit_transform(X, y)
    n3_train = train_enc.loc[X["Neighborhood"] == "N3", "nbhd_price_per_sqft"].iloc[0]
    n3_full = enc.transform(X).loc[X["Neighborhood"] == "N3", "nbhd_price_per_sqft"].iloc[0]
    # out-of-fold: the lone N3 house never sees its own $1,000/sqft price
    assert n3_train < n3_full
    # N3 is absent from the other folds, so it falls back to that fold's global median ($100-$200)
    assert 100 - 1e-6 <= n3_train <= 200 + 1e-6


def test_neighborhood_encoder_requires_target():
    X, _ = toy_market()
    with pytest.raises(ValueError):
        NeighborhoodPriceEncoder().fit(X)


def test_skew_log_only_transforms_skewed_columns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"skewed": rng.lognormal(0, 1.2, 500), "symmetric": rng.normal(10, 1, 500)})
    t = SkewLogTransformer().fit(df)
    assert t.columns_ == ["skewed"]
    out = t.transform(df)
    assert np.allclose(out["skewed"], np.log1p(df["skewed"]))
    assert np.allclose(out["symmetric"], df["symmetric"])
