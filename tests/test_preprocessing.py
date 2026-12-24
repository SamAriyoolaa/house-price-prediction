import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src import config, data
from src.preprocessing import POLY_FEATURES, build_pipeline, model_columns


def test_load_raw_keeps_literal_none_category(raw_sample):
    assert "None" in set(raw_sample["MasVnrType"].dropna())   # 'None' = no veneer, not missing
    assert raw_sample["LotFrontage"].isna().any()              # 'NA' = genuinely missing


def test_load_raw_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_raw(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        data.load_raw(bad)


def test_clean_rules(raw_sample):
    df = raw_sample.copy()
    df.loc[df.index[0], "GrLivArea"] = 5000
    df.loc[df.index[1], "BsmtQual"] = np.nan
    out = data.clean(df)
    assert (out["GrLivArea"] <= config.MAX_LIVING_AREA).all()
    assert len(out) == len(df) - 1
    assert out["BsmtQual"].isna().sum() == 0      # structural NA -> 'None'
    assert out["MSSubClass"].map(type).eq(str).all()


def test_clean_rejects_bad_prices(raw_sample):
    df = raw_sample.copy()
    df.loc[df.index[0], config.TARGET] = 0
    with pytest.raises(ValueError, match="SalePrice"):
        data.clean(df)


def test_target_is_log_price(houses, raw_sample):
    _, y = houses
    assert np.allclose(np.expm1(y).median(), raw_sample[config.TARGET].median(), rtol=0.05)


def test_pipeline_output_complete_and_numeric(houses):
    X, y = houses
    pipe = build_pipeline(Ridge()).fit(X, y)
    Z = pipe[:-1].transform(X)
    assert not Z.isna().any().any()
    assert Z.columns.is_unique
    assert all(np.issubdtype(t, np.number) for t in Z.dtypes)
    numeric, _ = model_columns()
    assert set(numeric) <= set(Z.columns)


def test_pipeline_handles_unseen_and_missing_values(houses):
    X, y = houses
    pipe = build_pipeline(Ridge()).fit(X, y)
    new = X.head(3).copy()
    new["Neighborhood"] = "Atlantis"
    new["Exterior1st"] = "Spaceship"
    new.loc[new.index[0], ["LotFrontage", "GarageCars", "KitchenQual"]] = [np.nan, np.nan, np.nan]
    pred = pipe.predict(new)
    assert np.isfinite(pred).all()


def test_polynomial_pipeline_adds_interactions(houses):
    X, y = houses
    lin = build_pipeline(Ridge()).fit(X, y)
    poly = build_pipeline(Ridge(), poly=True).fit(X, y)
    n_lin = lin[:-1].transform(X).shape[1]
    n_poly = poly[:-1].transform(X).shape[1]
    k = len(POLY_FEATURES)
    assert n_poly == n_lin + k * (k + 1) // 2   # squares + pairwise interactions added


def test_test_rows_use_training_statistics(houses):
    X, y = houses
    tr, te = X.iloc[:90], X.iloc[90:]
    pipe = build_pipeline(Ridge()).fit(tr, y.iloc[:90])
    enc = pipe.named_steps["neighborhood"]
    encoded = enc.transform(pipe.named_steps["lot_frontage"].transform(pipe.named_steps["features"].transform(te)))
    expected = te["Neighborhood"].map(enc.neighborhood_ppsf_).fillna(enc.global_ppsf_)
    assert np.allclose(encoded["nbhd_price_per_sqft"], expected)
