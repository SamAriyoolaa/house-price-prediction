"""Fixtures built from the 120-row sample shipped in data/sample (the full dataset is not needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data  # noqa: E402

SAMPLE = ROOT / "data" / "sample" / "house_sample_120.csv"


@pytest.fixture
def raw_sample():
    return data.load_raw(SAMPLE)


@pytest.fixture
def houses():
    return data.load_dataset(SAMPLE)


@pytest.fixture
def one_house(raw_sample):
    row = raw_sample.drop(columns=[config.TARGET]).iloc[0].to_dict()
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v))
            for k, v in row.items()}


@pytest.fixture
def tiny_bundle(houses, tmp_path):
    from sklearn.linear_model import Ridge

    from src.preprocessing import build_pipeline
    from src.train import raw_schema
    from mltoolkit.utils import save_artifact

    X, y = houses
    pipe = build_pipeline(Ridge(alpha=10.0)).fit(X, y)
    bundle = {"pipeline": pipe, "metadata": {"model_name": "test-ridge", "schema": raw_schema(X)}}
    path = tmp_path / "model.joblib"
    save_artifact(bundle, path)
    return bundle, path
