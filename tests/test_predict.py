import json

import numpy as np
import pytest

from src import config
from src.predict import InputValidationError, load_model, main, predict_record, read_record
from mltoolkit.utils import save_artifact


def test_valid_record_returns_positive_price(tiny_bundle, one_house):
    bundle, _ = tiny_bundle
    out = predict_record(one_house, bundle)
    assert out["predicted_price"] > 0
    assert out["predicted_price"] == pytest.approx(np.expm1(out["predicted_log_price"]), rel=1e-5)
    assert out["price_per_sqft"] == pytest.approx(out["predicted_price"] / one_house["GrLivArea"], rel=1e-3)


def test_prediction_matches_pipeline(tiny_bundle, houses, one_house):
    bundle, _ = tiny_bundle
    X, _ = houses
    out = predict_record(one_house, bundle)
    assert out["predicted_log_price"] == pytest.approx(bundle["pipeline"].predict(X.iloc[[0]])[0], abs=1e-6)


def test_missing_required_field(tiny_bundle, one_house):
    bundle, _ = tiny_bundle
    one_house.pop("Neighborhood")
    with pytest.raises(InputValidationError, match="Neighborhood"):
        predict_record(one_house, bundle)


def test_non_numeric_area_rejected(tiny_bundle, one_house):
    bundle, _ = tiny_bundle
    one_house["GrLivArea"] = "big"
    with pytest.raises(InputValidationError, match="numeric"):
        predict_record(one_house, bundle)


def test_minimal_record_with_only_required_fields(tiny_bundle):
    bundle, _ = tiny_bundle
    rec = {"GrLivArea": 1500, "OverallQual": 6, "Neighborhood": "NAmes", "YearBuilt": 1970, "YrSold": 2008}
    out = predict_record(rec, bundle)
    assert out["predicted_price"] > 0


def test_extrapolation_and_unseen_category_warn(tiny_bundle, one_house):
    bundle, _ = tiny_bundle
    one_house["GrLivArea"] = 6000
    one_house["Neighborhood"] = "Atlantis"
    warnings = " ".join(predict_record(one_house, bundle)["warnings"])
    assert "outside the training range" in warnings and "not seen in training" in warnings


def test_read_and_load_errors(tmp_path):
    with pytest.raises(InputValidationError):
        read_record(None, "not json")
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    save_artifact(["wrong"], bad)
    with pytest.raises(RuntimeError):
        load_model(bad)


def test_cli(tiny_bundle, one_house, tmp_path, capsys):
    _, path = tiny_bundle
    f = tmp_path / "house.json"
    f.write_text(json.dumps(one_house))
    assert main(["--input", str(f), "--model", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["predicted_price"] > 0
    assert main(["--json", '{"GrLivArea": 1500}', "--model", str(path)]) == 1


@pytest.mark.skipif(not config.MODEL_PATH.is_file(), reason="trained model not present")
def test_saved_model_scores_example():
    out = predict_record(read_record(str(config.ROOT / "data/sample/example_input.json")), load_model())
    assert 50_000 < out["predicted_price"] < 800_000
