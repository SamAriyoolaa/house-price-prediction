"""Predict the sale price of a single house with the saved pipeline.

The saved bundle contains the full scikit-learn Pipeline (feature engineering, lot frontage
imputation, neighborhood price encoding, encoding, scaling and the model), so the record goes
through exactly the transformations used in training. The model predicts log1p(price); the
script returns dollars.

Examples:
    python -m src.predict --input data/sample/example_input.json
    python -m src.predict --json '{"field": "value", ...}'
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from mltoolkit.utils import load_artifact


class InputValidationError(ValueError):
    """Raised when a record does not satisfy the model's input schema."""


def load_model(path: str | Path = config.MODEL_PATH) -> dict:
    bundle = load_artifact(path)
    if not isinstance(bundle, dict) or not {"pipeline", "metadata"} <= set(bundle):
        raise RuntimeError(f"{path} is not a valid model bundle (expected pipeline, metadata).")
    return bundle


def read_record(input_path: str | None = None, json_text: str | None = None) -> dict:
    if bool(input_path) == bool(json_text):
        raise InputValidationError("Provide exactly one of --input (file) or --json (string).")
    if input_path:
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        json_text = path.read_text(encoding="utf-8")
    try:
        record = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise InputValidationError(f"Input is not valid JSON: {exc}") from exc
    if isinstance(record, list) and len(record) == 1:
        record = record[0]
    if not isinstance(record, dict):
        raise InputValidationError("Input must be a single JSON object (one record).")
    return record


def validate_record(record: dict, schema: dict) -> tuple[pd.DataFrame, list[str]]:
    """Check required fields, types and known categories; return a one-row DataFrame and warnings."""
    warnings: list[str] = []
    numeric, categorical = schema["numeric"], schema["categorical"]
    known = set(numeric) | set(categorical)
    unknown = sorted(set(record) - known - set(getattr(config, "IGNORED_INPUT_FIELDS", [])))
    if unknown:
        warnings.append(f"Ignoring unknown fields: {unknown}")
    missing_required = [f for f in schema["required"] if record.get(f) in (None, "")]
    if missing_required:
        raise InputValidationError(f"Missing required field(s): {missing_required}")

    row: dict[str, Any] = {}
    for col, rng in numeric.items():
        val = record.get(col)
        if val is None or val == "":
            row[col] = float("nan")
            continue
        if isinstance(val, bool):
            raise InputValidationError(f"Field '{col}' must be numeric, got a boolean.")
        try:
            num = float(val)
        except (TypeError, ValueError):
            raise InputValidationError(f"Field '{col}' must be numeric, got {val!r}.") from None
        if math.isinf(num):
            raise InputValidationError(f"Field '{col}' must be finite.")
        if not math.isnan(num) and (num < rng["min"] or num > rng["max"]):
            warnings.append(f"'{col}'={num} is outside the training range [{rng['min']}, {rng['max']}]; "
                            "the prediction is an extrapolation.")
        row[col] = num
    for col, levels in categorical.items():
        val = record.get(col)
        if val is None or val == "":
            row[col] = float("nan")
            continue
        val = str(val)
        if val not in levels:
            warnings.append(f"'{col}'='{val}' was not seen in training; it is encoded as an unknown category.")
        row[col] = val
    return pd.DataFrame([row]), warnings


def predict_record(record: dict, bundle: dict | None = None) -> dict:
    bundle = bundle or load_model()
    frame, warnings = validate_record(record, bundle["metadata"]["schema"])
    log_price = float(bundle["pipeline"].predict(frame)[0])
    price = float(np.expm1(log_price))
    area = frame["GrLivArea"].iloc[0]
    return {
        "predicted_price": round(price, 2),
        "predicted_log_price": round(log_price, 6),
        "price_per_sqft": round(price / area, 2) if area and area > 0 else None,
        "model": bundle["metadata"]["model_name"],
        "warnings": warnings,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Predict the sale price of one house.")
    parser.add_argument("--input", help="path to a JSON file holding one record")
    parser.add_argument("--json", help="the record as a JSON string")
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="path to the saved model bundle")
    args = parser.parse_args(argv)
    try:
        record = read_record(args.input, args.json)
        result = predict_record(record, load_model(args.model))
    except (InputValidationError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
