"""Data download, loading, validation and deterministic cleaning (no learned statistics here)."""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from mltoolkit.utils import ensure_dir, get_logger

log = get_logger(config.PROJECT_NAME)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    """Fetch the Kaggle House Prices train.csv from a public GitHub mirror (Kaggle needs a login).

    The official source is the Kaggle competition page (config.OFFICIAL_URL); if you download
    train.csv from Kaggle yourself, save it as data/raw/train.csv and the checksum will match.
    """
    path = config.RAW_DATA
    if path.is_file() and not force:
        log.info("Data already present at %s", path)
        return path
    ensure_dir(path.parent)
    try:
        urllib.request.urlretrieve(config.DATA_URL, path)
    except Exception as exc:
        raise RuntimeError(f"Download failed ({exc}). Get train.csv from {config.OFFICIAL_URL} "
                           f"and save it as {path}.") from exc
    if sha256(path) != config.DATA_SHA256:
        log.warning("Checksum differs from the file used for the reported results.")
    return path


def load_raw(path: str | Path = config.RAW_DATA) -> pd.DataFrame:
    """Read the CSV keeping the literal string 'None' (e.g. MasVnrType = no veneer) as a category.

    pandas would otherwise turn 'None' into NaN; only 'NA' and blanks are missing markers here.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}. Run `python -m src.data --download` first.")
    df = pd.read_csv(path, keep_default_na=False, na_values=["NA", ""])
    expected = [config.ID_COLUMN, config.TARGET, *config.NUMERIC_FEATURES, *config.CATEGORICAL_FEATURES]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset at {path} is missing expected columns: {missing}")
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    return df


def fill_structural_absence(df: pd.DataFrame) -> pd.DataFrame:
    """NA in basement/garage/pool/fence/alley/fireplace/misc columns means 'no such feature'."""
    df = df.copy()
    for col in config.NONE_MEANS_ABSENT:
        if col in df.columns:
            df[col] = df[col].astype(object).where(df[col].notna(), "None")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic cleaning of the training file.

    * Structural NA -> 'None' (also applied at inference inside the feature transformer).
    * MSSubClass is a code, stored as a string category.
    * Rows outside the applicability domain (GrLivArea > 4,000 sq ft) are removed.
    * Non-positive or missing prices are invalid rows.
    """
    df = fill_structural_absence(df)
    df["MSSubClass"] = df["MSSubClass"].astype("Int64").astype(str).replace("<NA>", np.nan)
    before = len(df)
    df = df[df["GrLivArea"] <= config.MAX_LIVING_AREA]
    if before - len(df):
        log.info("Removed %d houses above %d sq ft (outside the applicability domain)", before - len(df),
                 config.MAX_LIVING_AREA)
    bad = df[config.TARGET].isna() | (df[config.TARGET] <= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have a missing or non-positive SalePrice.")
    return df.reset_index(drop=True)


def load_dataset(path: str | Path = config.RAW_DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw features X and the modelling target y = log1p(SalePrice)."""
    df = clean(load_raw(path))
    X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
    y = np.log1p(df[config.TARGET]).rename("log_SalePrice")
    return X, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download / inspect the house prices dataset.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(force=args.force)
    X, y = load_dataset()
    print(f"{len(X):,} houses, {X.shape[1]} raw features, median price ${np.expm1(y).median():,.0f}")
