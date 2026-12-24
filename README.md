# House Price Prediction

Predict the sale price of a house in Ames, Iowa from its listing attributes, minimising RMSE. The
pipeline handles ordinal quality and condition scales, engineers price-per-square-foot, age and
neighborhood features, compares linear, regularised, polynomial, tree and ensemble models, and ships the
selected model with a validated prediction CLI.

| | |
|---|---|
| **Task** | Regression on `log1p(SalePrice)` (RMSE on the log scale is the Kaggle metric) |
| **Data** | Kaggle *House Prices: Advanced Regression Techniques*, 1,460 sales (1,456 after outlier rule) |
| **Selected model** | Ridge regression (alpha = 21.5) on engineered, log-transformed, standardised features |
| **Test results** | RMSE 0.119 (log) / $18,474, MAE $13,067, MAPE 8.2%, R² 0.91 (log scale) |

## Contents
- [Dataset](#dataset) · [Repository structure](#repository-structure) · [Setup](#setup) · [How to run](#how-to-run)
- [Method](#method) · [Results](#results) · [Key findings](#key-findings) · [Model selection](#model-selection)
- [Deployment](#deployment) · [Assumptions and limitations](#assumptions-and-limitations) · [Author and licence](#author-and-licence)

## Dataset
- **Source:** Kaggle competition *House Prices: Advanced Regression Techniques*,
  <https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data> (`train.csv`); originally
  compiled by Dean De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data*.
- 1,460 sales from 2006-2010, 79 explanatory columns (lot, building, quality and condition ratings,
  rooms, basement, garage, sale type) and the target `SalePrice`. Kaggle's `test.csv` has no prices, so
  evaluation uses a held-out 20% of `train.csv`.
- `python -m src.data --download` fetches a public GitHub mirror of Kaggle's `train.csv` (Kaggle needs a
  login; the mirror has the same 1,460 rows and 81 columns) into `data/raw/` and checks its SHA-256. You can also place Kaggle's `train.csv` there yourself.
- `data/sample/` holds a 120-row sample (used by the tests) and two example inputs.

## Repository structure
```
house-price-prediction/
├── README.md
├── LICENSE                     MIT
├── requirements.txt            pinned versions used for the reported results
├── Makefile                    make data | train | quick | test | predict | notebook
├── pytest.ini
├── .github/workflows/tests.yml CI: unit tests on every push
├── data/
│   ├── raw/                    train.csv (git-ignored; downloaded)
│   ├── processed/
│   └── sample/                 house_sample_120.csv, example_input.json, example_minimal.json
├── notebooks/
│   └── house_price_prediction.ipynb   EDA -> features -> models -> residuals -> drivers (executed)
├── src/
│   ├── config.py               paths, seeds, schema, drop list with reasons, CV and selection settings
│   ├── data.py                 download, load (NA vs "None" handled), deterministic cleaning, log target
│   ├── features.py             HouseFeatureEngineer, LotFrontageImputer, NeighborhoodPriceEncoder, SkewLogTransformer
│   ├── preprocessing.py        Pipeline: features -> lot frontage -> neighborhood encoding -> encode/scale [-> poly] -> model
│   ├── models.py               8 models with search spaces (incl. average ensemble and stacking)
│   ├── evaluate.py             regression metrics, residual diagnostics, learning curves
│   ├── train.py                tuning, K-fold CV, one-SE selection, test evaluation, artifact export
│   └── predict.py              validated single-house prediction (CLI + Python API), returns dollars
├── models/
│   └── house_price_model.joblib   selected pipeline + input schema + metadata
├── reports/
│   ├── metrics_table.csv, cv_fold_metrics.csv, best_params.json, summary.json
│   ├── largest_test_errors.csv, permutation_importance.csv, model_importance_{lasso,xgboost}.csv
│   └── figures/                EDA, model comparison, residual diagnostics, residuals by neighborhood,
│                               learning curves, importance
└── tests/                      test_features.py, test_preprocessing.py, test_predict.py (27 tests)
```

Shared code (EDA tables and plots, importance plots, seeding, logging and artifact I/O) lives in
[ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit), a small package used by all four of my
projects and installed by `requirements.txt`.

## Setup
```bash
git clone https://github.com/SamAriyoolaa/house-price-prediction.git && cd house-price-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10 or newer. Results were produced with Python 3.13 and the pinned versions.

## How to run
| Step | Command | Output |
|---|---|---|
| Download data | `python -m src.data --download` | `data/raw/train.csv` |
| Train and evaluate | `python -m src.train` (about 4 min on 2 cores) | `models/`, `reports/` |
| Smoke run | `python -m src.train --quick` | `reports/quick/` (does not touch the saved model) |
| Unit tests | `pytest -q` | 27 tests; only the bundled sample is needed |
| Predict one house | `python -m src.predict --input data/sample/example_input.json` | JSON with price in dollars |
| Notebook | `jupyter notebook notebooks/house_price_prediction.ipynb` | full analysis |

## Method
- **Target:** `log1p(SalePrice)`. Price skew is 1.57, and 0.07 after the log. Errors become relative
  (0.10 ≈ 10%), which matches the Kaggle metric. Predictions are converted back with `expm1`.
- **Missing values (three kinds):**
  - Structural `NA` (no basement, garage, pool, alley, fence) becomes the category `"None"` / 0 by rule.
  - `LotFrontage` (17.7%) is imputed with the median **of the same neighborhood**, learned on training folds.
  - `GarageYrBlt` is dropped (redundant with `YearBuilt`; missing exactly when there is no garage).
  - The few remaining gaps are imputed by `SimpleImputer` inside the pipeline.
- **Outliers:** the 4 houses above 4,000 sq ft are removed. This is the dataset author's
  recommendation: two are partial sales of unfinished homes at about $35/sq ft, and there are too few
  mansions to model. Other IQR outliers are genuine and kept; skewed columns are `log1p`-transformed
  inside the pipeline to reduce their leverage.
- **Ordinal features:** quality/condition scales (`Po < Fa < TA < Gd < Ex`), basement exposure and
  finish, garage finish, functionality, lot shape, slope and paved drive are mapped to ordered integers.
- **Engineered features:**
  - House age and years since remodel, total square footage, total bathrooms, porch area.
  - Presence flags (garage, basement, fireplace, pool, second floor) and quality x living area.
  - **Neighborhood pooling:** median $/sq ft per neighborhood, shrunk toward the city median
    (pseudo-count 10), its implied log price for the house, and 5 pooled price tiers.
  - The neighborhood encoding uses the target, so it is **cross-fitted**: every training house is
    encoded from the other folds, and never sees its own price.
- **Encoding and scaling:** one-hot for nominal columns, with levels seen fewer than 10 times pooled and
  unseen levels tolerated; StandardScaler for the penalised models (trees are unaffected). Degree-2
  polynomial terms are added for 10 strong numeric features only.
- **Feature selection (training split):**
  - Near-constant columns are dropped (one level in at least 98% of rows).
  - One of each highly correlated twin is dropped (|r| >= 0.8: GarageArea, TotRmsAbvGrd, GarageYrBlt, 1stFlrSF).
  - Mutual information ranks the rest; Lasso's L1 penalty does model-based selection (92 of 203 columns kept).
- **Models:** Linear Regression, Ridge, Lasso, Polynomial (degree 2) + Ridge, Random Forest, XGBoost,
  an average ensemble and a stacking regressor (Ridge, Lasso, RF, XGBoost, then a non-negative linear blend).
- **Tuning and CV:** Grid / RandomizedSearchCV with 5-fold `KFold`, scored by RMSE on log price. Models
  are compared on 5-fold out-of-fold predictions. The 20% test set is used once.
- **Selection rule:** the simplest model within one standard error of the best CV RMSE.
- **Seeds:** `RANDOM_STATE = 42` throughout.

## Results
5-fold CV on the training set (1,164 houses) and the untouched test set (292 houses):

| Model | CV RMSE (log) | CV SD | Test RMSE (log) | Test RMSE ($) | Test MAE ($) | Test MAPE | Test R² (log) |
|---|---|---|---|---|---|---|---|
| Linear Regression | 0.1160 | 0.0130 | 0.1220 | 18,982 | 13,583 | 8.6% | 0.906 |
| **Ridge** (selected) | 0.1094 | 0.0129 | 0.1190 | 18,474 | 13,067 | 8.2% | 0.910 |
| Lasso | 0.1095 | 0.0131 | 0.1157 | 18,329 | 13,088 | 8.1% | 0.915 |
| Polynomial (degree 2) + Ridge | 0.1079 | 0.0118 | 0.1206 | 18,421 | 12,873 | 8.2% | 0.908 |
| Random Forest | 0.1266 | 0.0151 | 0.1377 | 22,196 | 15,185 | 9.6% | 0.880 |
| XGBoost | 0.1127 | 0.0130 | 0.1182 | 18,530 | 12,565 | 8.1% | 0.912 |
| Average Ensemble (Ridge, Lasso, RF, XGBoost) | 0.1075 | 0.0134 | 0.1172 | 18,324 | 12,628 | 8.0% | 0.913 |
| Stacking (Ridge, Lasso, RF, XGBoost -> linear) | 0.1071 | 0.0129 | 0.1144 | 17,755 | 12,314 | 7.8% | 0.917 |

Residual plots: `reports/figures/residual_diagnostics.png` (test), `residual_diagnostics_oof.png`
(training out-of-fold), `residuals_by_neighborhood.png`. The 15 worst test predictions are listed in
`reports/largest_test_errors.csv`.

## Key findings
1. **Most models tie within noise.** Ridge, Lasso, polynomial Ridge, XGBoost and both ensembles span
   0.107-0.113 CV RMSE, with fold SD about 0.013. Stacking is best, but beats Ridge in only 4 of 5 folds,
   by 0.002 on average.
2. **Linear models win on this data size.** With 1,164 training houses and a largely additive price
   structure, regularised linear models match XGBoost. Random Forest is clearly worst (0.127) because it
   cannot extrapolate along size and quality.
3. **Residuals are well behaved:** unbiased across the price range, close to normal, with no funnel
   shape after the log transform. The exception is a heavy left tail: old (1920-1965), small,
   lower-quality houses in IDOTRR, Sawyer, OldTown, BrkSide and Edwards that sold far below
   prediction, up to 2.4x overestimated. That points to distressed or non-market sales the data only
   partly flags.
4. **Price drivers** (permutation importance of raw inputs on the test set):
   - Living area and total square footage come first, then overall quality, year built, overall
     condition and lot area, then basement area and neighborhood.
   - Ridge coefficients add that an abnormal sale lowers the estimate by about 5% and a new house raises
     it by about 4%.
   - Exterior quality alone separates a typical house (median $140k) from an excellent one ($367k).
5. **Learning curves:**
   - Ridge has a small train/validation gap (0.096 vs 0.109) that is still narrowing: low variance.
   - XGBoost has the largest gap (0.057 vs 0.113): high variance, and it would need more data to pull ahead.
   - Unregularised OLS is unstable with little data (validation RMSE 0.31 at 139 houses).

## Model selection
**Ridge regression**, alpha about 21.5:
- **Metric:** CV RMSE 0.109 on log price (about 11%), within one standard error of the best model
  (stacking, 0.107). Test RMSE: $18.5k, MAPE 8.2%.
- **Business cost:** a valuation must be explainable to buyers, sellers and lenders. Ridge gives an
  additive breakdown, trains in under 0.1 s and is tiny. Stacking would cut test RMSE by about $700 (4%)
  at 180 times the training cost, with no per-feature explanation. If leaderboard accuracy were the only
  goal, stacking would be the pick, and switching takes one config change (`SELECTION_RULE = "best"`).
- **Honest limits:** old, low-quality houses in the poorest neighborhoods can be off by 50% or more;
  use wider intervals there.

## Deployment
The bundle `models/house_price_model.joblib` holds the full Pipeline (all learned imputation,
neighborhood statistics, scalers and the model) plus the input schema (training ranges and allowed
categories).

**Command line**
```bash
python -m src.predict --input data/sample/example_input.json
python -m src.predict --json '{"GrLivArea": 1500, "OverallQual": 6, "Neighborhood": "NAmes", "YearBuilt": 1970, "YrSold": 2008}'
```
Output for the example house (a test-set house that sold for $179,900):
```json
{"predicted_price": 192738.24, "predicted_log_price": 12.169093, "price_per_sqft": 156.19,
 "model": "Ridge", "warnings": []}
```
- Required fields: `GrLivArea`, `OverallQual`, `Neighborhood`, `YearBuilt`, `YrSold`. Other fields are
  imputed from training statistics. More fields give a better estimate: the minimal example above
  returns $124,433.
- Unseen categories and values outside the training range (for example `GrLivArea` > 3,627) produce warnings.
- Missing required fields, non-numeric numbers, malformed JSON or a missing model return exit code 1
  with a JSON error.

**Python (batch job or API endpoint)**
```python
from src.predict import load_model, predict_record
bundle = load_model()                       # load once at start-up
predict_record({"GrLivArea": 1500, "OverallQual": 6, "Neighborhood": "NAmes",
                "YearBuilt": 1970, "YrSold": 2008}, bundle)
```
To serve over HTTP, wrap `predict_record` in a FastAPI/Flask handler that loads the bundle once.
`python -m src.train` rebuilds the model and every report deterministically.

## Assumptions and limitations
- The data covers one city (Ames, Iowa) from 2006-2010. Retrain before using it for another market or period.
- Houses above 4,000 sq ft are outside the model's scope; predictions for them are extrapolations.
- The split is random, not by time; 2008-2010 includes the housing downturn, so a time-based check
  would be stricter.
- Coefficients of collinear inputs (year built vs house age, area vs total area) are not isolated effects.
- The download is a third-party mirror of Kaggle's `train.csv`. Its SHA-256 is pinned in `src/config.py`, so
  any change to the mirror is detected; if in doubt, download `train.csv` from Kaggle into `data/raw/`.

## Author and licence
Built by [SamAriyoolaa](https://github.com/SamAriyoolaa). Released under the MIT License (see
`LICENSE`).

Other projects in this series:
- [Credit card fraud detection](https://github.com/SamAriyoolaa/credit-card-fraud-detection)
- [Customer churn prediction](https://github.com/SamAriyoolaa/customer-churn-prediction)
- [Loan default prediction](https://github.com/SamAriyoolaa/loan-default-prediction)
- [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit): the shared helpers these projects install
