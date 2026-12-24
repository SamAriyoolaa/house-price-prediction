"""Project configuration: paths, seeds, schema, CV and model-selection settings.

Assumptions (stated once, used everywhere):
* Target: SalePrice. Models are trained on log1p(SalePrice). Prices are right-skewed
  (skew 1.88 raw vs 0.12 logged) and errors scale with price, so log RMSE treats a $10k
  miss on a $100k house as worse than on a $500k house. Log RMSE is also the Kaggle metric.
  Dollar RMSE / MAE are reported alongside for business readers.
* Applicability domain: houses with GrLivArea <= 4,000 sq ft. The dataset author (De Cock,
  2011) recommends removing the few larger houses; two of them are anomalous partial sales.
  The prediction script warns when an input falls outside the training ranges.
* Regression uses standard (shuffled) K-fold CV, not stratified.
"""
from pathlib import Path

PROJECT_NAME = "house-prices"
RANDOM_STATE = 42
N_JOBS = 2

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://raw.githubusercontent.com/mkbehbehani/spark-advanced-regression-kaggle/master/source-data/train.csv"
OFFICIAL_URL = "https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data"
DATA_SHA256 = "1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41"
RAW_DATA = ROOT / "data" / "raw" / "train.csv"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "SalePrice"
ID_COLUMN = "Id"
MAX_LIVING_AREA = 4000

# Structural "NA" means the feature is absent (data_description.txt), not unknown.
NONE_MEANS_ABSENT = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature",
]

# Feature selection decisions (justified in the notebook, section 3, from the training split):
#  * near-constant (one level >= 98% of rows): Utilities, Street, PoolQC, Condition2, RoofMatl
#  * redundant with a kept twin (Spearman |r| >= 0.8, keep the more interpretable / complete one):
#      GarageArea ~ GarageCars, TotRmsAbvGrd ~ GrLivArea, GarageYrBlt ~ YearBuilt (and 5.5% missing),
#      1stFlrSF ~ TotalBsmtSF (1stFlrSF still enters total_sf)
#  * identifiers / leakage: Id; MoSold, YrSold are kept only through house_age / years_since_remodel
DROP_FEATURES = ["Utilities", "Street", "PoolQC", "Condition2", "RoofMatl",
                 "GarageArea", "TotRmsAbvGrd", "GarageYrBlt", "1stFlrSF", "MoSold", "YrSold"]

TEST_SIZE = 0.20
CV_FOLDS = 5
TUNE_FOLDS = 5
TUNING_SCORING = "neg_root_mean_squared_error"   # on log1p(SalePrice)
PRIMARY_METRIC = "rmse_log"                      # lower is better
LEARNING_CURVE_SCORING = "neg_root_mean_squared_error"
SELECTION_RULE = "one_se"
BASELINE_MODEL = "Linear Regression"

# Neighborhood pooling / price-per-square-foot encoding
NEIGHBORHOOD_SMOOTHING = 10   # pseudo-count shrinking small neighborhoods toward the global $/sqft
NEIGHBORHOOD_TIERS = 5        # pooled price tiers (quantiles of smoothed $/sqft)

REQUIRED_FIELDS = ["GrLivArea", "OverallQual", "Neighborhood", "YearBuilt", "YrSold"]
IGNORED_INPUT_FIELDS = [ID_COLUMN, TARGET]

# Raw input schema (MSSubClass is a dwelling-type code, so it is categorical)
NUMERIC_FEATURES = [
    "LotFrontage", "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd", "MasVnrArea",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "LowQualFinSF",
    "GrLivArea", "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath", "BedroomAbvGr", "KitchenAbvGr",
    "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
    "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea", "MiscVal", "MoSold", "YrSold",
]
CATEGORICAL_FEATURES = [
    "MSSubClass", "MSZoning", "Street", "Alley", "LotShape", "LandContour", "Utilities", "LotConfig",
    "LandSlope", "Neighborhood", "Condition1", "Condition2", "BldgType", "HouseStyle", "RoofStyle",
    "RoofMatl", "Exterior1st", "Exterior2nd", "MasVnrType", "ExterQual", "ExterCond", "Foundation",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "Heating", "HeatingQC",
    "CentralAir", "Electrical", "KitchenQual", "Functional", "FireplaceQu", "GarageType", "GarageFinish",
    "GarageQual", "GarageCond", "PavedDrive", "PoolQC", "Fence", "MiscFeature", "SaleType", "SaleCondition",
]
