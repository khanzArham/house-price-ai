"""
Project-wide settings. Every notebook and the Streamlit app import from here,
so all models use exactly the same data, split and price classes.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "ames_house_prices.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"

RANDOM_STATE = 42             # same split in every assignment -> fair comparison
TEST_SIZE = 0.20              # 20% test
VAL_SIZE_OF_REST = 0.25       # 0.25 x 80% = 20% validation  ->  60 / 20 / 20

MAX_LIVING_AREA = 4000        # sq ft; bigger houses are extreme Ames outliers
REFERENCE_YEAR = 2010         # last year in the Ames data (HouseAge = 2010 - YearBuilt)

CLASSES = ["Low", "Medium", "High"]

# The 8 raw inputs a user gives (the app asks for exactly these)
RAW_INPUTS = ["OverallQuality", "YearBuilt", "GrLivArea", "TotalBsmtSF",
              "TotalBath", "TotalBedroom", "GarageCars", "LotArea"]

# The 9 model features after feature engineering (same order as Assignments 1 and 2)
FEATURES = ["LotArea", "OverallQuality", "GrLivArea", "TotalBath", "TotalBedroom",
            "GarageCars", "HouseAge", "TotalSF", "HasBasement"]
BINARY_FEATURES = ["HasBasement"]
DISCRETE_FEATURES = ["OverallQuality", "TotalBath", "TotalBedroom", "GarageCars"]
