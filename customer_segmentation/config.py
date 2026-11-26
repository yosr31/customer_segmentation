"""Central configuration for the Customer Segmentation project.

If your cleaned dataset uses different column names, edit the lists below –
nothing else in the project needs to change.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Churn_Modelling.csv"      # raw / cleaned churn data
ARTIFACT_DIR = ROOT / "artifacts"
BUNDLE_PATH = ARTIFACT_DIR / "kmeans_bundle.joblib"    # trained model + metadata
SEGMENTED_PATH = ARTIFACT_DIR / "segmented_customers.csv"

# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
TARGET = "Exited"                                      # churn flag (1 = churned)

NUM_COLS = ["CreditScore", "Age", "Tenure", "Balance",
            "NumOfProducts", "EstimatedSalary"]        # scaled with StandardScaler
BIN_COLS = ["HasCrCard", "IsActiveMember"]             # already 0/1 -> passthrough
CAT_COLS = ["Geography", "Gender"]                     # one-hot encoded

# Identifier columns that carry no behavioural signal
DROP_COLS = ["RowNumber", "CustomerId", "Surname"]

# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
K_RANGE = range(2, 11)          # candidate numbers of clusters
MIN_K_FOR_SEGMENTS = 3          # k=2 is rarely useful for business segmentation
MAX_K_FOR_SEGMENTS = 8          # keeps segments explainable (and colour-safe)

# --------------------------------------------------------------------------- #
# Colours (validated categorical palette, fixed order – colour follows cluster)
# --------------------------------------------------------------------------- #
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
INK = "#191919"
INK_SECONDARY = "#666666"
RISK_COLORS = {"High": "#dc3c3d", "Medium": "#fbb315", "Low": "#0aac23"}
