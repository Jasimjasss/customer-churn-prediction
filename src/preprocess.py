"""Load and clean the Telco Customer Churn dataset.

Cleaning steps taught in this project:
1. TotalCharges contains blank strings for some new customers, so it is
   converted to numbers and blanks become 0.
2. customerID is only an identifier, not a useful feature, so it is dropped.
3. Churn (Yes/No) becomes the target y (1/0).
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Telco-Customer-Churn.csv"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df


def split_features_target(df: pd.DataFrame):
    X = df[FEATURES].copy()
    y = (df["Churn"] == "Yes").astype(int)
    return X, y
