"""Feature engineering and the sklearn preprocessing pipeline."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

TENURE_BINS = [-1, 12, 24, 48, 60, 999]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-60", "61+"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns to a cleaned dataframe.

    Applied identically at train time and at inference time (see
    src/predict.py), so the model never sees a distribution mismatch.
    """
    df = df.copy()

    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)

    df["num_services"] = (df[SERVICE_COLUMNS] == "Yes").sum(axis=1) + (
        df["InternetService"] != "No"
    ).astype(int)

    # Average spend per month actually observed; clip tenure at 1 so
    # brand-new customers fall back to their quoted monthly charge.
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)

    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
