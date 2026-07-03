"""Loading and cleaning of the raw Telco Customer Churn dataset."""
import pandas as pd

from src.config import RAW_DATA_PATH


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_PATH)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix dtypes and encode the target. Keeps all rows.

    - TotalCharges is read as a string because 11 brand-new customers
      (tenure == 0) have a blank value; those are set to 0.
    - SeniorCitizen arrives as 0/1 but is a category, so map to No/Yes.
    """
    df = df.copy()
    df = df.drop(columns=["customerID"], errors="ignore")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(df["SeniorCitizen"])

    if "Churn" in df.columns:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df


def load_clean() -> pd.DataFrame:
    return clean_data(load_raw())
