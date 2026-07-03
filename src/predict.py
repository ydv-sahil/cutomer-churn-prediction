"""Inference helpers shared by the Streamlit app and any batch scoring."""
import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.features import engineer_features


def load_pipeline():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_PATH)


def predict_churn_probability(pipeline, customer: dict) -> float:
    """Score a single customer given raw field values (see app.py for keys)."""
    df = engineer_features(pd.DataFrame([customer]))
    return float(pipeline.predict_proba(df)[0, 1])
