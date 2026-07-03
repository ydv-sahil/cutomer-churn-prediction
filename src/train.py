"""Train Logistic Regression and Random Forest churn models, evaluate with
ROC-AUC, and persist the best pipeline.

Run from the repo root:  python -m src.train
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from src.data import load_clean
from src.features import build_preprocessor, engineer_features


def build_models() -> dict[str, Pipeline]:
    # class_weight='balanced' handles the ~27% churn class imbalance by
    # re-weighting the loss, avoiding synthetic oversampling.
    return {
        "logistic_regression": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = engineer_features(load_clean())
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    metrics: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipeline in build_models().items():
        cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)

        metrics[name] = {
            "cv_roc_auc_mean": round(cv_auc.mean(), 4),
            "cv_roc_auc_std": round(cv_auc.std(), 4),
            "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "classification_report": classification_report(
                y_test, preds, target_names=["stayed", "churned"], output_dict=True
            ),
        }
        fitted[name] = pipeline
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)

        print(f"\n=== {name} ===")
        print(f"CV ROC-AUC:   {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")
        print(f"Test ROC-AUC: {metrics[name]['test_roc_auc']:.4f}")
        print(classification_report(y_test, preds, target_names=["stayed", "churned"]))

    ax.set_title("ROC curves (held-out test set)")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=120)

    best_name = max(metrics, key=lambda m: metrics[m]["test_roc_auc"])
    metrics["best_model"] = best_name
    joblib.dump(fitted[best_name], MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nBest model: {best_name} "
          f"(test ROC-AUC {metrics[best_name]['test_roc_auc']:.4f})")
    print(f"Saved pipeline -> {MODEL_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
