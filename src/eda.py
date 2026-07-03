"""Exploratory data analysis: saves figures to reports/figures and a
markdown summary to reports/eda_summary.md.

Run from the repo root:  python -m src.eda
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, REPORTS_DIR
from src.data import load_clean

sns.set_theme(style="whitegrid")


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby(col)["Churn"].mean().sort_values(ascending=False)


def save_fig(fig, name: str) -> None:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    df["Churn"].map({0: "Stayed", 1: "Churned"}).value_counts().plot.bar(
        ax=ax, color=["#4c72b0", "#c44e52"]
    )
    ax.set_title(f"Churn distribution (churn rate = {df['Churn'].mean():.1%})")
    ax.set_ylabel("Customers")
    save_fig(fig, "churn_distribution.png")

    # 2. Churn rate by contract type
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_rate_by(df, "Contract").plot.bar(ax=ax, color="#c44e52")
    ax.set_title("Churn rate by contract type")
    ax.set_ylabel("Churn rate")
    save_fig(fig, "churn_by_contract.png")

    # 3. Tenure distribution split by churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=36, multiple="stack", ax=ax)
    ax.set_title("Tenure (months) by churn")
    save_fig(fig, "tenure_by_churn.png")

    # 4. Monthly charges split by churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, common_norm=False, ax=ax)
    ax.set_title("Monthly charges by churn")
    save_fig(fig, "monthly_charges_by_churn.png")

    # 5. Churn rate by payment method
    fig, ax = plt.subplots(figsize=(7, 4))
    churn_rate_by(df, "PaymentMethod").plot.bar(ax=ax, color="#dd8452")
    ax.set_title("Churn rate by payment method")
    ax.set_ylabel("Churn rate")
    save_fig(fig, "churn_by_payment_method.png")

    # 6. Churn rate by internet service
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_rate_by(df, "InternetService").plot.bar(ax=ax, color="#55a868")
    ax.set_title("Churn rate by internet service")
    ax.set_ylabel("Churn rate")
    save_fig(fig, "churn_by_internet_service.png")

    # 7. Numeric correlations with the target
    fig, ax = plt.subplots(figsize=(6, 5))
    numeric = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation of numeric features")
    save_fig(fig, "correlation_heatmap.png")

    # Markdown summary
    lines = [
        "# EDA summary — Telco Customer Churn",
        "",
        f"- Rows: **{len(df):,}**, columns: **{df.shape[1]}**, no duplicate rows.",
        f"- Overall churn rate: **{df['Churn'].mean():.1%}** "
        "(imbalanced — handled in training with `class_weight='balanced'`).",
        "- `TotalCharges` had 11 blank values, all brand-new customers "
        "(`tenure == 0`); set to 0.",
        "",
        "## Churn rate by key segments",
        "",
        "| Segment | Churn rate |",
        "|---|---|",
    ]
    for col in ["Contract", "InternetService", "PaymentMethod", "SeniorCitizen"]:
        for value, rate in churn_rate_by(df, col).items():
            lines.append(f"| {col} = {value} | {rate:.1%} |")
    lines += [
        "",
        "## Key takeaways",
        "",
        "- Month-to-month contracts churn at several times the rate of one/two-year contracts.",
        "- Churn is concentrated in the first year of tenure and falls steadily after.",
        "- Fiber-optic customers and electronic-check payers churn far more than average.",
        "- Higher monthly charges are associated with higher churn; longer tenure with lower churn.",
    ]
    summary_path = REPORTS_DIR / "eda_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
