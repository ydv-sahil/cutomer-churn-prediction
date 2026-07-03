# Telco Customer Churn Prediction

End-to-end churn prediction on the [Kaggle Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn):
EDA → feature engineering → model training (Logistic Regression + Random Forest) →
evaluation with ROC-AUC → an interactive Streamlit app that returns a churn
probability for any customer profile.

## Results

Held-out test set (20%, stratified), 5-fold CV on the training set:

| Model | CV ROC-AUC | Test ROC-AUC | Churn recall @ 0.5 |
|---|---|---|---|
| **Logistic Regression** (deployed) | 0.846 ± 0.011 | **0.842** | 0.79 |
| Random Forest | 0.845 ± 0.010 | 0.841 | 0.77 |

The dataset is imbalanced (26.5% churn), handled with `class_weight="balanced"`
in both models plus stratified splitting — this trades some precision for much
higher recall on churners, which is what a retention team wants. Full metrics
(confusion matrices, per-class precision/recall/F1) are in `models/metrics.json`,
and ROC curves in `reports/figures/roc_curves.png`.

### Key EDA findings (see `reports/eda_summary.md` and `reports/figures/`)

- Month-to-month contracts churn at ~43% vs ~11% (one-year) and ~3% (two-year).
- Churn is concentrated in the first 12 months of tenure.
- Fiber-optic internet (~42%) and electronic-check payment (~45%) are strong churn markers.

### Feature engineering

- `tenure_group` — tenure bucketed into 0–12 / 13–24 / 25–48 / 49–60 / 61+ months
- `num_services` — count of subscribed services (phone, internet, add-ons, streaming)
- `avg_monthly_spend` — `TotalCharges / tenure` (guarded for new customers)
- `TotalCharges` blanks (11 brand-new customers) coerced to 0; one-hot encoding
  for categoricals and standard scaling for numerics inside a single sklearn `Pipeline`

## Project structure

```
├── app.py                  # Streamlit app
├── requirements.txt
├── data/raw/               # Telco churn CSV (committed so the app deploys standalone)
├── models/                 # trained pipeline (joblib) + metrics.json
├── reports/
│   ├── eda_summary.md
│   └── figures/            # EDA plots + ROC curves
└── src/
    ├── config.py           # paths, feature lists, constants
    ├── data.py             # load + clean
    ├── features.py         # feature engineering + preprocessing
    ├── eda.py              # generates reports/  (python -m src.eda)
    ├── train.py            # trains + evaluates + saves best model  (python -m src.train)
    └── predict.py          # inference helpers used by the app
```

## Setup

```bash
git clone <your-repo-url>
cd <repo-name>
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is already committed at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
(To re-download it yourself: Kaggle → `blastchar/telco-customer-churn`.)

## Usage

```bash
python -m src.eda      # regenerate EDA figures + summary into reports/
python -m src.train    # retrain both models, save best pipeline + metrics
streamlit run app.py   # launch the app at http://localhost:8501
```

The trained pipeline is committed at `models/churn_pipeline.joblib`, so the app
works immediately without retraining.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (public, or private with Streamlit access granted).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Select your repository, branch `main`, and set **Main file path** to `app.py`.
5. (Optional) Under *Advanced settings*, pick Python 3.12.
6. Click **Deploy** — dependencies install from `requirements.txt` automatically,
   and the app goes live at `https://<your-app-name>.streamlit.app`.

Because the model and dataset are committed, no secrets, Kaggle credentials, or
build steps are needed.

## Dataset

IBM's Telco Customer Churn sample dataset, distributed on Kaggle as
[`blastchar/telco-customer-churn`](https://www.kaggle.com/datasets/blastchar/telco-customer-churn):
7,043 customers, 20 features (demographics, services, contract, billing), and a
binary `Churn` label.
