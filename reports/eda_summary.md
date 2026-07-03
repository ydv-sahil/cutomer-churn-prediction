# EDA summary — Telco Customer Churn

- Rows: **7,043**, columns: **20**, no duplicate rows.
- Overall churn rate: **26.5%** (imbalanced — handled in training with `class_weight='balanced'`).
- `TotalCharges` had 11 blank values, all brand-new customers (`tenure == 0`); set to 0.

## Churn rate by key segments

| Segment | Churn rate |
|---|---|
| Contract = Month-to-month | 42.7% |
| Contract = One year | 11.3% |
| Contract = Two year | 2.8% |
| InternetService = Fiber optic | 41.9% |
| InternetService = DSL | 19.0% |
| InternetService = No | 7.4% |
| PaymentMethod = Electronic check | 45.3% |
| PaymentMethod = Mailed check | 19.1% |
| PaymentMethod = Bank transfer (automatic) | 16.7% |
| PaymentMethod = Credit card (automatic) | 15.2% |
| SeniorCitizen = Yes | 41.7% |
| SeniorCitizen = No | 23.6% |

## Key takeaways

- Month-to-month contracts churn at several times the rate of one/two-year contracts.
- Churn is concentrated in the first year of tenure and falls steadily after.
- Fiber-optic customers and electronic-check payers churn far more than average.
- Higher monthly charges are associated with higher churn; longer tenure with lower churn.