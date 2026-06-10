# AffordIQ — Mortgage Denial Prediction

Mortgage denial prediction model built on **402,255 real HMDA federal mortgage applications** from Illinois (2022), sourced directly from the Consumer Financial Protection Bureau.

## What this project does
- Predicts mortgage denial probability using XGBoost and Logistic Regression
- Identifies the approval threshold that maximizes expected revenue
- Explains individual denials using SHAP values
- Conducts fairness analysis across demographic groups

## Results
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.683 |
| XGBoost | 0.805 |

- Optimal approval threshold: **0.66**
- Expected value at optimal threshold: **$1.08B**
- Top denial predictor: **DTI ratio** (accounts for 60% of model decisions)

## Key techniques
XGBoost · Logistic Regression · SHAP explainability · Expected value optimization · Feature engineering · Class imbalance handling · Fairness analysis

## Data source
Consumer Financial Protection Bureau — HMDA Public Loan-Level Dataset 2022
https://ffiec.cfpb.gov/data-browser/

## Author
Aalya Vora
