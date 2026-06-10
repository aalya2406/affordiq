# AffordIQ — Mortgage Denial Prediction

Mortgage denial prediction model built on **402,255 real HMDA (Home Mortgage Disclosure Act) federal mortgage applications** from Illinois (2022), sourced directly from the CFPB (Consumer Financial Protection Bureau).

## What this project does
- Predicts mortgage denial probability using XGBoost and Logistic Regression
- Identifies the approval threshold that maximizes expected revenue
- Explains individual denials using SHAP (SHapley Additive exPlanations) values
- Conducts fairness analysis across demographic groups for ECOA (Equal Credit Opportunity Act) compliance

## Results
| Model | ROC-AUC (Area Under the Receiver Operating Curve — measures how well the model ranks denials vs approvals, 1.0 = perfect, 0.5 = random) |
|---|---|
| Logistic Regression | 0.683 |
| XGBoost (Extreme Gradient Boosting) | 0.805 |

- Optimal approval threshold: **0.66** (the denial probability cutoff that maximizes expected bank revenue)
- Expected value at optimal threshold: **$1.08B** (simulated across 52,488 test applications)
- Top denial predictor: **DTI (Debt-to-Income) ratio** — accounts for 60% of model decisions

## Key features engineered
- **DTI (Debt-to-Income ratio)** — monthly debt payments divided by gross monthly income. The #1 underwriting signal used by real mortgage lenders
- **LTV (Loan-to-Value ratio)** — loan amount divided by property value. Higher LTV = less equity = more risk
- **LTI (Loan-to-Income ratio)** — loan amount divided by annual income. How many years of salary is this loan?
- **Affordability index** — estimated monthly payment divided by monthly income
- **Income-to-area ratio** — applicant income vs. median income in their census tract neighborhood

## Key techniques
- **XGBoost** — Extreme Gradient Boosting, an ensemble ML model that builds hundreds of decision trees sequentially, each learning from the errors of the previous one. Industry standard for credit risk modeling
- **Logistic Regression** — baseline classification model, useful for interpretable coefficients
- **SHAP** — SHapley Additive exPlanations, a method to explain exactly why the model made each individual prediction
- **Expected Value Engine** — business decision framework that translates model probabilities into revenue and loss estimates to find the optimal approval policy
- **Class Imbalance Handling** — technique to prevent the model from ignoring the minority class (denials) by reweighting training samples
- **Fairness Analysis** — measuring disparate impact ratios across racial and sex groups to check for discriminatory lending patterns
- **ROC-AUC** — Receiver Operating Characteristic — Area Under the Curve, the standard metric for evaluating classification models in finance

## Data source
Consumer Financial Protection Bureau (CFPB) — HMDA (Home Mortgage Disclosure Act) Public Loan-Level Dataset 2022
https://ffiec.cfpb.gov/data-browser/

> All 402,255 applications are real federal data. Raw CSV not included in this repo due to file size — download directly from the CFPB link above and run the notebook to reproduce all results.

## How to run
```bash
git clone https://github.com/aalya2406/affordiq.git
cd affordiq
python3 -m venv venv
source venv/bin/activate
pip install pandas requests jupyter scikit-learn xgboost shap matplotlib seaborn
jupyter notebook
```
Then open `affordiq_analysis.ipynb` and run all cells in order.

## Author
Aalya Vora
github.com/aalya2406
