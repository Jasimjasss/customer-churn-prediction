# 📉 Customer Churn Prediction

Predicts which telecom customers are likely to leave (churn), explains the
risk signals, and suggests retention actions — so a company can act early
instead of losing the customer.

## Problem

Acquiring a new customer costs more than retaining an existing one. If a
company can identify customers likely to churn, it can offer help, a better
plan, or a discount before the customer leaves.

## Dataset

Telco Customer Churn dataset (7,043 customers): tenure, contract type,
internet service, monthly/total charges, payment method, add-on services,
and the target column `Churn` (Yes/No). Source: IBM sample data
(`IBM/telco-customer-churn-on-icp4d`).

## What the project does

- Cleans the data (`TotalCharges` blanks → 0, drops `customerID`)
- Explores churn patterns (contract, internet service, payment method)
- Trains and compares **Logistic Regression** and **Random Forest**
  with one-hot encoding + scaling inside a scikit-learn Pipeline
- Professional Streamlit dashboard: KPI cards, segment charts, model
  comparison, realistic example customers (new fiber user, loyal two-year
  customer, family bundle, senior phone-only), churn probability with
  reasons and retention actions, highest-risk customer table, and a
  downloadable top-100 retention call list

## Model results

Measured on a held-out 20% test split (stratified, random_state=42).
Dataset churn rate: 26.5%.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | **0.783** | **0.614** | **0.842** |
| Random Forest | **0.780** | **0.609** | 0.479 | 0.536 | 0.823 |

Logistic Regression catches far more churners (recall 0.783), which matters
most for retention, so the dashboard uses the best-F1 model. Run
`python src/train_model.py` to reproduce these numbers.

## Run it (Mac)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py
```

## Run it (Windows)

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\train_model.py
streamlit run app.py
```

## Tests

```bash
python -m unittest discover -s tests
```

## Project structure

```text
customer-churn-prediction/
├── app.py                  # Streamlit dashboard
├── data/                   # Telco churn dataset (CSV)
├── docs/interview-guide.md # How to explain this project
├── src/
│   ├── preprocess.py       # Load + clean data, feature lists
│   ├── train_model.py      # Train + compare two models
│   └── predict.py          # Risk level, reasons, retention actions
└── tests/                  # Unit tests
```
