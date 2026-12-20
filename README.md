# Telco Customer Churn Prediction

Predicts which telecom customers are likely to churn, using the IBM Telco Customer Churn dataset.

## Problem

Retaining an existing customer costs far less than acquiring a new one. This project identifies the account characteristics that precede churn, so at-risk customers can be targeted before they leave.

## Dataset

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — ~7,000 customers with demographics, subscribed services, contract type, billing method and tenure. Target column: `Churn`.

## Approach

1. **Cleaning** — handle blank `TotalCharges`, cast numerics
2. **Encoding** — categorical service and contract fields
3. **EDA** — churn rate by contract type, tenure and payment method
4. **Modelling** — Logistic Regression as an interpretable baseline, Random Forest for comparison
5. **Evaluation** — accuracy, precision/recall and confusion matrix (the classes are imbalanced, so recall on the churn class matters most)

## Repository layout

| Path | Description |
|---|---|
| `notebooks/Model.ipynb` | Full analysis — cleaning, EDA, training, evaluation |
| `data/` | Telco churn dataset |
| `app.py` | Placeholder for a serving layer |

## Getting started

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/Model.ipynb
```

## Tech stack

pandas · numpy · scikit-learn · matplotlib · seaborn
