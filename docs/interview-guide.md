# Interview Guide — Customer Churn Prediction

## One-line explanation
"Customer Churn Prediction predicts which customers are likely to leave a
company, so the company can take action early to retain them."

## Problem statement
"Acquiring a new customer costs more than retaining an existing one. My
project identifies customers with high churn risk using their tenure,
contract, services, and charges."

## Definitions
- **Churn**: a customer stops using the company's service.
- **Classification**: predicting a category (churn Yes/No) instead of a number.
- **One-hot encoding**: converting text categories like Contract into 0/1
  columns so the model can use them.
- **Pipeline**: chaining preprocessing and model steps so new data gets the
  exact same treatment as training data.
- **Recall**: of all customers who actually churned, how many the model
  caught. Recall matters most here because missing a churner costs revenue.
- **Class imbalance**: only about 27% churn, so I used class_weight balanced
  and a stratified split.

## Why two models?
"Logistic Regression is a simple, explainable baseline. Random Forest
usually performs better on tabular data. I compared both on accuracy,
precision, recall, F1, and ROC-AUC on held-out test data."

## Data cleaning I did
"TotalCharges had blank strings for new customers, so I converted it to
numeric and filled blanks with 0. I dropped customerID because an ID has no
predictive value."

## Honest scope
"This uses a public telecom dataset. In a real company, the same pipeline
would train on the company's CRM data and score customers every month."
