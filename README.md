# Loan Default Prediction

Predicts the likelihood of home equity loan default using machine learning, helping banks identify high-risk applicants before loan approval.

## Overview

Banks face significant financial losses from non-performing assets (NPAs) caused by loan defaults. This project builds and evaluates a suite of classification models on the Home Equity dataset (HMEQ) to predict default risk, and uses SHAP-based explainability to surface the key drivers behind each prediction.

## Dataset

The HMEQ dataset contains baseline and loan performance information for 5,960 recent home equity loans across 12 input variables, with a binary target indicating whether an applicant defaulted or was severely delinquent (20% adverse outcome rate).

## Approach

- Exploratory data analysis and missing value treatment
- Feature engineering and z-score scaling
- Class imbalance handling
- Model training and comparison across Logistic Regression, Decision Tree, Random Forest, and XGBoost
- Hyperparameter tuning via Stratified K-Fold cross-validation
- SHAP feature importance for model interpretability

## Results

Models evaluated on precision, recall, F1, and AUC-ROC to optimize for minimizing false negatives (missed defaults).

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn
