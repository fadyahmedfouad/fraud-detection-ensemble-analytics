IEEE Fraud Detection Project
Overview

This project detects fraudulent transactions using a stacked ensemble of XGBoost and Deep Learning models.
It includes full preprocessing, feature engineering, and evaluation pipelines, complete with metrics and visualization plots (Confusion Matrix, ROC, Precision-Recall, SHAP feature importance).

Dataset

The dataset is from Kaggle: IEEE-CIS Fraud Detection

Files used:

train_transaction.csv

train_identity.csv

test_transaction.csv

test_identity.csv

sample_submission.csv

Folder Structure
ieee-fraud-detection-project/
│
├─ models/             ← Saved models and artifacts (XGBoost, DL, scalers, encoders)
├─ notebooks/          ← Jupyter notebooks for training, EDA, and evaluation
├─ inference/          ← inference.py script for batch predictions
├─ requirements.txt    ← Python dependencies
└─ README.md           ← Project overview and instructions
Setup Instructions

Clone the repository:

git clone <repo-url>
cd ieee-fraud-detection-project

Install dependencies:

pip install -r requirements.txt

Place your data in the repo root (or specify path in inference script):

test_transaction.csv

test_identity.csv (optional for enhanced features)

Running Inference
python inference/inference.py

Outputs:

Fraud probability predictions (FraudProbability)

Predicted label (PredictedLabel)

Classification metrics (if ground truth isFraud exists)

Confusion Matrix, ROC Curve, Precision-Recall Curve

SHAP feature importance visualization

Optional: Save predictions automatically to CSV:

TransactionID,FraudProbability,PredictedLabel
Model Performance (on validation split)
Metric	Value
F1 Score	0.7465
AUC	0.9576
Precision (fraud)	0.83
Recall (fraud)	0.68
Notes

If using only test data (without isFraud), metrics will not be computed. Predictions and SHAP plots will still be generated.

SHAP plots can take several minutes depending on data size.