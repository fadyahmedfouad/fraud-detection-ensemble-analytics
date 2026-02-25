# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, classification_report
)
from tensorflow.keras.models import load_model

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\fadya\OneDrive\Desktop\New folder (2)\models"

# ---------------- LOAD ARTIFACTS ----------------
@st.cache_resource
def load_artifacts():
    st.info("Loading models and artifacts...")
    xgb_model = joblib.load(f"{MODEL_PATH}/xgb_model.pkl")
    stack_meta = joblib.load(f"{MODEL_PATH}/stack_meta.pkl")
    scaler = joblib.load(f"{MODEL_PATH}/scaler.pkl")
    dl_model = load_model(f"{MODEL_PATH}/dl_model.keras")
    feature_order = joblib.load(f"{MODEL_PATH}/feature_order.pkl")
    label_encoders = joblib.load(f"{MODEL_PATH}/label_encoders.pkl")
    threshold = joblib.load(f"{MODEL_PATH}/threshold.pkl")
    return xgb_model, dl_model, stack_meta, scaler, feature_order, label_encoders, threshold

xgb_model, dl_model, stack_meta, scaler, feature_order, label_encoders, threshold = load_artifacts()

# ---------------- UTILITY FUNCTIONS ----------------
def preprocess(df, label_encoders, feature_order):
    df = df.copy()
    cat_cols = [c for c in df.select_dtypes(include='object').columns if c in label_encoders]
    for col in cat_cols:
        df[col] = df[col].fillna('missing')
        le = label_encoders[col]
        # handle unseen labels
        df[col] = df[col].apply(lambda x: x if x in le.classes_ else 'missing')
        df[col] = le.transform(df[col].astype(str))
    num_cols = df.select_dtypes(exclude='object').columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    # ensure all features exist
    missing_cols = [c for c in feature_order if c not in df.columns]
    for col in missing_cols:
        df[col] = 0
    df = df[feature_order]
    return df

def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig

def plot_roc(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
    ax.plot([0,1], [0,1], 'k--')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    return fig

def plot_pr(y_true, y_prob):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(rec, prec, color='green')
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    return fig

def plot_shap(xgb_model, X):
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X)
    fig = shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    return fig

# ---------------- STREAMLIT UI ----------------
st.title("Fraud Detection Inference 🚀")

transaction_file = st.file_uploader("Upload Transaction CSV", type="csv")
identity_file = st.file_uploader("Upload Identity CSV", type="csv")
threshold_slider = st.slider("Prediction Threshold", 0.1, 0.9, float(threshold))

if st.button("Run Inference") and transaction_file:
    st.info("Running inference...")

    transactions = pd.read_csv(transaction_file)
    if identity_file:
        identity = pd.read_csv(identity_file)
        df = transactions.merge(identity, on="TransactionID", how="left")
    else:
        df = transactions.copy()

    # Store TransactionID for display
    transaction_ids = df["TransactionID"]

    # Preprocess
    X = preprocess(df, label_encoders, feature_order)
    X_scaled = scaler.transform(X)

    # Predictions
    y_prob_xgb = xgb_model.predict_proba(X)[:,1]
    y_prob_dl = dl_model.predict(X_scaled).ravel()
    y_prob_ensemble = 0.7*y_prob_xgb + 0.3*y_prob_dl
    y_pred = (y_prob_ensemble > threshold_slider).astype(int)

    # Display predictions
    st.subheader("Prediction Preview")
    st.dataframe(pd.DataFrame({
        "TransactionID": transaction_ids,
        "Fraud Probability": y_prob_ensemble,
        "Predicted Label": y_pred
    }).head(20))

    # Metrics only if 'isFraud' exists
    if 'isFraud' in df.columns:
        st.subheader("Metrics & Plots")
        report = classification_report(df['isFraud'], y_pred, output_dict=True)
        auc_score = roc_auc_score(df['isFraud'], y_prob_ensemble)
        st.write(report)
        st.write(f"AUC: {auc_score:.4f}")

        st.subheader("Confusion Matrix")
        st.pyplot(plot_confusion(df['isFraud'], y_pred))

        st.subheader("ROC Curve")
        st.pyplot(plot_roc(df['isFraud'], y_prob_ensemble))

        st.subheader("Precision-Recall Curve")
        st.pyplot(plot_pr(df['isFraud'], y_prob_ensemble))
    else:
        st.warning("Column 'isFraud' not found. Metrics will not be computed.")

    # SHAP (always possible)
    st.subheader("SHAP Feature Importance (XGBoost)")
    st.pyplot(plot_shap(xgb_model, X))
