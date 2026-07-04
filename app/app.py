"""
Customer Churn Prediction - Interactive Streamlit Dashboard

Loads the trained XGBoost model and lets you:
  1. See overall model performance and top churn drivers
  2. Enter a hypothetical customer's details and get a live churn prediction

Run:
    pip install -r ../requirements.txt
    streamlit run app.py
"""

import json

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

MODEL_PATH = "../data/model.json"
METRICS_PATH = "../data/metrics.json"

CONTRACT_OPTIONS = ["Month-to-Month", "One Year", "Two Year"]
INTERNET_OPTIONS = ["DSL", "Fiber Optic", "No Internet"]
YES_NO = ["No", "Yes"]
PAYMENT_OPTIONS = ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"]


@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    return model


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


def encode_input(contract_type, internet_service, tech_support, payment_method,
                  has_partner, paperless_billing, tenure_months, monthly_charges,
                  total_charges, num_support_calls, senior_citizen):
    # Must match the LabelEncoder ordering used in train_model.py
    # (alphabetical order is what sklearn's LabelEncoder uses by default)
    contract_map = {v: i for i, v in enumerate(sorted(CONTRACT_OPTIONS))}
    internet_map = {v: i for i, v in enumerate(sorted(INTERNET_OPTIONS))}
    yesno_map = {v: i for i, v in enumerate(sorted(YES_NO))}
    payment_map = {v: i for i, v in enumerate(sorted(PAYMENT_OPTIONS))}

    row = {
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_support_calls": num_support_calls,
        "senior_citizen": senior_citizen,
        "contract_type": contract_map[contract_type],
        "internet_service": internet_map[internet_service],
        "tech_support": yesno_map[tech_support],
        "payment_method": payment_map[payment_method],
        "has_partner": yesno_map[has_partner],
        "paperless_billing": yesno_map[paperless_billing],
    }
    return pd.DataFrame([row])


st.title("📉 Customer Churn Prediction (XGBoost)")
st.caption("Predicts the probability a customer will churn, based on account attributes.")

metrics = load_metrics()
model = load_model()

tab1, tab2 = st.tabs(["Model Performance", "Predict Churn"])

with tab1:
    st.subheader("Model Performance (on held-out test data)")
    m = metrics["metrics"]
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", m["roc_auc"])
    col2.metric("Accuracy", m["accuracy"])
    col3.metric("Precision", m["precision"])
    col4.metric("Recall", m["recall"])
    col5.metric("F1 Score", m["f1_score"])

    st.subheader("Top Churn Drivers (Feature Importance)")
    fi_df = pd.DataFrame(metrics["feature_importance"])
    st.bar_chart(fi_df.set_index("feature")["importance"])

    st.info(
        "**How to read this:** ROC-AUC of ~0.76 means the model is meaningfully "
        "better than random guessing (0.5) at ranking customers by churn risk. "
        "Contract type is the strongest driver here — month-to-month customers "
        "churn far more than those on 1-2 year contracts."
    )

with tab2:
    st.subheader("Try a hypothetical customer")
    col1, col2 = st.columns(2)

    with col1:
        tenure_months = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly Charges (₹)", 20, 120, 70)
        total_charges = st.number_input("Total Charges (₹)", value=float(tenure_months * monthly_charges))
        num_support_calls = st.slider("Support Calls (last quarter)", 0, 10, 1)
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])

    with col2:
        contract_type = st.selectbox("Contract Type", CONTRACT_OPTIONS)
        internet_service = st.selectbox("Internet Service", INTERNET_OPTIONS)
        tech_support = st.selectbox("Tech Support", YES_NO)
        payment_method = st.selectbox("Payment Method", PAYMENT_OPTIONS)
        has_partner = st.selectbox("Has Partner", YES_NO)
        paperless_billing = st.selectbox("Paperless Billing", YES_NO)

    if st.button("Predict Churn Probability", type="primary"):
        input_df = encode_input(
            contract_type, internet_service, tech_support, payment_method,
            has_partner, paperless_billing, tenure_months, monthly_charges,
            total_charges, num_support_calls, senior_citizen
        )
        proba = model.predict_proba(input_df)[0, 1]

        st.metric("Predicted Churn Probability", f"{proba * 100:.1f}%")
        if proba > 0.5:
            st.error("⚠️ High risk of churn — consider a retention offer.")
        else:
            st.success("✅ Low risk of churn.")
