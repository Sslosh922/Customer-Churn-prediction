"""
Customer Churn Prediction - Model Training

This script trains an XGBoost classifier to predict whether a customer
will churn (leave) based on their account/usage attributes.

WHAT IS XGBOOST? (plain-English recap for your own reference)
---------------------------------------------------------------
XGBoost = "Extreme Gradient Boosting". It builds MANY small decision
trees one after another. Each new tree looks at the mistakes the
previous trees made and tries to correct them. The final prediction
is a weighted combination of all the trees. It's popular for tabular
business data (rows = customers, columns = features) because it's
fast, accurate, and handles messy/mixed data types well.

Usage:
    python train_model.py --data ../data/customers.csv --out ../data/model.json
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
import xgboost as xgb


CATEGORICAL_COLS = [
    "contract_type", "internet_service", "tech_support",
    "payment_method", "has_partner", "paperless_billing"
]
NUMERIC_COLS = [
    "tenure_months", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen"
]
TARGET_COL = "churn"


def load_and_prepare(path: str):
    df = pd.read_csv(path)

    # STEP 1: Encode categorical (text) columns into numbers.
    # XGBoost (like most ML models) needs numeric input, so "Yes"/"No",
    # "Month-to-Month"/"One Year"/"Two Year" etc. get converted to
    # integer codes. LabelEncoder just assigns each unique text value
    # a number (e.g. "No" -> 0, "Yes" -> 1).
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[feature_cols]
    y = df[TARGET_COL]

    return X, y, encoders, feature_cols


def train(X, y):
    # STEP 2: Split into train/test sets.
    # We train on 80% of customers and test on the other 20% the model
    # has never seen, so we can honestly measure how well it generalizes.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # STEP 3: Train the XGBoost classifier.
    # Key parameters explained:
    #   n_estimators   -> how many trees to build (more = more complex model)
    #   max_depth      -> how deep each tree can grow (controls overfitting)
    #   learning_rate  -> how much each new tree corrects previous mistakes
    #   eval_metric    -> "logloss" tracks prediction confidence during training
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # STEP 4: Evaluate on the unseen test set.
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # probability of churn

    metrics = {
        "roc_auc": round(roc_auc_score(y_test, y_pred_proba), 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()

    return model, metrics, cm, X_test, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="../data/customers.csv")
    parser.add_argument("--out", type=str, default="../data/model.json")
    parser.add_argument("--metrics_out", type=str, default="../data/metrics.json")
    args = parser.parse_args()

    print("Loading and preparing data...")
    X, y, encoders, feature_cols = load_and_prepare(args.data)

    print("Training XGBoost model...")
    model, metrics, cm, X_test, y_test = train(X, y)

    print("\n=== Model Performance (on unseen test data) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"  Confusion Matrix: {cm}")

    # STEP 5: Feature importance - which factors matter most for churn?
    importances = model.feature_importances_
    feature_importance = sorted(
        zip(feature_cols, importances), key=lambda x: x[1], reverse=True
    )
    print("\n=== Top Churn Drivers ===")
    for feat, imp in feature_importance[:5]:
        print(f"  {feat}: {imp:.3f}")

    model.save_model(args.out)
    with open(args.metrics_out, "w") as f:
        json.dump({
            "metrics": metrics,
            "confusion_matrix": cm,
            "feature_importance": [{"feature": f, "importance": float(i)} for f, i in feature_importance],
        }, f, indent=2)

    print(f"\nModel saved to {args.out}")
    print(f"Metrics saved to {args.metrics_out}")


if __name__ == "__main__":
    main()
