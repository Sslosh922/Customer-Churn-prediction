"""
Generates a synthetic telecom-style customer churn dataset.
Mimics the well-known "Telco Customer Churn" style dataset structure,
with realistic relationships between features and churn (so the model
actually has real patterns to learn, not random noise).

Usage:
    python generate_data.py --n 5000 --out ../data/customers.csv
"""

import argparse
import numpy as np
import pandas as pd

np.random.seed(42)


def generate(n: int) -> pd.DataFrame:
    tenure_months = np.random.randint(0, 72, size=n)
    monthly_charges = np.round(np.random.uniform(20, 120, size=n), 2)
    contract_type = np.random.choice(
        ["Month-to-Month", "One Year", "Two Year"], size=n, p=[0.55, 0.25, 0.20]
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber Optic", "No Internet"], size=n, p=[0.35, 0.45, 0.20]
    )
    tech_support = np.random.choice(["Yes", "No"], size=n, p=[0.4, 0.6])
    payment_method = np.random.choice(
        ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"], size=n
    )
    num_support_calls = np.random.poisson(1.5, size=n)
    senior_citizen = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
    has_partner = np.random.choice(["Yes", "No"], size=n, p=[0.5, 0.5])
    paperless_billing = np.random.choice(["Yes", "No"], size=n, p=[0.6, 0.4])

    # Build churn probability from realistic business logic, then sample
    churn_prob = np.full(n, 0.05)
    churn_prob += (contract_type == "Month-to-Month") * 0.30
    churn_prob += (tenure_months < 6) * 0.25
    churn_prob += (internet_service == "Fiber Optic") * 0.10
    churn_prob += (tech_support == "No") * 0.10
    churn_prob += (num_support_calls >= 3) * 0.15
    churn_prob += (payment_method == "Electronic Check") * 0.08
    churn_prob += (monthly_charges > 90) * 0.07
    churn_prob -= (contract_type == "Two Year") * 0.20
    churn_prob = np.clip(churn_prob, 0.02, 0.95)

    churn = np.random.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customer_id": [f"CUST{i:05d}" for i in range(1, n + 1)],
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": np.round(tenure_months * monthly_charges * np.random.uniform(0.9, 1.0, size=n), 2),
        "contract_type": contract_type,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "payment_method": payment_method,
        "num_support_calls": num_support_calls,
        "senior_citizen": senior_citizen,
        "has_partner": has_partner,
        "paperless_billing": paperless_billing,
        "churn": churn,
    })
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--out", type=str, default="../data/customers.csv")
    args = parser.parse_args()

    df = generate(args.n)
    df.to_csv(args.out, index=False)
    print(f"Generated {len(df)} rows -> {args.out}")
    print(f"Churn rate: {df['churn'].mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
