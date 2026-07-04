# Customer Churn Prediction (XGBoost)

Predicts whether a telecom customer will churn (cancel their subscription)
based on their account attributes — contract type, tenure, billing, support
calls, etc. — using an **XGBoost** classifier. Includes an interactive
Streamlit dashboard to try live predictions.

## What is XGBoost? (in plain English)

XGBoost ("Extreme Gradient Boosting") builds a prediction model out of
**many small decision trees**, added one at a time. Each new tree looks at
where the previous trees were wrong and tries to fix those specific mistakes.
The final prediction combines all the trees' votes.

Why it's popular for business problems like churn: it works very well on
"spreadsheet-style" data (rows = customers, columns = features like tenure,
monthly charges, contract type), is fast to train, and handles a mix of
numeric and categorical features without much preprocessing.

It's different from deep learning (neural networks) — no images or text
embeddings here, just structured business data — which is exactly the kind
of problem a Data Analyst / Data Scientist deals with most often.

## Project Structure

```
customer-churn-prediction/
├── data/
│   ├── customers.csv     # generated synthetic dataset
│   ├── model.json        # trained XGBoost model (saved after training)
│   └── metrics.json      # test-set performance metrics
├── src/
│   ├── generate_data.py  # creates the synthetic churn dataset
│   └── train_model.py    # trains and evaluates the XGBoost model (heavily commented)
├── app/
│   └── app.py            # Streamlit dashboard: performance + live prediction
└── requirements.txt
```

## How the Model Works — Step by Step

1. **Data**: Each row is a customer with attributes like tenure, monthly
   charges, contract type, internet service, support call history, etc.
2. **Encoding**: Text columns ("Yes"/"No", "Month-to-Month"/"One Year"/"Two Year")
   are converted to numbers, since XGBoost needs numeric input.
3. **Train/Test Split**: 80% of customers train the model; the other 20% are
   held back to honestly test how well it predicts on customers it's never seen.
4. **Training**: XGBoost builds 200 trees, each correcting the previous ones'
   errors, learning patterns like "month-to-month customers with low tenure
   and no tech support are much more likely to churn."
5. **Evaluation**: We measure ROC-AUC (how well the model ranks churners vs.
   non-churners), accuracy, precision, recall, and F1 score — not just one
   number, since each tells a different part of the story.
6. **Feature Importance**: XGBoost tells us which factors mattered most —
   in this dataset, `contract_type` is by far the strongest churn driver.

## Setup & Run

```bash
pip install -r requirements.txt

# 1. Generate the dataset
cd src
python generate_data.py --n 5000 --out ../data/customers.csv

# 2. Train the model
python train_model.py --data ../data/customers.csv --out ../data/model.json --metrics_out ../data/metrics.json

# 3. Launch the interactive dashboard
cd ../app
streamlit run app.py
```

## Results (from the included run)

| Metric     | Score  |
|------------|--------|
| ROC-AUC    | 0.76   |
| Accuracy   | 0.70   |
| Precision  | 0.60   |
| Recall     | 0.56   |
| F1 Score   | 0.58   |

**Top churn drivers:** Contract type (by far the strongest), tech support
availability, number of support calls, tenure, and payment method.

*Note: these numbers come from a synthetic dataset generated for this
project — re-run the scripts yourself to reproduce them, and expect the
exact numbers to vary slightly between runs (there's randomness in both
data generation and model training).*

## What This Project Demonstrates

- End-to-end ML workflow: data prep → train/test split → model training →
  evaluation → deployment as an interactive app
- Understanding of classification metrics (why ROC-AUC/precision/recall
  matter more than accuracy alone for imbalanced problems like churn)
- Practical use of XGBoost, one of the most widely used models in industry
  data science/analytics roles
- Translating a model into a usable business tool (the Streamlit predictor)

## License
MIT
