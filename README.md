# Credit Card Fraud Detection ML Pipeline

> Detects fraudulent transactions using a hybrid rule-based + machine learning approach, producing explainable risk scores with human-readable reason codes — the same output format required for adverse action notices under Reg B/E.

![Streamlit Demo](docs/assets/streamlit_screenshot.png)

---

## What makes this different

Most fraud detection portfolios run Logistic Regression on Kaggle's creditcard.csv and call it done. This project:

- Fires a **rule engine first** (velocity, amount outliers, merchant risk, account age) — mirroring how production fraud systems actually work
- Uses **SHAP values** to generate per-transaction reason codes: *"High risk: transaction velocity (3 in 4 min), late-night hour, high-risk merchant category"*
- Shows **cost-aware evaluation**: interactive threshold slider lets you see exactly how false positive rate vs. fraud catch rate changes — the tradeoff every fraud ops team lives with daily
- Uses **synthetic data designed around real fraud patterns** (account takeover, card testing, velocity attacks) to demonstrate domain knowledge, not just dataset-fitting

---

## How it works

### Architecture

```
CSV Input
   ↓
data_loader  →  validate schema, normalize columns
   ↓
features     →  velocity, amount z-score, time-of-day, merchant risk score
   ↓
rules        →  fire threshold rules → 0-100 risk score + rule flags
   ↓
model        →  Random Forest (rule score + engineered features) → fraud_prob
   ↓
SHAP         →  top 3 positive contributors → reason code strings
   ↓
Output: risk_score, risk_label (Low/Med/High), reason_codes[]
```

### Why rules feed into the model

In production fraud systems, rules exist for regulatory defensibility and speed — not as a replacement for ML. This design uses rule outputs as ML features, treating the rule engine as a domain-knowledge encoder. The model learns non-linear combinations the rules alone miss; the rules provide the "prior" that anchors predictions to known fraud patterns. This is a documented architectural choice, not default pipeline wiring.

### Evaluation framework

False negatives (missed fraud) and false positives (blocked legitimate transactions) have asymmetric costs. This project uses:
- **Cost-weighted confusion matrix**: configurable FN cost (fraud loss) vs FP cost (customer friction + investigation)
- **F-beta score (β=0.5)**: precision-weighted, reflecting that false positives are operationally costly
- **Threshold analysis**: precision/recall/F-beta across all thresholds — visualized interactively in the Streamlit app

### Regulatory mapping

| Rule/Feature | Regulatory Concept |
|---|---|
| SHAP reason codes | Adverse action notice (Reg B, 12 CFR 202) |
| Velocity flag | BSA SAR velocity indicators |
| Amount deviation | AML structuring detection (BSA/FinCEN) |
| Account age | New account fraud (Reg E dispute resolution) |

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detector.git
cd credit-card-fraud-detector
pip install -r requirements.txt
streamlit run app.py
```

To use the Kaggle benchmark dataset, download [creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/kaggle/`.

---

## Technical Details

**Datasets:**
- Synthetic (500 transactions, 8% fraud rate): generated in `pipeline/data_loader.py` with realistic fraud patterns — account takeover (new account + international + high amount), card testing (velocity + small amounts), velocity attacks
- Kaggle creditcard.csv (284,807 transactions, 0.17% fraud): 28 PCA-anonymized features; used in notebook for benchmark metrics

**Models:** Logistic Regression (baseline) + Random Forest (primary), both with `class_weight='balanced'` for imbalance handling

**Key metrics:** Precision-recall AUC, F-beta (β=0.5), cost-weighted confusion matrix

---

*Built with Python, scikit-learn, SHAP, Streamlit, pandas*
