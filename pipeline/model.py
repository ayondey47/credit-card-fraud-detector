import pandas as pd
import numpy as np
import joblib
import shap
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path('models/fraud_artifacts.pkl')

FEATURE_COLS = [
    'amount',
    'amount_zscore',
    'hour_of_day',
    'is_night',
    'transactions_last_hour',
    'merchant_risk_score',
    'is_international',
    'account_age_days',
    'rule_score',
]

FEATURE_HUMAN = {
    'amount':                 'transaction amount',
    'amount_zscore':          'amount deviation from baseline',
    'hour_of_day':            'time of day',
    'is_night':               'late-night transaction',
    'transactions_last_hour': 'transaction velocity',
    'merchant_risk_score':    'merchant category risk',
    'is_international':       'international transaction',
    'account_age_days':       'account age',
    'rule_score':             'rule-based risk indicators',
}


def train(df: pd.DataFrame) -> dict:
    """Train LR (baseline) and RF (primary) on pipeline-processed data.

    Returns artifacts dict containing models, scaler, and amount normalization stats.
    """
    X = df[FEATURE_COLS].fillna(0)
    y = df['is_fraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    lr = LogisticRegression(class_weight='balanced', max_iter=500, random_state=42)
    lr.fit(X_train_s, y_train)

    rf = RandomForestClassifier(
        n_estimators=100, class_weight='balanced',
        max_depth=8, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    return {
        'rf': rf,
        'lr': lr,
        'scaler': scaler,
        'amount_mean': float(df['amount'].mean()),
        'amount_std': float(df['amount'].std()),
        'feature_cols': FEATURE_COLS,
        'X_test': X_test,
        'y_test': y_test,
    }


def save(artifacts: dict, path: str = str(MODEL_PATH)) -> None:
    """Persist model artifacts to disk."""
    Path(path).parent.mkdir(exist_ok=True)
    saveable = {k: v for k, v in artifacts.items() if k not in ('X_test', 'y_test')}
    joblib.dump(saveable, path)


def load(path: str = str(MODEL_PATH)) -> dict:
    """Load model artifacts from disk."""
    return joblib.load(path)


def predict(df: pd.DataFrame, artifacts: dict, threshold: float = 0.3) -> pd.DataFrame:
    """Score transactions. Returns df with fraud_prob, risk_score, risk_label, reason_codes."""
    df = df.copy()
    rf = artifacts['rf']
    X = df[FEATURE_COLS].fillna(0)

    probs = rf.predict_proba(X)[:, 1]
    df['fraud_prob'] = probs
    df['risk_score'] = (probs * 100).round(1)
    df['risk_label'] = pd.cut(
        probs,
        bins=[-0.001, threshold * 0.5, threshold, 1.001],
        labels=['Low', 'Medium', 'High']
    ).astype(str)

    # SHAP reason codes — batch explainer for efficiency
    explainer = shap.TreeExplainer(rf)
    shap_vals = explainer.shap_values(X)

    # Handle both list-of-arrays and 3D-array SHAP output formats
    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        sv_fraud = np.array(shap_vals[1])       # (n_samples, n_features)
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        sv_fraud = shap_vals[:, :, 1]           # (n_samples, n_features, n_classes)
    else:
        sv_fraud = np.array(shap_vals)

    reason_codes = []
    for i in range(len(df)):
        sv = sv_fraud[i].ravel()                # ensure 1D
        top_idx = np.argsort(sv)[::-1][:3]
        reasons = [
            FEATURE_HUMAN.get(FEATURE_COLS[int(j)], FEATURE_COLS[int(j)])
            for j in top_idx if float(sv[int(j)]) > 0
        ]
        reason_codes.append(reasons)

    df['reason_codes'] = reason_codes
    return df
