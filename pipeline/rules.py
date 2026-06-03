import pandas as pd
import numpy as np

RULE_WEIGHTS = {
    'high_amount':        30,
    'velocity':           25,
    'new_account':        20,
    'night':              15,
    'high_risk_merchant': 20,
    'international':      10,
}

RULE_THRESHOLDS = {
    'high_amount_zscore':       3.0,
    'velocity_count':           2,
    'new_account_days':         30,
    'high_risk_merchant_score': 4,
}


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Apply rule engine to an engineered DataFrame.

    Expects columns: amount_zscore, transactions_last_hour, account_age_days,
                     is_night, merchant_risk_score, is_international.

    Adds: rule_score (int, 0-100), rule_flags (list[str] per row).
    """
    df = df.copy()
    scores = pd.Series(0, index=df.index, dtype=int)
    flags: list = [[] for _ in range(len(df))]

    def _apply(mask: pd.Series, rule: str) -> None:
        scores[mask] += RULE_WEIGHTS[rule]
        for loc in np.where(mask.values)[0]:
            flags[loc].append(rule)

    _apply(df['amount_zscore'] > RULE_THRESHOLDS['high_amount_zscore'], 'high_amount')
    _apply(df['transactions_last_hour'] > RULE_THRESHOLDS['velocity_count'], 'velocity')
    _apply(df['account_age_days'] < RULE_THRESHOLDS['new_account_days'], 'new_account')
    _apply(df['is_night'] == 1, 'night')
    _apply(df['merchant_risk_score'] >= RULE_THRESHOLDS['high_risk_merchant_score'], 'high_risk_merchant')
    _apply(df['is_international'] == 1, 'international')

    df['rule_score'] = scores.clip(0, 100)
    df['rule_flags'] = flags
    return df


def flags_to_reasons(flags: list, row: pd.Series) -> list:
    """Convert a rule_flags list to human-readable reason strings."""
    mapping = {
        'high_amount':        lambda r: f"unusual amount (+{r.get('amount_zscore', 0):.1f}σ above baseline)",
        'velocity':           lambda r: f"transaction velocity ({int(r.get('transactions_last_hour', 0))} txn in last hour)",
        'new_account':        lambda r: f"new account ({int(r.get('account_age_days', 0))} days old)",
        'night':              lambda r: f"late-night transaction ({int(r.get('hour_of_day', 0))}:00)",
        'high_risk_merchant': lambda r: "high-risk merchant category",
        'international':      lambda r: "international transaction",
    }
    return [mapping[f](row) for f in flags if f in mapping]
