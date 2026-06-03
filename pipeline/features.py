import pandas as pd
import numpy as np
from typing import Optional, Tuple

MERCHANT_RISK = {
    'grocery': 1,
    'gas_station': 2,
    'restaurant': 1,
    'online_retail': 3,
    'atm': 4,
    'online_gambling': 5,
    'travel': 3,
    'electronics': 4,
}

FEATURE_COLS = [
    'amount',
    'amount_zscore',
    'hour_of_day',
    'is_night',
    'transactions_last_hour',
    'merchant_risk_score',
    'is_international',
    'account_age_days',
]

_amount_mean: float = 0.0
_amount_std: float = 1.0


def _compute_velocity(df: pd.DataFrame) -> pd.Series:
    """Count same-customer transactions in the preceding 1 hour."""
    ts = pd.to_datetime(df['timestamp'])
    result = pd.Series(0, index=df.index, dtype=int)
    for _, idxs in df.groupby('customer_id').groups.items():
        cust_ts = ts[idxs].sort_values()
        for i, (idx, t) in enumerate(cust_ts.items()):
            hour_ago = t - pd.Timedelta(hours=1)
            count = int((cust_ts.iloc[:i] >= hour_ago).sum())
            result[idx] = count
    return result


def engineer(
    df: pd.DataFrame,
    fit: bool = False,
    amount_mean: Optional[float] = None,
    amount_std: Optional[float] = None,
) -> pd.DataFrame:
    """Add engineered features to a transaction DataFrame.

    Args:
        df: Raw transaction DataFrame.
        fit: If True, compute amount mean/std from this data (training).
        amount_mean: Pre-computed mean for inference mode.
        amount_std: Pre-computed std for inference mode.

    Returns:
        DataFrame with FEATURE_COLS added (original columns preserved).
    """
    global _amount_mean, _amount_std

    df = df.copy()
    ts = pd.to_datetime(df['timestamp'])

    df['hour_of_day'] = ts.dt.hour
    df['is_night'] = ts.dt.hour.between(1, 5).astype(int)

    if fit:
        _amount_mean = float(df['amount'].mean())
        _amount_std = float(df['amount'].std())
    elif amount_mean is not None:
        _amount_mean = float(amount_mean)
        _amount_std = float(amount_std) if amount_std is not None else 1.0

    std = _amount_std if _amount_std > 0 else 1.0
    df['amount_zscore'] = (df['amount'] - _amount_mean) / std

    df['transactions_last_hour'] = _compute_velocity(df)
    df['merchant_risk_score'] = df['merchant_category'].map(MERCHANT_RISK).fillna(2).astype(int)

    return df


def get_stats() -> Tuple[float, float]:
    """Return fitted amount mean and std for saving alongside the model."""
    return _amount_mean, _amount_std
