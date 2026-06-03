import pandas as pd
import numpy as np
from pathlib import Path

VALID_MERCHANTS = [
    'grocery', 'gas_station', 'restaurant', 'online_retail',
    'atm', 'online_gambling', 'travel', 'electronics'
]


def load_csv(path: str) -> pd.DataFrame:
    """Load a transaction CSV and normalize column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip()
    return df


def generate_synthetic(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic transaction data with realistic fraud patterns.

    Three fraud patterns:
    - Account takeover: new account + international + high amount + night
    - Velocity attack: same customer, rapid transactions, high-risk merchant
    - Card testing: moderate amounts, gambling/ATM merchants, new account
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(3, int(n * 0.08))
    n_legit = n - n_fraud

    # Legitimate transactions — daytime, normal amounts, common merchants
    legit_timestamps = pd.date_range('2024-01-01 08:00:00', periods=n_legit, freq='8min')
    legit = pd.DataFrame({
        'transaction_id': [f'T{i:05d}' for i in range(n_legit)],
        'customer_id': [f'C{rng.integers(1, 80):03d}' for _ in range(n_legit)],
        'timestamp': legit_timestamps.strftime('%Y-%m-%d %H:%M:%S'),
        'amount': np.round(rng.lognormal(mean=3.8, sigma=0.9, size=n_legit), 2),
        'merchant_category': rng.choice(
            ['grocery', 'gas_station', 'restaurant', 'online_retail', 'travel'],
            size=n_legit
        ),
        'is_international': rng.choice([0, 1], p=[0.92, 0.08], size=n_legit),
        'account_age_days': rng.integers(60, 3650, size=n_legit),
        'is_fraud': 0,
    })

    n_ato = n_fraud // 3
    n_vel = n_fraud // 3
    n_card = n_fraud - n_ato - n_vel

    # Pattern 1: Account takeover — new account, night, international, high amount
    ato_base = pd.Timestamp('2024-01-15 02:30:00')
    ato = pd.DataFrame({
        'transaction_id': [f'T{i:05d}' for i in range(n_legit, n_legit + n_ato)],
        'customer_id': [f'C{rng.integers(90, 95):03d}' for _ in range(n_ato)],
        'timestamp': [
            (ato_base + pd.Timedelta(minutes=int(m))).strftime('%Y-%m-%d %H:%M:%S')
            for m in rng.integers(0, 120, size=n_ato)
        ],
        'amount': np.round(rng.lognormal(mean=6.2, sigma=0.5, size=n_ato), 2),
        'merchant_category': rng.choice(['electronics', 'online_retail'], size=n_ato),
        'is_international': np.ones(n_ato, dtype=int),
        'account_age_days': rng.integers(1, 20, size=n_ato),
        'is_fraud': 1,
    })

    # Pattern 2: Velocity attack — rapid transactions, same cluster of customers
    vel_base = pd.Timestamp('2024-02-01 03:15:00')
    vel = pd.DataFrame({
        'transaction_id': [f'T{i:05d}' for i in range(n_legit + n_ato, n_legit + n_ato + n_vel)],
        'customer_id': [f'C{rng.integers(95, 100):03d}' for _ in range(n_vel)],
        'timestamp': [
            (vel_base + pd.Timedelta(minutes=int(m))).strftime('%Y-%m-%d %H:%M:%S')
            for m in rng.integers(0, 20, size=n_vel)
        ],
        'amount': np.round(rng.uniform(5, 50, size=n_vel), 2),
        'merchant_category': rng.choice(['atm', 'online_gambling'], size=n_vel),
        'is_international': rng.choice([0, 1], p=[0.5, 0.5], size=n_vel),
        'account_age_days': rng.integers(5, 60, size=n_vel),
        'is_fraud': 1,
    })

    # Pattern 3: Card testing — high-risk merchants, new accounts
    card_base = pd.Timestamp('2024-03-10 01:00:00')
    card = pd.DataFrame({
        'transaction_id': [f'T{i:05d}' for i in range(n_legit + n_ato + n_vel, n)],
        'customer_id': [f'C{rng.integers(100, 105):03d}' for _ in range(n_card)],
        'timestamp': [
            (card_base + pd.Timedelta(hours=int(h))).strftime('%Y-%m-%d %H:%M:%S')
            for h in rng.integers(0, 6, size=n_card)
        ],
        'amount': np.round(rng.lognormal(mean=5.5, sigma=0.7, size=n_card), 2),
        'merchant_category': rng.choice(['online_gambling', 'atm', 'electronics'], size=n_card),
        'is_international': rng.choice([0, 1], p=[0.4, 0.6], size=n_card),
        'account_age_days': rng.integers(1, 30, size=n_card),
        'is_fraud': 1,
    })

    df = pd.concat([legit, ato, vel, card], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
