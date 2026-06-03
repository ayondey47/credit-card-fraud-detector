import pytest
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pipeline.data_loader import generate_synthetic
from pipeline.features import engineer
from pipeline.rules import score, RULE_WEIGHTS

@pytest.fixture
def engineered_df():
    df = generate_synthetic(n=100)
    return engineer(df, fit=True)

def test_score_adds_rule_score_column(engineered_df):
    result = score(engineered_df)
    assert 'rule_score' in result.columns

def test_score_adds_rule_flags_column(engineered_df):
    result = score(engineered_df)
    assert 'rule_flags' in result.columns

def test_rule_score_in_range(engineered_df):
    result = score(engineered_df)
    assert result['rule_score'].between(0, 100).all()

def test_high_amount_raises_score():
    row = pd.DataFrame([{
        'amount': 99999.0, 'amount_zscore': 8.0, 'hour_of_day': 14,
        'is_night': 0, 'transactions_last_hour': 0, 'merchant_risk_score': 1,
        'is_international': 0, 'account_age_days': 365,
    }])
    result = score(row)
    assert result['rule_score'].iloc[0] >= RULE_WEIGHTS['high_amount']

def test_velocity_raises_score():
    row = pd.DataFrame([{
        'amount': 50.0, 'amount_zscore': 0.1, 'hour_of_day': 14,
        'is_night': 0, 'transactions_last_hour': 5, 'merchant_risk_score': 1,
        'is_international': 0, 'account_age_days': 365,
    }])
    result = score(row)
    assert result['rule_score'].iloc[0] >= RULE_WEIGHTS['velocity']

def test_velocity_flagged_in_rule_flags():
    row = pd.DataFrame([{
        'amount': 50.0, 'amount_zscore': 0.1, 'hour_of_day': 14,
        'is_night': 0, 'transactions_last_hour': 5, 'merchant_risk_score': 1,
        'is_international': 0, 'account_age_days': 365,
    }])
    result = score(row)
    assert 'velocity' in result['rule_flags'].iloc[0]

def test_low_risk_transaction_scores_low():
    row = pd.DataFrame([{
        'amount': 30.0, 'amount_zscore': -0.2, 'hour_of_day': 12,
        'is_night': 0, 'transactions_last_hour': 0, 'merchant_risk_score': 1,
        'is_international': 0, 'account_age_days': 730,
    }])
    result = score(row)
    assert result['rule_score'].iloc[0] < 20
