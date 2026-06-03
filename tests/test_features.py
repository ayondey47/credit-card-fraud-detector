import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pipeline.data_loader import generate_synthetic
from pipeline.features import engineer, FEATURE_COLS

@pytest.fixture
def sample_df():
    return generate_synthetic(n=100)

def test_engineer_adds_all_feature_cols(sample_df):
    result = engineer(sample_df)
    for col in FEATURE_COLS:
        assert col in result.columns, f"missing feature column: {col}"

def test_hour_of_day_range(sample_df):
    result = engineer(sample_df)
    assert result['hour_of_day'].between(0, 23).all()

def test_is_night_is_binary(sample_df):
    result = engineer(sample_df)
    assert set(result['is_night'].unique()).issubset({0, 1})

def test_velocity_nonnegative(sample_df):
    result = engineer(sample_df)
    assert (result['transactions_last_hour'] >= 0).all()

def test_amount_zscore_roughly_standard(sample_df):
    result = engineer(sample_df, fit=True)
    assert abs(result['amount_zscore'].mean()) < 0.5
    assert 0.5 < result['amount_zscore'].std() < 2.0

def test_merchant_risk_score_range(sample_df):
    result = engineer(sample_df)
    assert result['merchant_risk_score'].between(1, 5).all()

def test_original_columns_preserved(sample_df):
    result = engineer(sample_df)
    for col in sample_df.columns:
        assert col in result.columns
