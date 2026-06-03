import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pipeline.data_loader import load_csv, generate_synthetic
from tests.schemas import Transaction
from pydantic import ValidationError

def test_generate_synthetic_shape():
    df = generate_synthetic(n=100)
    assert len(df) == 100
    assert 'is_fraud' in df.columns

def test_generate_synthetic_has_fraud():
    df = generate_synthetic(n=200)
    assert df['is_fraud'].sum() > 0, "synthetic data should contain fraud cases"

def test_generate_synthetic_required_columns():
    df = generate_synthetic(n=50)
    required = ['transaction_id', 'customer_id', 'timestamp', 'amount',
                 'merchant_category', 'is_international', 'account_age_days', 'is_fraud']
    for col in required:
        assert col in df.columns, f"missing column: {col}"

def test_schema_rejects_negative_amount():
    with pytest.raises(ValidationError):
        Transaction(
            transaction_id='T001', customer_id='C001', timestamp='2024-01-01 12:00:00',
            amount=-50.0, merchant_category='grocery', is_international=0, account_age_days=365
        )

def test_schema_rejects_unknown_merchant():
    with pytest.raises(ValidationError):
        Transaction(
            transaction_id='T001', customer_id='C001', timestamp='2024-01-01 12:00:00',
            amount=50.0, merchant_category='casino', is_international=0, account_age_days=365
        )

def test_schema_accepts_valid_transaction():
    t = Transaction(
        transaction_id='T001', customer_id='C001', timestamp='2024-01-01 12:00:00',
        amount=50.0, merchant_category='grocery', is_international=0, account_age_days=365
    )
    assert t.amount == 50.0
