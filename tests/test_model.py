import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pipeline.data_loader import generate_synthetic
from pipeline.features import engineer
from pipeline.rules import score
from pipeline.model import train, predict, FEATURE_COLS

@pytest.fixture
def pipeline_df():
    df = generate_synthetic(n=300)
    df = engineer(df, fit=True)
    df = score(df)
    return df

def test_train_returns_artifacts(pipeline_df):
    artifacts = train(pipeline_df)
    assert 'rf' in artifacts
    assert 'lr' in artifacts
    assert 'amount_mean' in artifacts
    assert 'amount_std' in artifacts

def test_predict_adds_required_columns(pipeline_df):
    artifacts = train(pipeline_df)
    result = predict(pipeline_df, artifacts)
    assert 'fraud_prob' in result.columns
    assert 'risk_label' in result.columns
    assert 'reason_codes' in result.columns
    assert 'risk_score' in result.columns

def test_fraud_prob_in_range(pipeline_df):
    artifacts = train(pipeline_df)
    result = predict(pipeline_df, artifacts)
    assert result['fraud_prob'].between(0, 1).all()

def test_risk_label_values(pipeline_df):
    artifacts = train(pipeline_df)
    result = predict(pipeline_df, artifacts)
    assert set(result['risk_label'].unique()).issubset({'Low', 'Medium', 'High'})

def test_risk_score_in_range(pipeline_df):
    artifacts = train(pipeline_df)
    result = predict(pipeline_df, artifacts)
    assert result['risk_score'].between(0, 100).all()

def test_reason_codes_are_lists(pipeline_df):
    artifacts = train(pipeline_df)
    result = predict(pipeline_df, artifacts)
    assert all(isinstance(r, list) for r in result['reason_codes'])
