"""End-to-end smoke test: raw transaction data → risk score + label + reason codes."""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pipeline.data_loader import generate_synthetic
from pipeline.features import engineer
from pipeline.rules import score
from pipeline.model import train, predict, save, load
from pipeline.evaluate import threshold_analysis


def test_full_pipeline_smoke():
    df = generate_synthetic(n=300, seed=1)
    assert len(df) == 300

    df = engineer(df, fit=True)
    assert 'amount_zscore' in df.columns
    assert 'transactions_last_hour' in df.columns

    df = score(df)
    assert 'rule_score' in df.columns
    assert df['rule_score'].between(0, 100).all()

    artifacts = train(df)
    assert 'rf' in artifacts

    result = predict(df, artifacts, threshold=0.3)
    assert 'fraud_prob' in result.columns
    assert 'risk_label' in result.columns
    assert 'reason_codes' in result.columns
    assert result['risk_label'].isin(['Low', 'Medium', 'High']).all()

    assert (result['risk_label'] == 'High').sum() > 0, "No High-risk transactions — model not learning"

    high_risk = result[result['risk_label'] == 'High']
    assert all(isinstance(r, list) for r in high_risk['reason_codes'])

    save(artifacts, 'models/fraud_artifacts.pkl')
    loaded = load('models/fraud_artifacts.pkl')
    result2 = predict(df.head(10), loaded, threshold=0.3)
    assert len(result2) == 10


def test_threshold_analysis_smoke():
    df = generate_synthetic(n=300, seed=2)
    df = engineer(df, fit=True)
    df = score(df)
    artifacts = train(df)
    result = predict(df, artifacts)

    ta = threshold_analysis(df['is_fraud'].values, result['fraud_prob'].values)
    assert len(ta) > 0
    assert 'threshold' in ta.columns
    assert 'fbeta_0.5' in ta.columns
    assert 'total_cost' in ta.columns
