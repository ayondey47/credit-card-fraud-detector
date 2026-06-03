import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap

from pipeline.data_loader import generate_synthetic, load_csv
from pipeline.features import engineer
from pipeline.rules import score
from pipeline.model import train, predict, save, load as load_model, MODEL_PATH, FEATURE_COLS, FEATURE_HUMAN
from pipeline.evaluate import threshold_analysis

st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="🔍",
    layout="wide",
)

# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource
def get_trained_model():
    """Load saved model or train fresh from synthetic data."""
    if MODEL_PATH.exists():
        return load_model()
    df = generate_synthetic(n=500)
    df = engineer(df, fit=True)
    df = score(df)
    artifacts = train(df)
    save(artifacts)
    return artifacts


@st.cache_data
def run_pipeline(_artifacts: dict, df_json: str, threshold: float) -> pd.DataFrame:
    """Run full pipeline. Accepts serialized df to make caching work."""
    df = pd.read_json(io.StringIO(df_json))
    df = engineer(
        df,
        fit=False,
        amount_mean=_artifacts['amount_mean'],
        amount_std=_artifacts['amount_std'],
    )
    df = score(df)
    return predict(df, _artifacts, threshold=threshold)


@st.cache_data
def shap_importance(_artifacts: dict, df_json: str) -> pd.DataFrame:
    """Compute mean-absolute SHAP per feature. Cached independently of threshold."""
    rf = _artifacts['rf']
    df = pd.read_json(io.StringIO(df_json))
    df = engineer(
        df,
        fit=False,
        amount_mean=_artifacts['amount_mean'],
        amount_std=_artifacts['amount_std'],
    )
    df = score(df)
    X = df[FEATURE_COLS].fillna(0)
    explainer = shap.TreeExplainer(rf)
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        sv = np.array(shap_vals[1])
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        sv = shap_vals[:, :, 1]
    else:
        sv = np.array(shap_vals)
    mean_abs = np.abs(sv).mean(axis=0)
    return pd.DataFrame({
        'feature': [FEATURE_HUMAN.get(f, f) for f in FEATURE_COLS],
        'mean_abs_shap': mean_abs,
    }).sort_values('mean_abs_shap', ascending=True)


def fmt_reasons(codes: list) -> str:
    return "; ".join(codes) if codes else "—"


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Controls")

threshold = st.sidebar.slider(
    "Detection Threshold",
    min_value=0.10, max_value=0.90, value=0.30, step=0.05,
    help="Transactions with fraud probability ≥ threshold are flagged High."
)

fn_cost = st.sidebar.number_input("Cost per missed fraud ($)", value=500, step=50)
fp_cost = st.sidebar.number_input("Cost per false positive ($)", value=25, step=5)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Threshold tradeoff:** Lower = catch more fraud, more false positives. "
    "Higher = fewer false positives, more missed fraud. "
    "This is the core operational decision every fraud team faces daily."
)

# ── Main ──────────────────────────────────────────────────────────────────────

st.title("🔍 Credit Card Fraud Detection Pipeline")
st.markdown(
    "Hybrid rule-based + ML pipeline with SHAP explainability. "
    "Every flagged transaction includes human-readable risk reasons — "
    "the same format required for adverse action notices under Reg B/E."
)

data_source = st.radio(
    "Data source", ["Demo data (synthetic)", "Upload CSV"], horizontal=True
)

df_raw = None
if data_source == "Demo data (synthetic)":
    df_raw = generate_synthetic(n=500)
    st.success("Loaded 500 synthetic transactions (8% fraud — account takeover, velocity attacks, card testing)")
else:
    uploaded = st.file_uploader(
        "Upload transaction CSV", type="csv",
        help="Required: transaction_id, customer_id, timestamp, amount, merchant_category, is_international, account_age_days"
    )
    if uploaded:
        df_raw = load_csv(uploaded)
        st.success(f"Loaded {len(df_raw):,} transactions")

if df_raw is None:
    st.info("Select a data source above to begin.")
    st.stop()

artifacts = get_trained_model()
with st.spinner("Scoring transactions..."):
    result = run_pipeline(artifacts, df_raw.to_json(), threshold)

# ── Summary metrics ───────────────────────────────────────────────────────────

total = len(result)
n_high = (result['risk_label'] == 'High').sum()
n_med  = (result['risk_label'] == 'Medium').sum()
flag_pct = n_high / total * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions",   f"{total:,}")
c2.metric("High Risk",      f"{n_high:,}", f"{flag_pct:.1f}% flagged")
c3.metric("Medium Risk",    f"{n_med:,}")
c4.metric("Avg Risk Score", f"{result['risk_score'].mean():.1f}")

st.markdown("---")

# ── Charts ────────────────────────────────────────────────────────────────────

col_l, col_r = st.columns(2)

with col_l:
    st.subheader("Threshold Analysis")
    y_true = result['is_fraud'].values if 'is_fraud' in result.columns else np.zeros(total)
    ta = threshold_analysis(y_true, result['fraud_prob'].values, fn_cost=fn_cost, fp_cost=fp_cost)
    fig_t = px.line(
        ta, x='threshold', y=['recall', 'precision', 'fbeta_0.5'],
        labels={'value': 'Rate', 'variable': 'Metric'},
        title=f"Precision / Recall / F-beta — current threshold: {threshold:.2f}",
    )
    fig_t.add_vline(x=threshold, line_dash="dash", line_color="red",
                    annotation_text="Current", annotation_position="top right")
    st.plotly_chart(fig_t, use_container_width=True)

with col_r:
    st.subheader("Risk Score Distribution")
    fig_d = px.histogram(
        result, x='risk_score', color='risk_label',
        color_discrete_map={'Low': '#2ecc71', 'Medium': '#f39c12', 'High': '#e74c3c'},
        nbins=30,
        title="Fraud risk scores across all transactions",
    )
    st.plotly_chart(fig_d, use_container_width=True)

# ── SHAP feature importance ───────────────────────────────────────────────────

st.subheader("Top Risk Drivers (SHAP — mean absolute impact)")
shap_df = shap_importance(artifacts, df_raw.to_json())

fig_s = px.bar(
    shap_df, x='mean_abs_shap', y='feature', orientation='h',
    title="Which features drive fraud predictions most",
    labels={'mean_abs_shap': 'Mean |SHAP value|', 'feature': ''},
)
st.plotly_chart(fig_s, use_container_width=True)

# ── Results table ─────────────────────────────────────────────────────────────

st.subheader("Transaction Results")

label_filter = st.multiselect(
    "Filter by risk label", ['High', 'Medium', 'Low'], default=['High', 'Medium']
)

display = result[result['risk_label'].isin(label_filter)].copy()
display['reason_codes'] = display['reason_codes'].apply(fmt_reasons)

show_cols = [c for c in [
    'transaction_id', 'customer_id', 'amount', 'merchant_category',
    'risk_score', 'risk_label', 'reason_codes'
] if c in display.columns]

st.dataframe(
    display[show_cols].sort_values('risk_score', ascending=False),
    use_container_width=True,
    height=420,
)

if st.button("📥 Export flagged transactions to Excel"):
    out = result[result['risk_label'] == 'High'].copy()
    out['reason_codes'] = out['reason_codes'].apply(fmt_reasons)
    out.to_excel('flagged_transactions.xlsx', index=False)
    st.success("Saved flagged_transactions.xlsx")
