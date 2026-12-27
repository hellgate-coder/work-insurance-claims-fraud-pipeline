import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from generate_sample_data import make_claims, write_legacy_sources  # noqa: E402
from pipeline import flag_anomalies, load_all, validate  # noqa: E402

st.set_page_config(page_title="Claims Fraud Pipeline (demo)", layout="wide")
st.title("Insurance Claims Fraud Detection Pipeline")
st.caption("Demo on synthetic claims. Flags are candidates for review, not proof of fraud.")


@st.cache_data
def run_pipeline(n, seed):
    tmp = tempfile.mkdtemp()
    write_legacy_sources(make_claims(n=n, seed=seed), tmp)
    raw = load_all(tmp)
    clean, rejected = validate(raw)
    return flag_anomalies(clean), len(raw), rejected


n = st.sidebar.slider("Synthetic claims", 500, 5000, 3000, step=500)
seed = st.sidebar.number_input("Random seed", value=42, step=1)
scored, loaded, rejected = run_pipeline(n, int(seed))
flagged = scored[scored["flagged"]].sort_values("robust_z", ascending=False)

c1, c2, c3 = st.columns(3)
c1.metric("Claims loaded", f"{loaded:,}")
c2.metric("Rejected (bad amount or duplicate)", f"{rejected:,}")
c3.metric("Flagged for review", f"{len(flagged):,}")

st.subheader("Claim amounts by type")
st.bar_chart(scored.groupby("claim_type")["amount"].median())

st.subheader("Flagged claims")
st.dataframe(flagged[["claim_id", "provider_id", "region", "claim_type", "amount", "robust_z"]], width="stretch")
