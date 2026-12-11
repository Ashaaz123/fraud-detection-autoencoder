import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud Detection — Autoencoder Audit", layout="wide")
st.title("Unsupervised Fraud Detection Using Autoencoders")
st.write("Transactions are scored using reconstruction error from an autoencoder trained exclusively on normal activity.")

metrics_file = Path("outputs/metrics.json")
scored_file = Path("outputs/scored_test.csv")

if not metrics_file.exists() or not scored_file.exists():
    st.warning("Outputs not found. Run `python train.py` first to train the model and score transactions.")
    st.stop()

metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
df = pd.read_csv(scored_file)

ae_stats = metrics["models"]["Autoencoder"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Precision", f"{ae_stats['precision']:.2%}")
c2.metric("Recall", f"{ae_stats['recall']:.2%}")
c3.metric("F1 Score", f"{ae_stats['f1']:.4f}")
c4.metric("Known Fraud Caught", f"{ae_stats['fraud_caught']} / {ae_stats['total_test_fraud']}")

with st.expander("Model Benchmark Comparison (Trained on Normal Data Only)", expanded=False):
    bench_rows = []
    for name, vals in metrics["models"].items():
        bench_rows.append({
            "Model": name,
            "Precision": vals["precision"],
            "Recall": vals["recall"],
            "F1": vals["f1"],
            "Fraud Caught": f"{vals['fraud_caught']}/{vals['total_test_fraud']}",
            "Flagged Alerts": vals["flagged_count"],
        })
    st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

st.subheader("Inspect Flagged Transactions")
col_left, col_right = st.columns([2, 1])

with col_left:
    min_err = st.slider(
        "Reconstruction MSE Cutoff",
        min_value=float(df["recon_error"].min()),
        max_value=float(df["recon_error"].quantile(0.999)),
        value=float(metrics["threshold"]),
        step=0.01,
    )

with col_right:
    only_flagged = st.checkbox("Only show alerts above saved threshold", value=True)
    label_filter = st.selectbox("Ground Truth Filter (Evaluation Only)", ["All", "Fraud Only (1)", "Normal Only (0)"])

filtered = df[df["recon_error"] >= min_err].copy()
if only_flagged:
    filtered = filtered[filtered["ae_flagged"] == 1]
if label_filter == "Fraud Only (1)":
    filtered = filtered[filtered["actual_class"] == 1]
elif label_filter == "Normal Only (0)":
    filtered = filtered[filtered["actual_class"] == 0]

filtered = filtered.sort_values("recon_error", ascending=False)

st.write(f"Showing **{len(filtered)}** transactions (saved threshold = `{metrics['threshold']:.6f}`).")

display_cols = ["recon_error", "ae_flagged", "actual_class", "flag_reason"]
if "Amount" in filtered.columns:
    display_cols.insert(0, "Amount")
if "Time" in filtered.columns:
    display_cols.insert(0, "Time")

st.dataframe(filtered[display_cols].head(250), use_container_width=True, hide_index=True)

if not filtered.empty:
    st.subheader("Single Transaction Breakdown")
    selected_idx = st.number_input("Row position in filtered view (0 = highest error)", min_value=0, max_value=min(len(filtered) - 1, 249), value=0, step=1)
    row = filtered.iloc[int(selected_idx)]
    st.info(
        f"**Reconstruction Error:** {row['recon_error']:.4f} | "
        f"**Flagged:** {'Yes' if row['ae_flagged'] == 1 else 'No'} | "
        f"**Actual Label:** {'Fraud (1)' if row['actual_class'] == 1 else 'Normal (0)'}\n\n"
        f"**Primary Drivers:** {row['flag_reason']}"
    )
