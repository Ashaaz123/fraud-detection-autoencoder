import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = Path("outputs")
metrics_path = OUT_DIR / "metrics.json"
scored_path = OUT_DIR / "scored_test.csv"

if not metrics_path.exists() or not scored_path.exists():
    raise FileNotFoundError("Run `python train.py` before running `evaluate.py`.")

data = json.loads(metrics_path.read_text(encoding="utf-8"))
df = pd.read_csv(scored_path)

print(f"Normal Training Samples : {data['train_normal_rows']}")
print(f"Held-Out Test Samples   : {data['test_total_rows']}")
print(f"Selected Cutoff (P{data['threshold_percentile']}): {data['threshold']:.6f}\n")

rows = []
for model_name, m in data["models"].items():
    rows.append({
        "Model": model_name,
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1": m["f1"],
        "Fraud Caught": f"{m['fraud_caught']}/{m['total_test_fraud']}",
        "Total Flagged": m["flagged_count"],
    })

comparison_df = pd.DataFrame(rows)
print("=== Model Comparison (Unsupervised Training) ===")
print(comparison_df.to_string(index=False))

sweep_df = pd.DataFrame(data["threshold_sweep"])
print("\n=== Autoencoder Threshold Trade-Off ===")
print(sweep_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.5))
normal_err = df[df["actual_class"] == 0]["recon_error"]
fraud_err = df[df["actual_class"] == 1]["recon_error"]

ax.hist(normal_err.clip(upper=normal_err.quantile(0.995)), bins=45, alpha=0.65, label="Normal (Class 0)", density=True)
ax.hist(fraud_err.clip(upper=normal_err.quantile(0.995)), bins=35, alpha=0.65, label="Fraud (Class 1)", density=True)
ax.axvline(data["threshold"], color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({data['threshold']:.3f})")
ax.set_title("Reconstruction MSE Distribution: Normal vs. Fraud")
ax.set_xlabel("Mean Squared Reconstruction Error")
ax.set_ylabel("Density")
ax.legend()
plt.tight_layout()
plot_path = OUT_DIR / "reconstruction_error_dist.png"
plt.savefig(plot_path, dpi=150)
print(f"\nSaved error distribution chart to {plot_path}")

flagged = df[df["ae_flagged"] == 1].sort_values("recon_error", ascending=False)
print("\n=== Top 5 Flagged Transactions ===")
print(flagged[["recon_error", "actual_class", "flag_reason"]].head(5).to_string(index=False))
