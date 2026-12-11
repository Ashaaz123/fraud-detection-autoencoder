from pathlib import Path
import numpy as np
import pandas as pd


def create_synthetic_creditcard_csv(output_path: Path, n_samples: int = 12000, fraud_ratio: float = 0.015, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_fraud = max(25, int(n_samples * fraud_ratio))
    n_normal = n_samples - n_fraud

    normal_v = rng.normal(0.0, 1.0, size=(n_normal, 28))
    normal_v[:, 1] = 0.6 * normal_v[:, 0] + rng.normal(0, 0.8, size=n_normal)
    normal_v[:, 3] = -0.5 * normal_v[:, 2] + rng.normal(0, 0.85, size=n_normal)
    normal_time = np.sort(rng.uniform(0, 172800, size=n_normal))
    normal_amount = np.round(rng.lognormal(mean=3.2, sigma=1.1, size=n_normal), 2)

    fraud_v = rng.normal(0.0, 1.35, size=(n_fraud, 28))
    fraud_v[:, 3] += rng.uniform(2.5, 4.5, size=n_fraud)
    fraud_v[:, 11] -= rng.uniform(2.8, 5.0, size=n_fraud)
    fraud_v[:, 13] -= rng.uniform(3.0, 5.5, size=n_fraud)
    fraud_v[:, 16] -= rng.uniform(2.5, 4.8, size=n_fraud)
    fraud_time = rng.uniform(0, 172800, size=n_fraud)
    fraud_amount = np.round(rng.lognormal(mean=4.4, sigma=1.3, size=n_fraud), 2)

    X_normal = np.column_stack([normal_time, normal_v, normal_amount, np.zeros(n_normal, dtype=int)])
    X_fraud = np.column_stack([fraud_time, fraud_v, fraud_amount, np.ones(n_fraud, dtype=int)])

    combined = np.vstack([X_normal, X_fraud])
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    df = pd.DataFrame(combined, columns=cols)
    df["Class"] = df["Class"].astype(int)
    df = df.sort_values("Time").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic dataset at {output_path} ({len(df)} rows, {df['Class'].sum()} fraud cases).")


if __name__ == "__main__":
    create_synthetic_creditcard_csv(Path("data/creditcard.csv"))
