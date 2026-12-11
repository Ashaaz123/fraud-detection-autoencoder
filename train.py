import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import tensorflow as tf
from tensorflow.keras import layers, models

from generate_sample_data import create_synthetic_creditcard_csv

DATA_PATH = Path("data/creditcard.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def build_autoencoder(input_dim: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(32, activation="relu")(inputs)
    x = layers.Dropout(0.1)(x)
    encoded = layers.Dense(12, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(encoded)
    outputs = layers.Dense(input_dim, activation="linear")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def pick_threshold(errors: np.ndarray, percentile: float = 98.5) -> float:
    return float(np.percentile(errors, percentile))


def main():
    if not DATA_PATH.exists():
        print("data/creditcard.csv not found. Generating sample transaction dataset...")
        create_synthetic_creditcard_csv(DATA_PATH)

    df = pd.read_csv(DATA_PATH)
    if "Class" not in df.columns:
        raise ValueError("Dataset must contain a binary 'Class' column (0 = normal, 1 = fraud) for evaluation.")

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].copy()
    y = df["Class"].astype(int).values

    # Stratified split so the held-out test split keeps the real fraud proportion
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Filter strictly to normal transactions (Class == 0) for unsupervised training
    X_normal_train = X_train_all[y_train_all == 0]

    scaler = StandardScaler()
    X_norm_train_scaled = scaler.fit_transform(X_normal_train)
    X_test_scaled = scaler.transform(X_test)

    tf.random.set_seed(42)
    np.random.seed(42)

    ae = build_autoencoder(X_norm_train_scaled.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    ae.fit(
        X_norm_train_scaled,
        X_norm_train_scaled,
        validation_split=0.15,
        epochs=30,
        batch_size=256,
        callbacks=[early_stop],
        verbose=1,
    )

    train_recon = ae.predict(X_norm_train_scaled, batch_size=512, verbose=0)
    train_mse = np.mean((X_norm_train_scaled - train_recon) ** 2, axis=1)
    threshold = pick_threshold(train_mse, percentile=98.5)

    reconstructed_test = ae.predict(X_test_scaled, batch_size=512, verbose=0)
    per_feature_sq_err = (X_test_scaled - reconstructed_test) ** 2
    recon_mse = np.mean(per_feature_sq_err, axis=1)
    ae_preds = (recon_mse >= threshold).astype(int)

    iso = IsolationForest(contamination=0.015, random_state=42, n_jobs=-1)
    iso.fit(X_norm_train_scaled)
    iso_preds = (iso.predict(X_test_scaled) == -1).astype(int)

    ocsvm = OneClassSVM(kernel="rbf", nu=0.015, gamma="scale")
    ocsvm.fit(X_norm_train_scaled[:15000])
    ocsvm_preds = (ocsvm.predict(X_test_scaled) == -1).astype(int)

    results = {}
    for name, preds in [
        ("Autoencoder", ae_preds),
        ("IsolationForest", iso_preds),
        ("OneClassSVM", ocsvm_preds),
    ]:
        caught = int(np.sum((preds == 1) & (y_test == 1)))
        total_fraud = int(np.sum(y_test == 1))
        results[name] = {
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "fraud_caught": caught,
            "total_test_fraud": total_fraud,
            "flagged_count": int(np.sum(preds == 1)),
        }
        print(f"\n--- {name} ---")
        print(classification_report(y_test, preds, digits=4, zero_division=0))

    sweep = []
    for pct in [95.0, 97.0, 98.0, 98.5, 99.0, 99.5]:
        t = pick_threshold(train_mse, percentile=pct)
        p_hat = (recon_mse >= t).astype(int)
        sweep.append({
            "percentile": pct,
            "threshold": round(t, 6),
            "precision": round(float(precision_score(y_test, p_hat, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, p_hat, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, p_hat, zero_division=0)), 4),
            "fraud_caught": int(np.sum((p_hat == 1) & (y_test == 1))),
            "flagged_count": int(np.sum(p_hat == 1)),
        })

    joblib.dump(scaler, OUT_DIR / "scaler.joblib")
    ae.save(OUT_DIR / "autoencoder.keras")

    test_scored = X_test.copy()
    test_scored["actual_class"] = y_test
    test_scored["recon_error"] = np.round(recon_mse, 6)
    test_scored["ae_flagged"] = ae_preds
    test_scored["iso_flagged"] = iso_preds
    test_scored["ocsvm_flagged"] = ocsvm_preds

    top_reasons = []
    for row_err in per_feature_sq_err:
        top_idx = np.argsort(row_err)[::-1][:3]
        reason_str = ", ".join(
            f"{feature_cols[i]} (sq_err={row_err[i]:.2f})" for i in top_idx
        )
        top_reasons.append(reason_str)
    test_scored["flag_reason"] = top_reasons

    summary = {
        "threshold_percentile": 98.5,
        "threshold": round(threshold, 6),
        "train_normal_rows": int(len(X_normal_train)),
        "test_total_rows": int(len(X_test)),
        "models": results,
        "threshold_sweep": sweep,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    test_scored.to_csv(OUT_DIR / "scored_test.csv", index=False)
    print("Saved model, metrics, and scored test set to outputs/.")


if __name__ == "__main__":
    main()
