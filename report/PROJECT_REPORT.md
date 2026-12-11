# Technical Write-Up: Fraud Detection Using Autoencoders

## 1. Problem Framing & Unsupervised Approach

In production payment networks, confirmed fraud represents a small fraction of total transactions, and fraudsters continuously adapt their tactics. Supervised classifiers trained on historical fraud labels suffer from extreme class imbalance and struggle to detect novel attack patterns that were not present in past training logs.

To detect anomalies without relying on labelled fraud examples during training, this system frames fraud detection as **one-class reconstruction learning**:

1. **Stratified Hold-Out Split:** The dataset is split 75% / 25% using stratification so the held-out test set preserves the true fraud ratio.
2. **Strict Normal-Only Training:** Every transaction with `Class == 1` is removed from the training partition prior to scaling and model fitting. `StandardScaler`, the Autoencoder, Isolation Forest, and One-Class SVM learn exclusively from normal transactions (`Class == 0`).
3. **Undercomplete Bottleneck Autoencoder:** A symmetric neural network (`30 -> 32 -> 12 -> 32 -> 30`) compresses standardized transaction features (`Time`, `V1`–`V28`, `Amount`) into a 12-dimensional latent bottleneck with `0.1` dropout and early stopping. Because the bottleneck cannot pass arbitrary noise, the network learns the underlying correlations of routine transactions.
4. **Reconstruction Error & Feature Attribution:** During evaluation on unseen transactions, Mean Squared Error (MSE) between the scaled input $x$ and reconstruction $\hat{x}$ acts as the anomaly score. Per-feature squared errors $(x_i - \hat{x}_i)^2$ are ranked per transaction so the Streamlit dashboard displays the top three features responsible for each alert.

---

## 2. Threshold Selection & Precision–Recall Trade-Offs

Converting continuous reconstruction MSE into binary fraud alerts requires selecting a decision threshold $\tau$ without peeking at test labels.

- **Percentile-Based Cutoff:** We set $\tau$ at the **98.5th percentile** of reconstruction errors observed on the normal training set (`1.034617`). This bounds the expected false-positive rate on routine activity at roughly 1.5% while requiring zero fraud labels.
- **Operational Trade-Offs:**
  - **Lower Threshold (e.g., 95.0th percentile):** Captures borderline anomalies and increases **recall** (more fraud caught), but triggers more false positives on unusual legitimate purchases, reducing **precision** and increasing manual review workload.
  - **Higher Threshold (e.g., 99.5th percentile):** Keeps alert volume low and maximizes **precision**, ensuring high confidence per alert, but misses subtle fraud cases whose reconstruction error overlaps with normal edge cases.

| Normal Percentile | MSE Threshold | Precision | Recall | F1 Score | Fraud Caught | Flagged Alerts |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 95.0% | 0.892417 | 0.2074 | 1.0000 | 0.3435 | 45 / 45 | 217 |
| 97.0% | 0.960620 | 0.3041 | 1.0000 | 0.4663 | 45 / 45 | 148 |
| 98.0% | 1.002688 | 0.3947 | 1.0000 | 0.5660 | 45 / 45 | 114 |
| 98.5% | 1.034617 | 0.4592 | 1.0000 | 0.6294 | 45 / 45 | 98 |
| 99.0% | 1.079830 | 0.5556 | 1.0000 | 0.7143 | 45 / 45 | 81 |
| 99.5% | 1.154062 | 0.7759 | 1.0000 | 0.8738 | 45 / 45 | 58 |

---

## 3. Baseline Model Comparison

To validate the autoencoder against standard unsupervised anomaly detectors, all three models were trained on the exact same normal-only training fold and evaluated on the held-out test set:

| Model | Precision | Recall | F1 Score | Known Fraud Caught | Total Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Autoencoder** | 0.4592 | 1.0000 | 0.6294 | 45 / 45 | 98 |
| **Isolation Forest** | 0.5116 | 0.9778 | 0.6718 | 44 / 45 | 86 |
| **One-Class SVM** | 0.3600 | 1.0000 | 0.5294 | 45 / 45 | 125 |

### Key Takeaways
- **Autoencoder vs. Isolation Forest:** Isolation Forest partitions features along single axes via random splits, whereas the autoencoder models joint non-linear relationships across features and directly attributes reconstruction error to individual variables.
- **Autoencoder vs. One-Class SVM:** One-Class SVM scales quadratically to cubically with training sample count, requiring subsampling on large transaction logs, while the neural autoencoder trains efficiently in mini-batches across the full normal dataset.
