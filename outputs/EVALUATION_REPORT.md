# Evaluation Report — Fraud Detection Using Autoencoders

## 1. Dataset & Split Summary
- **Training Samples (Normal Only, `Class == 0`):** 8,865 transactions (zero fraud labels exposed during training)
- **Held-Out Test Samples:** 3,000 transactions (45 fraud cases, 2955 normal cases)
- **Selected Anomaly Cutoff (98.5th Percentile of Normal Train MSE):** `1.034617`

## 2. Unsupervised Model Comparison (Held-Out Test Set)

| Model | Precision | Recall | F1 Score | Known Fraud Caught | Total Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Autoencoder (30→32→12→32→30)** | 0.4592 | 1.0000 | 0.6294 | 45 / 45 | 98 |
| **Isolation Forest** | 0.5116 | 0.9778 | 0.6718 | 44 / 45 | 86 |
| **One-Class SVM (RBF)** | 0.3600 | 1.0000 | 0.5294 | 45 / 45 | 125 |

## 3. Threshold Sensitivity Analysis

| Normal Train Percentile | MSE Threshold | Precision | Recall | F1 Score | Fraud Caught | Total Alerts |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 95.0% | 0.892417 | 0.2074 | 1.0000 | 0.3435 | 45 / 45 | 217 |
| 97.0% | 0.960620 | 0.3041 | 1.0000 | 0.4663 | 45 / 45 | 148 |
| 98.0% | 1.002688 | 0.3947 | 1.0000 | 0.5660 | 45 / 45 | 114 |
| 98.5% | 1.034617 | 0.4592 | 1.0000 | 0.6294 | 45 / 45 | 98 |
| 99.0% | 1.079830 | 0.5556 | 1.0000 | 0.7143 | 45 / 45 | 81 |
| 99.5% | 1.154062 | 0.7759 | 1.0000 | 0.8738 | 45 / 45 | 58 |