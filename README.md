# Fraud Detection Using Autoencoders

An unsupervised anomaly detection system that flags suspicious transactions without using fraud labels during training.

## Project Deliverables Checklist

- **Unsupervised Autoencoder (`train.py`)**: Trained strictly on normal transactions (`Class == 0`); fraud labels (`Class == 1`) are withheld until evaluation.
- **Evaluation Report (`outputs/EVALUATION_REPORT.md` & `evaluate.py`)**: Reports precision, recall, F1 score, known fraud cases caught, and threshold trade-offs against Isolation Forest and One-Class SVM baselines.
- **Technical Write-Up (`report/PROJECT_REPORT.md`)**: 2–3 page explanation of the unsupervised problem framing, percentile threshold selection, precision-recall trade-offs, and model comparison.
- **Interactive Audit Dashboard (`app.py`)**: Streamlit app displaying flagged transactions, error cutoffs, and the top three features driving each alert.

## Repository Structure

```text
fraud-detection-autoencoder-final/
├── data/
│   └── .gitkeep                  # Place Kaggle creditcard.csv here (auto-generated if absent)
├── outputs/
│   ├── EVALUATION_REPORT.md      # Precision, recall, F1, fraud caught & threshold sweep
│   ├── metrics.json              # Machine-readable benchmark metrics
│   ├── scored_test.csv           # Held-out test transactions with MSE scores & flag reasons
│   └── reconstruction_error_dist.png
├── report/
│   └── PROJECT_REPORT.md         # 2-3 page technical write-up
├── generate_sample_data.py       # Synthetic fallback generator if creditcard.csv is missing
├── train.py                      # Normal-only training + baseline benchmarks
├── evaluate.py                   # Generates evaluation summary and error distribution plot
├── app.py                        # Streamlit audit dashboard
├── requirements.txt
└── .gitignore
```

## Steps to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Dataset**
   Download `creditcard.csv` from the Kaggle Credit Card Fraud Detection dataset and place it in `data/creditcard.csv`. If omitted, `train.py` creates a sample dataset automatically so the scripts execute cleanly.

3. **Train and evaluate**
   ```bash
   python train.py
   python evaluate.py
   ```

4. **Run the Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```
