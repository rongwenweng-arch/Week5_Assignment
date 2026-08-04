"""
ML-based anomaly detector for data/metrics_sample.csv.

Uses `ml_utils.IsolationForestScratch` -- a from-scratch NumPy reimplementation
of Isolation Forest, since `scikit-learn` cannot be installed in this
project's development sandbox (see README.md "Environment constraints").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from ml_utils import StandardScalerScratch, IsolationForestScratch, classification_report_manual

FEATURE_COLS = ["cpu_pct", "error_rate", "latency_p99_ms"]


def detect(df, contamination=0.04, n_estimators=200, random_state=42):
    """Fit an Isolation Forest on FEATURE_COLS and annotate df with
    anomaly_score / is_anomaly columns (in place, and returned)."""
    scaler = StandardScalerScratch()
    X = scaler.fit_transform(df[FEATURE_COLS])

    model = IsolationForestScratch(
        n_estimators=n_estimators, contamination=contamination, random_state=random_state
    )
    model.fit(X)
    df = df.copy()
    df["anomaly_score"] = model.decision_function(X)
    df["is_anomaly"] = model.predict(X) == -1
    return df, model


def evaluate(df, ground_truth_col="ground_truth_anomaly"):
    """If ground truth is available (it is, for our synthetic data), report
    precision/recall/F1 for the Anomaly class."""
    if ground_truth_col not in df.columns:
        return None
    y_true = df[ground_truth_col].astype(int).tolist()
    y_pred = df["is_anomaly"].astype(int).tolist()
    report, metrics = classification_report_manual(y_true, y_pred, target_names=["Normal", "Anomaly"])
    return report, metrics


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent.parent / "data" / "metrics_sample.csv"
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df, model = detect(df)
    print(f"Flagged {df['is_anomaly'].sum()} of {len(df)} points as anomalous.")
    result = evaluate(df)
    if result:
        report, _ = result
        print(report)
