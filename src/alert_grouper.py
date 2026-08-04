"""
Rule-based alert grouping: turns a stream of per-point anomaly flags into a
small number of discrete "alerts" (contiguous or near-contiguous runs of
flagged points), which is what an on-call engineer actually wants to see --
nobody wants 80 separate pages for one incident that spans 80 anomalous
1-minute samples.
"""
from pathlib import Path
import pandas as pd

MAX_GAP_POINTS = 3  # merge flagged points into the same alert if the gap between them is this small


def group_alerts(df, max_gap=MAX_GAP_POINTS):
    """df must have `timestamp`, `is_anomaly`, and (ideally) `anomaly_score`,
    `cpu_pct`, `error_rate`, `latency_p99_ms` columns. Returns a list of
    alert dicts."""
    flagged_idx = df.index[df["is_anomaly"]].tolist()
    if not flagged_idx:
        return []

    groups = [[flagged_idx[0]]]
    for i in flagged_idx[1:]:
        if i - groups[-1][-1] <= max_gap:
            groups[-1].append(i)
        else:
            groups.append([i])

    alerts = []
    for gi, idxs in enumerate(groups):
        window = df.loc[idxs[0]:idxs[-1]]
        flagged_window = df.loc[idxs]
        severity_score = float(-flagged_window["anomaly_score"].mean())  # more negative decision_function = more anomalous
        alerts.append({
            "alert_id": f"ALERT-{gi + 1:03d}",
            "start_idx": int(idxs[0]),
            "end_idx": int(idxs[-1]),
            "start": str(window["timestamp"].iloc[0]),
            "end": str(window["timestamp"].iloc[-1]),
            "n_points": len(idxs),
            "max_cpu_pct": float(window["cpu_pct"].max()),
            "max_error_rate": float(window["error_rate"].max()),
            "max_latency_ms": float(window["latency_p99_ms"].max()),
            "severity": _severity_label(severity_score),
            "severity_score": round(severity_score, 4),
        })
    return alerts


def _severity_label(score):
    # Calibrated against this detector's observed anomaly_score distribution
    # for flagged points (~-0.067 to -0.001, i.e. severity_score ~0.001-0.067):
    # thresholds sit at roughly the 75th/40th percentile of that range.
    if score > 0.035:
        return "high"
    if score > 0.015:
        return "medium"
    return "low"


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anomaly_detector import detect

    data_path = Path(__file__).resolve().parent.parent / "data" / "metrics_sample.csv"
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df, _ = detect(df)
    alerts = group_alerts(df)
    print(f"Grouped {df['is_anomaly'].sum()} flagged points into {len(alerts)} alerts:")
    for a in alerts:
        print(f"  {a['alert_id']}  {a['start']} -> {a['end']}  "
              f"({a['n_points']} pts, severity={a['severity']})")
