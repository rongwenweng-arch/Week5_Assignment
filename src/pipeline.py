"""
End-to-end entrypoint: generate data (if missing) -> detect anomalies ->
group into alerts -> run the RCA agent over every alert (emitting OTel-GenAI
spans throughout) -> write output/rca_report.md (the highest-severity
incident, as the "sample incident" the assignment asks for) and
output/spans_sample.json (every span from the full run).

Run with:  python src/pipeline.py
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from generate_data import generate
from anomaly_detector import detect, evaluate
from alert_grouper import group_alerts
from rca_agent import run_rca_for_alert
from telemetry import SpanRecorder

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"


def main():
    metrics_path = DATA_DIR / "metrics_sample.csv"
    logs_path = DATA_DIR / "logs_sample.txt"
    if not metrics_path.exists() or not logs_path.exists():
        print("Data files missing -- generating...")
        generate()

    df = pd.read_csv(metrics_path, parse_dates=["timestamp"])
    with open(logs_path) as f:
        log_lines = f.read().splitlines()

    df, model = detect(df)
    print(f"Anomaly detector flagged {df['is_anomaly'].sum()} of {len(df)} points.")

    result = evaluate(df)
    if result:
        report, metrics = result
        print("\n--- Detector evaluation vs. ground truth ---")
        print(report)

    alerts = group_alerts(df)
    print(f"\nGrouped into {len(alerts)} alerts.")

    recorder = SpanRecorder(console=False)
    reports = {}
    for alert in alerts:
        reports[alert["alert_id"]] = run_rca_for_alert(df, log_lines, alert, recorder)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Sample incident for output/rca_report.md: the highest-severity alert
    top_alert = max(alerts, key=lambda a: a["severity_score"])
    with open(OUTPUT_DIR / "rca_report.md", "w") as f:
        f.write(reports[top_alert["alert_id"]])
    print(f"\nWrote output/rca_report.md for {top_alert['alert_id']} (highest severity).")

    recorder.to_json(OUTPUT_DIR / "spans_sample.json")
    print(f"Wrote output/spans_sample.json ({len(recorder.spans)} spans from {len(alerts)} alerts "
          f"x 3 tool/reasoning spans each).")

    # small machine-readable summary too, useful for the notebook + README
    total_cost = sum(s.attributes.get("gen_ai.usage.cost_usd", 0) for s in recorder.spans)
    summary = {
        "n_points": len(df),
        "n_flagged": int(df["is_anomaly"].sum()),
        "n_alerts": len(alerts),
        "detector_metrics": metrics if result else None,
        "total_simulated_llm_cost_usd": round(total_cost, 6),
        "alerts": alerts,
    }
    with open(OUTPUT_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Wrote output/run_summary.json.")


if __name__ == "__main__":
    main()
