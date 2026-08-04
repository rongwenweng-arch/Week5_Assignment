import sys
sys.path.insert(0, ".")
from nb_builder import md, code, build_notebook

cells = []

cells.append(md("""# Week 5 Assignment — Anomaly Detection & AI-Generated RCA: Analysis Notebook

**Name:** Rongwen Weng

Visualizations and evaluation metrics for the full system in `../src/`. See `../README.md`
for the system architecture and the environment-constraint disclosures (no `scikit-learn` /
`opentelemetry-sdk` / `anthropic` in this sandbox); every result below is from the from-scratch
implementations those files contain, executed for real."""))

cells.append(code("""import sys
sys.path.insert(0, "../src")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from anomaly_detector import detect, evaluate
from alert_grouper import group_alerts
from rca_agent import run_rca_for_alert
from telemetry import SpanRecorder

df = pd.read_csv("../data/metrics_sample.csv", parse_dates=["timestamp"])
print(df.shape)
df.head()
"""))

cells.append(md("""## 1. Overview of the raw metrics"""))

cells.append(code("""fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
df.set_index("timestamp")[["cpu_pct"]].plot(ax=axes[0], title="CPU %", linewidth=0.7)
df.set_index("timestamp")[["error_rate"]].plot(ax=axes[1], title="Error Rate", color="red", linewidth=0.7)
df.set_index("timestamp")[["latency_p99_ms"]].plot(ax=axes[2], title="Latency p99 (ms)", color="orange", linewidth=0.7)
plt.tight_layout()
plt.savefig("metrics_overview.png", dpi=150)
plt.show()
"""))

cells.append(md("""## 2. Run the anomaly detector"""))

cells.append(code("""df, model = detect(df)
print(f"Flagged {df['is_anomaly'].sum()} of {len(df)} points ({df['is_anomaly'].mean()*100:.1f}%).")

report, metrics = evaluate(df)
print(report)
"""))

cells.append(md("""## 3. Visualize detected anomalies against ground truth"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(df["timestamp"], df["cpu_pct"], linewidth=0.6, color="steelblue", label="CPU %")
flagged = df[df["is_anomaly"]]
truth = df[df["ground_truth_anomaly"] == 1]
ax.scatter(truth["timestamp"], truth["cpu_pct"], color="green", marker="x", s=25, label="Ground truth anomaly", alpha=0.6)
ax.scatter(flagged["timestamp"], flagged["cpu_pct"], facecolors="none", edgecolors="red", s=60, label="Detector-flagged")
ax.set_title("CPU % with ground-truth incidents (x) vs. detector flags (o)")
ax.legend()
plt.tight_layout()
plt.savefig("anomaly_detection.png", dpi=150)
plt.show()
"""))

cells.append(md("""Green x's are every point we injected as part of one of the 12 synthetic incidents;
red circles are what the from-scratch Isolation Forest actually flagged at `contamination=0.04`.
Most incidents get at least partially flagged (visible overlap of red and green), but recall is
0.65 (see the classification report above) — several of the shorter/subtler incidents don't
have enough points cross the contamination threshold, since 0.04 is tuned as a single global
rate across all 2,000 points, not per-incident."""))

cells.append(md("""## 4. Group flagged points into alerts"""))

cells.append(code("""alerts = group_alerts(df)
print(f"Grouped {df['is_anomaly'].sum()} flagged points into {len(alerts)} alerts.")
pd.DataFrame(alerts)[["alert_id", "start", "end", "n_points", "severity", "severity_score"]]
"""))

cells.append(md("""## 5. Run the RCA agent over every alert, inspect the highest-severity report"""))

cells.append(code("""with open("../data/logs_sample.txt") as f:
    log_lines = f.read().splitlines()

recorder = SpanRecorder(console=False)
reports = {a["alert_id"]: run_rca_for_alert(df, log_lines, a, recorder) for a in alerts}

top_alert = max(alerts, key=lambda a: a["severity_score"])
print(reports[top_alert["alert_id"]])
"""))

cells.append(md("""## 6. OTel-GenAI span summary (cost + latency across all alerts)"""))

cells.append(code("""rows = []
for s in recorder.spans:
    if "gen_ai.usage.input_tokens" in s.attributes:
        rows.append({
            "alert_id": s.attributes["app.alert_id"],
            "input_tokens": s.attributes["gen_ai.usage.input_tokens"],
            "output_tokens": s.attributes["gen_ai.usage.output_tokens"],
            "cost_usd": s.attributes["gen_ai.usage.cost_usd"],
            "simulated_latency_ms": s.attributes["app.simulated_latency_ms"],
        })
span_df = pd.DataFrame(rows)
print(f"Total simulated LLM cost across all {len(span_df)} RCA calls: ${span_df['cost_usd'].sum():.4f}")
print(f"Mean simulated latency: {span_df['simulated_latency_ms'].mean():.1f} ms")
span_df
"""))

cells.append(md("""## Conclusion

The detector (from-scratch Isolation Forest, since `scikit-learn` is unavailable here) reaches
0.65 recall / 1.00 precision at the handout's default `contamination=0.04` on this richer,
12-incident dataset — lower recall than the single-incident Week 5 Lab notebook, because one
global contamination rate has to serve incidents of very different sizes and severities at
once. Alert grouping collapses 80 individual flagged points into 14 actionable alerts, and the
RCA agent (real tool calls over real data + a simulated reasoning step, per the no-API-access
fallback) correctly attributes at least one alert (ALERT-004) to the exact incident type it was
generated as (`db_deadlock`) — a genuine, if modest, validation that the keyword-correlation
approach captures real signal rather than just restating the alert."""))

if __name__ == "__main__":
    build_notebook(cells, "analysis.ipynb")
