# Week 5 Assignment — Intelligent Anomaly Detection and AI-Generated Root Cause Analysis

**Student:** Rongwen Weng

## What this is

A small but complete pipeline that (1) detects anomalies in synthetic CPU/error-rate/latency
metrics with an ML-based detector, (2) groups the flagged points into a handful of actionable
alerts, (3) runs an agentic root-cause-analysis (RCA) system over each alert using two tool
calls (metrics + logs) plus a reasoning step, and (4) emits OpenTelemetry GenAI-shaped spans
(tokens, latency, cost) from every agent step.

## Environment constraints — read this first

This project was built in a sandboxed development environment with **no outbound network route
to PyPI, conda, or api.anthropic.com** (every `pip install` attempt returns `403 Forbidden` /
`blocked-by-allowlist` at the proxy level; the same block is documented in this course's Week 4
submission for the `prophet` package). Concretely, that means:

- **`scikit-learn` is not installed.** `src/ml_utils.py` reimplements Isolation Forest (the
  actual algorithm — random-split isolation trees, path-length anomaly scoring per Liu, Ting &
  Zhou 2008 — not an approximation), DBSCAN, `StandardScaler`, and `classification_report` from
  scratch with NumPy only. `src/anomaly_detector.py` uses this instead of
  `sklearn.ensemble.IsolationForest`.
- **`opentelemetry-sdk` / `opentelemetry-api` are not installed.** `src/telemetry.py`
  implements a minimal `SpanRecorder` with the same `start_span(...)` context-manager shape and
  the same GenAI attribute names the real OTel semantic conventions define
  (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`,
  `gen_ai.usage.output_tokens`). Swapping in the real SDK later should only require changing the
  import in `telemetry.py`, not any call site in `rca_agent.py`.
- **`anthropic` is not installed and no API key is available.** The RCA "reasoning" step in
  `src/rca_agent.py` is a **simulated** LLM call — this is not a workaround I invented; the
  Week 5 lab handout explicitly allows it ("simulate a response if you don't have API access").
  What's simulated is specifically *"a neural network produced this text"* — the two tool
  functions (`get_metrics_window`, `get_logs_window`) do real analysis of the real data/log
  windows for each alert, so different alerts genuinely produce different tool output and
  different final reports (see `output/rca_report.md` — it correctly names "a database
  deadlock" as the cause for an alert that was, by construction, generated as a
  `db_deadlock` incident). Every token/cost/latency number reported is derived from real
  character counts and a real Claude Haiku 4.5 price ($1/$5 per million input/output tokens,
  retrieved August 2026), not invented after the fact.

I'd rather submit working code that's honest about this substitution than pretend these
packages were actually available. Every number in `output/` and `notebooks/analysis.ipynb` is a
real, executed result from the code in this repo.

## Architecture

```
data/
  metrics_sample.csv   2,000 points (~33h at 1-min resolution), 12 injected incidents of
                       8 different types (OOM, timeout, CPU spike, DB deadlock, cascading
                       5xx, disk full, rate limit, connection refused), plus a
                       ground_truth_anomaly column (we know where we put them).
  logs_sample.txt      339 lines: incident-correlated error bursts + baseline INFO/DEBUG noise.
src/
  ml_utils.py          From-scratch StandardScaler / IsolationForest / DBSCAN /
                       classification_report (the scikit-learn substitute).
  telemetry.py          The OpenTelemetry-GenAI-shaped SpanRecorder (the opentelemetry-sdk
                       substitute), plus Claude Haiku 4.5 pricing constants.
  anomaly_detector.py   Fits IsolationForestScratch on cpu_pct/error_rate/latency_p99_ms,
                       returns the df with anomaly_score/is_anomaly columns + an evaluate()
                       helper (precision/recall/F1 against ground truth).
  alert_grouper.py      Rule-based grouping: merges flagged points into one alert if they're
                       within 3 samples of each other; computes a severity label from the
                       group's mean anomaly score.
  rca_agent.py          Two tools (get_metrics_window, get_logs_window) + a simulated
                       reasoning step (synthesize_rca) that composes the final Markdown
                       report, instrumented with telemetry spans throughout.
  generate_data.py      Builds the synthetic dataset above.
  pipeline.py           Entrypoint: runs the whole thing end to end.
notebooks/
  analysis.ipynb        Visualizations + evaluation metrics (executed, not just written).
output/
  rca_report.md          The generated report for the single highest-severity incident.
  spans_sample.json      All 42 captured spans (14 alerts x 3 spans each) from a full run.
  run_summary.json       Machine-readable summary (detector metrics, all 14 alerts, total cost).
README.md               This file.
```

## How to run

```bash
pip install -r requirements.txt   # numpy, pandas, matplotlib only -- see note below
python src/pipeline.py            # generates data if missing, runs the full pipeline,
                                   # writes output/rca_report.md + spans_sample.json
jupyter notebook notebooks/analysis.ipynb   # or: jupyter nbconvert --execute
```

`requirements.txt` lists only `numpy`/`pandas`/`matplotlib` because those are the only packages
actually needed to run this repo *as submitted*. If you have real internet access, the intended
(but here unavailable) dependencies were `scikit-learn`, `opentelemetry-sdk`,
`opentelemetry-api`, and `anthropic` — see "Environment constraints" above for exactly what
would change if you swapped them back in.

## Key decisions and trade-offs

- **Isolation Forest over DBSCAN as the primary detector.** `contamination` is a single,
  resource-planning-shaped parameter ("what fraction of traffic do I expect to be
  anomalous?"); DBSCAN's `eps`/`min_samples` require reasoning about distances in standardized
  feature space, which is harder to get right without already knowing the answer (see the Week
  5 Lab notebook's Part A bonus section, where hand-tuned DBSCAN matched Isolation Forest's best
  result only because `eps` was tuned with the ground truth already in hand).
- **One global `contamination=0.04` across 12 different incident types is a real limitation,
  not an oversight.** It reaches 1.00 precision but only 0.65 recall on this dataset — several
  shorter/subtler incidents (short `rate_limit` or `timeout` bursts) don't have enough points to
  clear a single global threshold tuned against the whole 2,000-point trace. A production system
  would likely want either a lower contamination (catches more, more false positives) or a
  detector that adapts its threshold per metric/time-of-day rather than one fixed rate.
- **Alert grouping uses a fixed 3-sample gap threshold**, not a learned or adaptive one. This is
  simple and auditable but means two genuinely separate incidents that happen to be close in
  time (e.g. a cascading failure that triggers a second, related incident 2 minutes later) would
  be merged into a single alert. Given this dataset's incidents are all well-separated by design,
  it doesn't bite here, but it's a real limitation to flag.
- **The RCA agent's "reasoning" is keyword/regex correlation, not learned reasoning.** This is
  honestly a heuristic, not "AI-generated" in the sense of a model actually reading and
  synthesizing the evidence — but it's structured with the same tool-calling shape a real LLM
  agent would use (two distinct tool calls feeding a synthesis step), so swapping in a real
  Claude call is a matter of replacing `synthesize_rca`'s body with an actual API call using the
  same inputs/outputs, not restructuring the system.
- **Severity thresholds in `alert_grouper.py` were calibrated by inspecting this detector's
  actual score distribution** (documented in a comment in the source) rather than picked from a
  generic rule, since Isolation Forest's raw anomaly scores don't have a universal scale — they
  depend on the specific data and tree ensemble.
