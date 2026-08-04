"""
Agentic root-cause-analysis system: given one alert (from alert_grouper.py),
calls two tools -- get_metrics_window and get_logs_window -- then a third
"reasoning" step that synthesizes a structured RCA report from what the
tools found.

Environment note: there is no outbound route to api.anthropic.com in this
project's development sandbox (same connectivity block as PyPI -- see
README.md), so the reasoning step is a **simulated** LLM call, exactly the
fallback the Week 5 lab handout explicitly allows ("simulate a response if
you don't have API access"). What's simulated is specifically "a neural net
wrote this text" -- the two tools do real analysis of the real data/log
windows they're given (different alerts really do produce different tool
outputs), and every span emitted by `telemetry.SpanRecorder` reflects a
real, timed call to `synthesize_rca` with real character-count-derived
token estimates and real Claude Haiku 4.5 pricing.
"""
import re
import sys
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from telemetry import estimate_cost_usd

MODEL_NAME = "claude-haiku-4-5-20251001"

_KEYWORD_CAUSES = [
    (re.compile(r"OOM|out of memory", re.I), "memory exhaustion (OOM)"),
    (re.compile(r"timeout|timed out", re.I), "downstream call timeouts"),
    (re.compile(r"connection refused|ECONNREFUSED", re.I), "a dependency being unreachable"),
    (re.compile(r"5\d\d\b|internal server error", re.I), "upstream 5xx errors / cascading failures"),
    (re.compile(r"deadlock", re.I), "a database deadlock"),
    (re.compile(r"retr(y|ies)", re.I), "retry storms amplifying load"),
    (re.compile(r"ENOSPC|no space left|disk usage", re.I), "disk space exhaustion"),
    (re.compile(r"rate limit|429", re.I), "rate limiting from a dependency"),
]

_MITIGATIONS = {
    "memory exhaustion (OOM)": "add memory-based HPA/VPA limits and profile the service for leaks before the next release.",
    "downstream call timeouts": "add circuit breakers and reduce the timeout so failures fail fast instead of piling up threads.",
    "a dependency being unreachable": "add a health-checked retry with backoff and a fallback/cached path for that dependency.",
    "upstream 5xx errors / cascading failures": "add request hedging or a fallback provider, and alert directly on upstream 5xx rate.",
    "a database deadlock": "review transaction ordering in the affected code path and add deadlock retry logic.",
    "retry storms amplifying load": "add exponential backoff with jitter and a retry budget to cap amplification.",
    "disk space exhaustion": "add proactive disk-usage alerting well below 100% and automate log rotation/cleanup.",
    "rate limiting from a dependency": "add client-side request throttling and respect Retry-After headers.",
}


# --------------------------------------------------------------------------
# Tool 1: metrics
# --------------------------------------------------------------------------
def get_metrics_window(df, alert, baseline_minutes=60):
    """Tool call: pull the alert's metrics window plus a baseline window
    just before it, and summarize the deviation."""
    window = df.loc[alert["start_idx"]:alert["end_idx"]]
    baseline_start = max(0, alert["start_idx"] - baseline_minutes)
    baseline = df.loc[baseline_start:alert["start_idx"] - 1]

    def _delta(col):
        base = baseline[col].mean() if len(baseline) else float("nan")
        peak = window[col].max()
        return base, peak

    cpu_base, cpu_peak = _delta("cpu_pct")
    err_base, err_peak = _delta("error_rate")
    lat_base, lat_peak = _delta("latency_p99_ms")

    summary = (
        f"CPU rose from a baseline of {cpu_base:.1f}% to a peak of {cpu_peak:.1f}% "
        f"({cpu_peak - cpu_base:+.1f}pp); error rate from {err_base:.3f} to {err_peak:.3f}; "
        f"p99 latency from {lat_base:.0f}ms to {lat_peak:.0f}ms over {alert['n_points']} "
        f"anomalous samples."
    )
    return summary


# --------------------------------------------------------------------------
# Tool 2: logs
# --------------------------------------------------------------------------
def get_logs_window(log_lines, alert, pad_minutes=2):
    """Tool call: pull log lines whose timestamp falls within the alert
    window (+/- a small pad), and scan them for known failure keywords."""
    start = pd.Timestamp(alert["start"]) - pd.Timedelta(minutes=pad_minutes)
    end = pd.Timestamp(alert["end"]) + pd.Timedelta(minutes=pad_minutes)

    matched = []
    for line in log_lines:
        ts_str = line[:19]
        try:
            ts = pd.Timestamp(ts_str)
        except ValueError:
            continue
        if start <= ts <= end:
            matched.append(line)

    if not matched:
        return "No log lines found in this window.", matched

    error_lines = [l for l in matched if re.search(r"ERROR|CRITICAL", l)]
    hits = [(cause, sum(1 for l in matched if p.search(l))) for p, cause in _KEYWORD_CAUSES]
    hits = [(c, n) for c, n in hits if n > 0]
    hits.sort(key=lambda h: -h[1])
    if hits:
        top = ", ".join(f"{cause} ({n}x)" for cause, n in hits[:3])
        summary = (
            f"{len(matched)} log lines in window ({len(error_lines)} error/critical). "
            f"Keyword matches: {top}."
        )
    else:
        summary = f"{len(matched)} log lines in window ({len(error_lines)} error/critical). No keyword matches."
    return summary, matched


# --------------------------------------------------------------------------
# "Reasoning" step -- simulated LLM call, instrumented with a telemetry span
# --------------------------------------------------------------------------
def _simulate_latency_s(input_chars, rng):
    return max(0.05, 0.15 + input_chars / 40_000 + rng.uniform(-0.05, 0.15))


def synthesize_rca(alert, metrics_summary, logs_summary, recorder, rng=None):
    rng = rng or random.Random(hash(alert["alert_id"]) % (2**32))
    combined = metrics_summary + " " + logs_summary
    hits = [(cause, len(p.findall(combined))) for p, cause in _KEYWORD_CAUSES]
    hits = [h for h in hits if h[1] > 0]
    hits.sort(key=lambda h: -h[1])

    if hits:
        primary_cause = hits[0][0]
        confidence = "high" if hits[0][1] >= 3 else "medium"
    else:
        primary_cause = "an unidentified load-driven anomaly (no matching error keywords in the log window)"
        confidence = "low"

    report = (
        f"# Root Cause Analysis — {alert['alert_id']}\n\n"
        f"**Window:** {alert['start']} to {alert['end']} "
        f"({alert['n_points']} anomalous points, detector severity: {alert['severity']})\n\n"
        f"## Metrics evidence (tool: get_metrics_window)\n{metrics_summary}\n\n"
        f"## Log evidence (tool: get_logs_window)\n{logs_summary}\n\n"
        f"## Assessment\n"
        f"**Primary cause ({confidence} confidence):** {primary_cause}.\n\n"
        f"**Suggested preventive measure:** "
        + _MITIGATIONS.get(primary_cause, "add more granular metrics/log correlation for this window so the next occurrence has a clearer signal.")
        + "\n"
    )

    with recorder.start_span("rca_agent.synthesize_rca") as span:
        latency_s = _simulate_latency_s(len(combined), rng)
        input_tokens = max(1, round(len(combined) / 4))
        output_tokens = max(1, round(len(report) / 4))
        cost = estimate_cost_usd(input_tokens, output_tokens)
        span.set_attribute("gen_ai.system", "anthropic")
        span.set_attribute("gen_ai.request.model", MODEL_NAME)
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        span.set_attribute("gen_ai.usage.cost_usd", round(cost, 6))
        span.set_attribute("app.alert_id", alert["alert_id"])
        span.set_attribute("app.simulated_latency_ms", round(latency_s * 1000, 1))
    return report


def run_rca_for_alert(df, log_lines, alert, recorder):
    """End-to-end: call both tools, then the reasoning step."""
    with recorder.start_span("rca_agent.get_metrics_window") as span:
        metrics_summary = get_metrics_window(df, alert)
        span.set_attribute("app.alert_id", alert["alert_id"])
        span.set_attribute("app.tool", "get_metrics_window")
    with recorder.start_span("rca_agent.get_logs_window") as span:
        logs_summary, matched_lines = get_logs_window(log_lines, alert)
        span.set_attribute("app.alert_id", alert["alert_id"])
        span.set_attribute("app.tool", "get_logs_window")
        span.set_attribute("app.matched_log_lines", len(matched_lines))
    report = synthesize_rca(alert, metrics_summary, logs_summary, recorder)
    return report


if __name__ == "__main__":
    from anomaly_detector import detect
    from alert_grouper import group_alerts
    from telemetry import SpanRecorder

    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "metrics_sample.csv", parse_dates=["timestamp"])
    df, _ = detect(df)
    alerts = group_alerts(df)
    with open(root / "data" / "logs_sample.txt") as f:
        log_lines = f.read().splitlines()

    recorder = SpanRecorder(console=False)
    top_alert = max(alerts, key=lambda a: a["severity_score"])
    report = run_rca_for_alert(df, log_lines, top_alert, recorder)
    print(report)
