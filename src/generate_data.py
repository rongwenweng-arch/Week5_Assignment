"""
Generates data/metrics_sample.csv (a longer trace with 12 distinct injected
incidents, so alert_grouper.py has 10+ real alerts to group -- the single
16-point incident from the Week 5 Lab handout is deliberately too small a
dataset for that requirement) and data/logs_sample.txt (a correlated log
stream: incident-shaped error bursts around each incident's timestamps, plus
baseline INFO noise, 200+ lines total).
"""
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"

N_POINTS = 2000          # ~33 hours at 1-minute resolution
FREQ = "1min"

# (start_index, width, incident_type) -- spaced out so none merge together
INCIDENTS = [
    (80,   10, "oom"),
    (220,  6,  "timeout"),
    (340,  14, "cpu_spike"),
    (470,  8,  "db_deadlock"),
    (610,  20, "cascading_5xx"),
    (760,  5,  "disk_full"),
    (900,  9,  "rate_limit"),
    (1040, 12, "conn_refused"),
    (1180, 7,  "cpu_spike"),
    (1340, 16, "cascading_5xx"),
    (1520, 6,  "timeout"),
    (1700, 11, "oom"),
]

LOG_TEMPLATES = {
    "oom": [
        "ERROR OOM killer invoked for pid {pid}",
        "CRITICAL process terminated: out of memory",
    ],
    "timeout": [
        "ERROR downstream call timed out after {ms}ms",
        "WARN retrying after timeout (attempt {n})",
    ],
    "cpu_spike": [
        "WARN cpu usage sustained above 90% for {n}s",
        "INFO autoscaler considering scale-up",
    ],
    "db_deadlock": [
        "ERROR deadlock detected in transaction {tid}",
        "CRITICAL database deadlock, rolling back transaction {tid}",
    ],
    "cascading_5xx": [
        "ERROR 503 upstream returned internal server error",
        "ERROR retries exhausted for downstream call",
    ],
    "disk_full": [
        "ERROR ENOSPC: no space left on device /var/log",
        "CRITICAL disk usage at {pct}%, write failures occurring",
    ],
    "rate_limit": [
        "WARN 429 rate limited by upstream provider",
        "ERROR request dropped: rate limit exceeded",
    ],
    "conn_refused": [
        "CRITICAL connection refused to db-primary:5432",
        "ERROR ECONNREFUSED connecting to cache-node-3",
    ],
}
NORMAL_LOGS = [
    "INFO handled request in {ms}ms",
    "INFO health check ok",
    "DEBUG gc pause {ms}ms",
    "INFO cache hit for key session:{sid}",
]


def generate(seed=7):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-11-03 00:00", periods=N_POINTS, freq=FREQ)

    cpu = rng.normal(35, 5, N_POINTS)
    error_rate = rng.exponential(0.002, N_POINTS)
    latency_p99 = rng.normal(150, 20, N_POINTS)

    incident_severity = {}  # index -> incident_type, for log correlation
    for start, width, kind in INCIDENTS:
        end = start + width
        if kind in ("cpu_spike",):
            cpu[start:end] = rng.normal(90, 4, width)
            latency_p99[start:end] = rng.normal(600, 100, width)
        elif kind in ("oom", "db_deadlock", "disk_full"):
            cpu[start:end] = rng.normal(80, 6, width)
            error_rate[start:end] = rng.uniform(0.08, 0.20, width)
            latency_p99[start:end] = rng.normal(2500, 400, width)
        else:  # timeout, cascading_5xx, rate_limit, conn_refused
            cpu[start:end] = rng.normal(60, 8, width)
            error_rate[start:end] = rng.uniform(0.05, 0.15, width)
            latency_p99[start:end] = rng.normal(4000, 500, width)
        for i in range(start, end):
            incident_severity[i] = kind

    df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_pct": np.clip(cpu, 0, 100),
        "error_rate": np.clip(error_rate, 0, 1),
        "latency_p99_ms": np.clip(latency_p99, 0, None),
    })
    ground_truth = np.zeros(N_POINTS, dtype=int)
    for start, width, _ in INCIDENTS:
        ground_truth[start:start + width] = 1
    df["ground_truth_anomaly"] = ground_truth

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "metrics_sample.csv", index=False)

    # --- correlated log stream ---
    log_lines = []
    for i, ts in enumerate(timestamps):
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        if i in incident_severity and rng.random() < 0.8:
            kind = incident_severity[i]
            template = rng.choice(LOG_TEMPLATES[kind])
            line = template.format(
                pid=rng.integers(1000, 9999), ms=rng.integers(500, 5000),
                n=rng.integers(1, 6), tid=rng.integers(100, 999),
                pct=rng.integers(95, 100),
            )
            log_lines.append(f"{ts_str} {line}")
        elif rng.random() < 0.12:  # baseline noise, not every minute
            template = rng.choice(NORMAL_LOGS)
            line = template.format(ms=rng.integers(15, 90), sid=rng.integers(1000, 9999))
            log_lines.append(f"{ts_str} {line}")

    with open(DATA_DIR / "logs_sample.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")

    print(f"metrics_sample.csv: {len(df)} rows, {len(INCIDENTS)} injected incidents")
    print(f"logs_sample.txt: {len(log_lines)} lines")
    return df


if __name__ == "__main__":
    generate()
