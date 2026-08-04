# Root Cause Analysis — ALERT-004

**Window:** 2025-11-03 07:50:00 to 2025-11-03 07:57:00 (6 anomalous points, detector severity: high)

## Metrics evidence (tool: get_metrics_window)
CPU rose from a baseline of 34.1% to a peak of 94.3% (+60.2pp); error rate from 0.002 to 0.190; p99 latency from 150ms to 3201ms over 6 anomalous samples.

## Log evidence (tool: get_logs_window)
7 log lines in window (7 error/critical). Keyword matches: a database deadlock (7x), upstream 5xx errors / cascading failures (2x).

## Assessment
**Primary cause (medium confidence):** a database deadlock.

**Suggested preventive measure:** review transaction ordering in the affected code path and add deadlock retry logic.
