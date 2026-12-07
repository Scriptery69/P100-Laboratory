"""Hidden tests for logforge.correlator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from logforge.correlator import (
    build_traces,
    detect_bursts,
    find_failing_traces,
    find_slow_traces,
)
from logforge.models import LogRecord


def test_build_traces_propagation_and_duration():
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs = [
        LogRecord(t0 + timedelta(milliseconds=300), "ERROR", "gateway", "upstream 500", request_id="req-1", line_no=3),
        LogRecord(t0, "INFO", "gateway", "incoming", request_id="req-1", line_no=1),
        LogRecord(t0 + timedelta(milliseconds=120), "ERROR", "db", "deadlock", request_id="req-1", line_no=2),
        LogRecord(t0 + timedelta(milliseconds=200), "WARN", "billing", "rollback", request_id="req-1", line_no=4),
        # Single-record trace with latency_ms
        LogRecord(t0 + timedelta(seconds=1), "INFO", "health", "ok", latency_ms=14.5, request_id="req-2", line_no=5),
        # Record without request_id ignored
        LogRecord(t0 + timedelta(seconds=2), "ERROR", "cron", "no req id", request_id=None, line_no=6),
    ]
    traces = build_traces(recs)
    assert len(traces) == 2
    tr1, tr2 = traces[0], traces[1]

    assert tr1["request_id"] == "req-1"
    assert tr1["record_count"] == 4
    assert tr1["duration_ms"] == 300.0
    assert tr1["services"] == ["gateway", "db", "billing"]
    assert tr1["has_error"] is True
    assert tr1["max_level"] == "ERROR"
    assert tr1["root_error_service"] == "db"
    assert tr1["affected_services"] == ["billing", "gateway"]

    assert tr2["request_id"] == "req-2"
    assert tr2["duration_ms"] == 14.5
    assert tr2["has_error"] is False
    assert tr2["root_error_service"] is None
    assert tr2["affected_services"] == []


def test_find_slow_and_failing_traces():
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs = [
        LogRecord(t0, "INFO", "a", "s", request_id="t1"),
        LogRecord(t0 + timedelta(milliseconds=800), "INFO", "a", "e", request_id="t1"),
        LogRecord(t0, "INFO", "a", "s", request_id="t2"),
        LogRecord(t0 + timedelta(milliseconds=1200), "ERROR", "b", "e", request_id="t2"),
        LogRecord(t0, "INFO", "a", "s", latency_ms=50.0, request_id="t3"),
    ]
    traces = build_traces(recs)
    slow = find_slow_traces(traces, threshold_ms=500.0)
    assert [t["request_id"] for t in slow] == ["t2", "t1"]

    failing = find_failing_traces(traces)
    assert [t["request_id"] for t in failing] == ["t2"]


def test_detect_bursts_non_overlapping():
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs: list[LogRecord] = []
    # Burst 1: 6 identical normalized errors within 5 seconds
    for i in range(6):
        recs.append(LogRecord(t0 + timedelta(seconds=i), "ERROR", "payments", f"Timeout on host 10.0.0.{i+1}"))
    # Non-burst: 2 errors much later
    recs.append(LogRecord(t0 + timedelta(seconds=60), "ERROR", "payments", "Timeout on host 10.0.0.9"))
    recs.append(LogRecord(t0 + timedelta(seconds=62), "ERROR", "payments", "Timeout on host 10.0.0.8"))
    # Burst 2: 5 INFO messages (ignored when only_errors=True, detected when False)
    for i in range(5):
        recs.append(LogRecord(t0 + timedelta(seconds=100 + i), "INFO", "cache", f"Miss key {i}"))

    bursts_err = detect_bursts(recs, window_seconds=10.0, min_count=5, only_errors=True)
    assert len(bursts_err) == 1
    assert bursts_err[0]["service"] == "payments"
    assert bursts_err[0]["count"] == 6
    assert "<IP>" in bursts_err[0]["pattern"]

    bursts_all = detect_bursts(recs, window_seconds=10.0, min_count=5, only_errors=False)
    assert len(bursts_all) == 2
    assert {b["service"] for b in bursts_all} == {"payments", "cache"}
