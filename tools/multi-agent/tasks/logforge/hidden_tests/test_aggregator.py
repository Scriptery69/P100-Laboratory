"""Hidden tests for logforge.aggregator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from logforge.aggregator import (
    compute_latency_stats,
    compute_summary,
    detect_anomalies,
    normalize_message,
    percentile,
    time_buckets,
    top_error_patterns,
)
from logforge.models import LogRecord


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_percentile_linear_interpolation():
    assert percentile([10, 20, 30, 40], 50) == 25.0
    assert percentile([10, 20, 30, 40], 0) == 10.0
    assert percentile([10, 20, 30, 40], 100) == 40.0
    assert abs(percentile([1, 2, 3, 4, 5], 95) - 4.8) < 1e-6
    assert percentile([42.0], 99) == 42.0
    _assert_raises(ValueError, percentile, [], 50)


def test_normalize_message():
    m = "User 550e8400-e29b-41d4-a716-446655440000 from 192.168.10.22 failed code 0x1A3F in 42.5 ms retry 3"
    norm = normalize_message(m)
    assert "<UUID>" in norm
    assert "<IP>" in norm
    assert "<HEX>" in norm
    assert "<NUM>" in norm
    assert "192.168.10.22" not in norm
    assert "550e8400" not in norm
    assert "0x1A3F" not in norm


def test_compute_latency_stats_empty_and_nonempty():
    empty = compute_latency_stats([])
    assert empty["count"] == 0 and empty["p95"] is None and empty["mean"] is None

    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs = [
        LogRecord(t0, "INFO", "a", "m", latency_ms=10.0),
        LogRecord(t0, "INFO", "a", "m", latency_ms=20.0),
        LogRecord(t0, "INFO", "a", "m", latency_ms=30.0),
        LogRecord(t0, "INFO", "a", "m", latency_ms=40.0),
        LogRecord(t0, "INFO", "a", "m", latency_ms=None),
    ]
    st = compute_latency_stats(recs)
    assert st["count"] == 4
    assert st["min"] == 10.0
    assert st["max"] == 40.0
    assert st["mean"] == 25.0
    assert st["p50"] == 25.0


def test_compute_summary():
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs = [
        LogRecord(t0, "INFO", "api", "ok", latency_ms=10.0, request_id="r1"),
        LogRecord(t0 + timedelta(seconds=5), "ERROR", "auth", "fail", latency_ms=50.0, request_id="r1"),
        LogRecord(t0 + timedelta(seconds=10), "FATAL", "auth", "crash", latency_ms=90.0, request_id="r2"),
        LogRecord(t0 + timedelta(seconds=15), "WARN", "api", "slow", latency_ms=30.0, request_id=None),
    ]
    s = compute_summary(recs)
    assert s["total"] == 4
    assert s["error_count"] == 2
    assert abs(s["error_rate"] - 0.5) < 1e-6
    assert s["unique_request_ids"] == 2
    assert s["by_service"]["api"] == 2
    assert s["by_service"]["auth"] == 2
    assert s["by_level"]["ERROR"] == 1
    assert s["by_level"]["FATAL"] == 1
    assert s["time_range"]["start"].startswith("2026-01-15T10:00:00")
    assert s["time_range"]["end"].startswith("2026-01-15T10:00:15")
    assert s["latency_by_service"]["auth"]["mean"] == 70.0


def test_time_buckets_and_detect_anomalies():
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs: list[LogRecord] = []
    # 5 quiet minutes with 1 error each, plus 1 spike minute with 12 errors
    for minute in range(6):
        errs = 12 if minute == 4 else 1
        for k in range(errs):
            recs.append(
                LogRecord(
                    t0 + timedelta(minutes=minute, seconds=k),
                    "ERROR",
                    "api",
                    "boom",
                    latency_ms=10.0 + k,
                )
            )
        recs.append(LogRecord(t0 + timedelta(minutes=minute, seconds=30), "INFO", "api", "ok", latency_ms=5.0))

    buckets = time_buckets(recs, bucket_seconds=60)
    assert len(buckets) == 6
    assert buckets[4]["error_count"] == 12
    assert buckets[0]["error_count"] == 1
    assert buckets[0]["count"] == 2

    anomalies = detect_anomalies(buckets, z_threshold=2.0, min_errors=3)
    assert len(anomalies) == 1
    assert anomalies[0]["error_count"] == 12
    assert anomalies[0]["z_score"] >= 2.0

    _assert_raises(ValueError, time_buckets, recs, 0)
    assert detect_anomalies(buckets[:1]) == []


def test_top_error_patterns_grouping_and_order():
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    recs = [
        LogRecord(t0, "ERROR", "db", "Connection to 10.0.0.1 timed out after 500 ms"),
        LogRecord(t0, "ERROR", "db", "Connection to 10.0.0.2 timed out after 800 ms"),
        LogRecord(t0, "FATAL", "api", "Connection to 10.0.0.3 timed out after 900 ms"),
        LogRecord(t0, "ERROR", "auth", "Invalid token 0xdeadbeef"),
        LogRecord(t0, "INFO", "auth", "Invalid token 0x1234"),  # INFO ignored
    ]
    top = top_error_patterns(recs, top_n=5)
    assert len(top) == 2
    assert top[0]["count"] == 3
    assert top[0]["services"] == ["api", "db"]
    assert "<IP>" in top[0]["pattern"] and "<NUM>" in top[0]["pattern"]
    assert top[1]["count"] == 1
    assert "<HEX>" in top[1]["pattern"]
