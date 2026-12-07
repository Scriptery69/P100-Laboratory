"""Hidden tests for logforge.filters."""

from __future__ import annotations

from datetime import datetime, timezone

from logforge.filters import compile_query, filter_records, parse_status_spec
from logforge.models import LogRecord


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _sample_records() -> list[LogRecord]:
    return [
        LogRecord(
            timestamp=datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
            level="DEBUG",
            service="api-v1",
            message="healthcheck ok",
            latency_ms=2.0,
            status=200,
            request_id="r1",
            extra={"env": "prod"},
        ),
        LogRecord(
            timestamp=datetime(2026, 1, 15, 10, 1, 0, tzinfo=timezone.utc),
            level="INFO",
            service="api-v2",
            message="User Login succeeded",
            latency_ms=45.0,
            status=200,
            request_id="r2",
            extra={"env": "prod"},
        ),
        LogRecord(
            timestamp=datetime(2026, 1, 15, 10, 2, 0, tzinfo=timezone.utc),
            level="WARN",
            service="auth",
            message="Slow token verify",
            latency_ms=210.0,
            status=429,
            request_id="r3",
            extra={"env": "staging"},
        ),
        LogRecord(
            timestamp=datetime(2026, 1, 15, 10, 3, 0, tzinfo=timezone.utc),
            level="ERROR",
            service="auth",
            message="Database timeout on login",
            latency_ms=520.0,
            status=503,
            request_id="r4",
            extra={"env": "prod"},
        ),
        LogRecord(
            timestamp=datetime(2026, 1, 15, 10, 4, 0, tzinfo=timezone.utc),
            level="FATAL",
            service="worker",
            message="Out of memory crash",
            latency_ms=None,
            status=None,
            request_id="r5",
            extra={"env": "prod"},
        ),
    ]


def test_parse_status_spec():
    fn = parse_status_spec("404,5xx,420-429")
    assert fn(404) is True
    assert fn(500) is True
    assert fn(599) is True
    assert fn(425) is True
    assert fn(429) is True
    assert fn(200) is False
    assert fn(400) is False
    assert fn(None) is False
    _assert_raises(ValueError, parse_status_spec, "")
    _assert_raises(ValueError, parse_status_spec, "abc")
    _assert_raises(ValueError, parse_status_spec, "500-400")


def test_filter_by_level_and_time():
    recs = _sample_records()
    high = filter_records(recs, min_level="WARNING")
    assert [r.request_id for r in high] == ["r3", "r4", "r5"]

    exact = filter_records(recs, levels=["info", "FATAL"])
    assert [r.request_id for r in exact] == ["r2", "r5"]

    win = filter_records(recs, since="2026-01-15T10:01:00Z", until="2026-01-15T10:03:00Z")
    assert [r.request_id for r in win] == ["r2", "r3", "r4"]


def test_filter_by_service_glob_and_regex():
    recs = _sample_records()
    apis = filter_records(recs, services=["api-*"])
    assert [r.request_id for r in apis] == ["r1", "r2"]

    login_ci = filter_records(recs, message_regex="login", ignore_case=True)
    assert [r.request_id for r in login_ci] == ["r2", "r4"]

    no_health = filter_records(recs, services=["api-*"], exclude_regex="healthcheck")
    assert [r.request_id for r in no_health] == ["r2"]


def test_filter_by_latency_status_and_request_id():
    recs = _sample_records()
    slow = filter_records(recs, min_latency_ms=100.0, max_latency_ms=500.0)
    assert [r.request_id for r in slow] == ["r3"]

    s5xx = filter_records(recs, status_spec="5xx")
    assert [r.request_id for r in s5xx] == ["r4"]

    by_req = filter_records(recs, request_id="r5")
    assert [r.service for r in by_req] == ["worker"]


def test_compile_query_precedence_and_parentheses():
    recs = _sample_records()
    q1 = compile_query("level>=WARN AND (service=auth OR level=FATAL)")
    assert [r.request_id for r in recs if q1(r)] == ["r3", "r4", "r5"]

    q2 = compile_query("service=api-v1 OR service=auth AND status>=500")
    # AND binds tighter than OR: r1 (api-v1) OR (r4: auth & 503)
    assert [r.request_id for r in recs if q2(r)] == ["r1", "r4"]

    q3 = compile_query("NOT msg~healthcheck AND extra.env=prod AND latency>=45")
    assert [r.request_id for r in recs if q3(r)] == ["r2", "r4"]


def test_compile_query_quoted_values_and_none_handling():
    recs = _sample_records()
    q_quote = compile_query('msg~"Database timeout" AND status!=200')
    assert [r.request_id for r in recs if q_quote(r)] == ["r4"]

    # r5 has status=None: status!=200 is True, status>=500 is False
    q_none_ne = compile_query("service=worker AND status!=200")
    assert [r.request_id for r in recs if q_none_ne(r)] == ["r5"]

    q_none_ge = compile_query("service=worker AND status>=500")
    assert [r.request_id for r in recs if q_none_ge(r)] == []


def test_compile_query_invalid_syntax():
    _assert_raises(ValueError, compile_query, "")
    _assert_raises(ValueError, compile_query, "(level>=ERROR")
    _assert_raises(ValueError, compile_query, "level>=ERROR AND")
    _assert_raises(ValueError, compile_query, "level ?? ERROR")
