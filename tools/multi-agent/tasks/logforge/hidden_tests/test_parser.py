"""Hidden tests for logforge.parser."""

from __future__ import annotations

import gzip
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from logforge.parser import parse_file, parse_line, parse_lines, parse_timestamp


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_parse_timestamp_iso_variants():
    t1 = parse_timestamp("2026-01-15T10:00:00Z")
    assert t1 == datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    assert t1.tzinfo == timezone.utc

    t2 = parse_timestamp("2026-01-15T12:00:00+02:00")
    assert t2 == t1

    t3 = parse_timestamp("2026-01-15T10:00:00.250")
    assert t3 == datetime(2026, 1, 15, 10, 0, 0, 250000, tzinfo=timezone.utc)


def test_parse_timestamp_apache_and_invalid():
    t = parse_timestamp("15/Jan/2026:12:00:05 +0200")
    assert t == datetime(2026, 1, 15, 10, 0, 5, tzinfo=timezone.utc)
    _assert_raises(ValueError, parse_timestamp, "not-a-timestamp")
    _assert_raises(ValueError, parse_timestamp, "")


def test_parse_json_line_aliases_and_extras():
    line = (
        '{"time":"2026-01-15T10:00:00Z","severity":"WARNING","app":"billing",'
        '"msg":"retry payment","duration_ms":145.5,"status_code":503,'
        '"trace_id":"tr-99","region":"eu-west","attempt":2}'
    )
    rec = parse_line(line, line_no=7)
    assert rec is not None
    assert rec.level == "WARN"
    assert rec.service == "billing"
    assert rec.message == "retry payment"
    assert rec.latency_ms == 145.5
    assert rec.status == 503
    assert rec.request_id == "tr-99"
    assert rec.extra["region"] == "eu-west"
    assert rec.extra["attempt"] == 2
    assert rec.line_no == 7
    assert rec.raw == line


def test_parse_logfmt_quoted_and_escaped():
    line = (
        'ts=2026-01-15T10:05:00Z level=CRITICAL service=auth '
        'msg="user \\"bob\\" failed\\\\timeout" status=401 latency_ms=12.5 req_id=r-42 env=prod'
    )
    rec = parse_line(line, line_no=3)
    assert rec is not None
    assert rec.level == "FATAL"
    assert rec.service == "auth"
    assert rec.message == 'user "bob" failed\\timeout'
    assert rec.status == 401
    assert rec.latency_ms == 12.5
    assert rec.request_id == "r-42"
    assert rec.extra.get("env") == "prod"


def test_parse_apache_http_with_and_without_latency():
    l1 = '192.168.1.10 - - [15/Jan/2026:10:00:05 +0000] "POST /api/login HTTP/1.1" 500 1234 152.3ms'
    r1 = parse_line(l1, line_no=1)
    assert r1 is not None
    assert r1.service == "http"
    assert r1.level == "ERROR"
    assert r1.status == 500
    assert r1.latency_ms == 152.3
    assert "POST" in r1.message and "/api/login" in r1.message and "500" in r1.message
    assert r1.extra["ip"] == "192.168.1.10"
    assert r1.extra["bytes"] == 1234

    l2 = '10.0.0.1 - alice [15/Jan/2026:10:00:06 +0200] "GET /missing HTTP/1.1" 404 -'
    r2 = parse_line(l2, line_no=2)
    assert r2 is not None
    assert r2.level == "WARN"
    assert r2.status == 404
    assert r2.latency_ms is None
    assert r2.extra["bytes"] == 0
    assert r2.timestamp == datetime(2026, 1, 15, 8, 0, 6, tzinfo=timezone.utc)

    l3 = '10.0.0.2 - - [15/Jan/2026:10:00:07 +0000] "GET /ok HTTP/1.1" 200 64'
    r3 = parse_line(l3)
    assert r3 is not None and r3.level == "INFO"


def test_parse_empty_and_malformed_lines():
    assert parse_line("   \n") is None
    assert parse_line("") is None
    _assert_raises(ValueError, parse_line, "completely unparseable garbage")
    _assert_raises(ValueError, parse_line, '{"ts":"bad","level":"INFO","msg":"x"}')
    _assert_raises(ValueError, parse_line, '{"ts":"2026-01-15T10:00:00Z","level":"BOGUS","msg":"x"}')


def test_parse_lines_collects_errors_without_crashing():
    lines = [
        '{"ts":"2026-01-15T10:00:00Z","level":"INFO","service":"s1","msg":"ok"}',
        "",
        "this is broken",
        'ts=2026-01-15T10:00:01Z level=ERROR service=s2 msg="boom"',
    ]
    records, errors = parse_lines(lines)
    assert len(records) == 2
    assert len(errors) == 1
    assert errors[0]["line_no"] == 3
    assert "broken" in errors[0]["line"]
    assert errors[0]["error"]


def test_parse_file_plain_and_gzip():
    content = (
        '{"ts":"2026-01-15T10:00:00Z","level":"INFO","service":"a","msg":"m1"}\n'
        'ts=2026-01-15T10:00:01Z level=WARN service=b msg="m2"\n'
    )
    with tempfile.TemporaryDirectory() as td:
        p_txt = Path(td) / "app.log"
        p_txt.write_text(content, encoding="utf-8")
        recs1, errs1 = parse_file(p_txt)
        assert len(recs1) == 2 and errs1 == []

        p_gz = Path(td) / "app.log.gz"
        with gzip.open(p_gz, "wt", encoding="utf-8") as fh:
            fh.write(content)
        recs2, errs2 = parse_file(p_gz)
        assert len(recs2) == 2 and errs2 == []
        assert recs2[1].level == "WARN"
