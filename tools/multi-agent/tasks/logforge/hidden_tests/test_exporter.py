"""Hidden tests for logforge.exporter."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from logforge.exporter import (
    export_csv,
    export_json,
    export_markdown,
    export_ndjson,
    record_to_dict,
)
from logforge.models import LogRecord


def _recs() -> list[LogRecord]:
    t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    return [
        LogRecord(
            timestamp=t0,
            level="INFO",
            service="api",
            message='hello, "world"',
            latency_ms=12.5,
            status=200,
            request_id="r1",
            extra={"ip": "1.2.3.4"},
            line_no=1,
        ),
        LogRecord(
            timestamp=t0,
            level="ERROR",
            service="auth",
            message="failed",
            latency_ms=None,
            status=None,
            request_id=None,
            extra={},
            line_no=2,
        ),
    ]


def test_record_to_dict_and_export_json():
    recs = _recs()
    d = record_to_dict(recs[0])
    assert d["timestamp"].endswith("Z")
    assert d["service"] == "api"
    assert d["extra"] == {"ip": "1.2.3.4"}

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        text = export_json({"records": recs}, out, pretty=True)
        parsed = json.loads(out.read_text(encoding="utf-8"))
        assert parsed == json.loads(text)
        assert len(parsed["records"]) == 2
        assert parsed["records"][0]["status"] == 200


def test_export_csv_escaping_and_extra_column():
    recs = _recs()
    buf = io.StringIO()
    text = export_csv(recs, buf, columns=["timestamp", "service", "message", "ip", "status"])
    assert buf.getvalue() == text

    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 2
    assert rows[0]["message"] == 'hello, "world"'
    assert rows[0]["ip"] == "1.2.3.4"
    assert rows[1]["status"] == ""
    assert rows[1]["ip"] == ""


def test_export_ndjson():
    recs = _recs()
    text = export_ndjson(recs)
    lines = [ln for ln in text.strip().splitlines() if ln]
    assert len(lines) == 2
    o1 = json.loads(lines[0])
    o2 = json.loads(lines[1])
    assert o1["request_id"] == "r1"
    assert o2["level"] == "ERROR"


def test_export_markdown_sections():
    summary = {
        "total": 10,
        "by_level": {"INFO": 7, "ERROR": 3},
        "by_service": {"api": 6, "auth": 4},
        "error_count": 3,
        "error_rate": 0.3,
        "unique_request_ids": 5,
        "time_range": {"start": "2026-01-15T10:00:00Z", "end": "2026-01-15T10:05:00Z"},
        "latency": {"count": 10, "min": 1.0, "max": 200.0, "mean": 40.0, "p50": 25.0, "p95": 180.0, "p99": 195.0},
        "latency_by_service": {},
    }
    anomalies = [{"bucket_start": "2026-01-15T10:02:00Z", "error_count": 12, "mean": 2.0, "stdev": 3.0, "z_score": 3.333}]
    top_errors = [{"pattern": "Timeout <IP>", "count": 3, "services": ["auth"], "sample": "Timeout 1.2.3.4"}]
    slow_traces = [{"request_id": "r9", "duration_ms": 950.0, "services": ["api", "auth"], "has_error": True}]
    bursts = [{"service": "auth", "pattern": "Timeout <IP>", "count": 5, "start_ts": "2026-01-15T10:02:00Z", "end_ts": "2026-01-15T10:02:04Z", "window_seconds": 10.0}]

    md = export_markdown(
        summary,
        anomalies=anomalies,
        top_errors=top_errors,
        slow_traces=slow_traces,
        bursts=bursts,
    )
    assert "# LogForge Incident Report" in md
    assert "## Summary" in md
    assert "## Services" in md
    assert "## Top Error Patterns" in md
    assert "## Anomalies" in md
    assert "## Slow Traces" in md
    assert "## Bursts" in md
    assert "Timeout <IP>" in md
    assert "r9" in md
