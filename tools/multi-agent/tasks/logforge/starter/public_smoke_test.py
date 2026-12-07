"""Minimal public smoke test (visible to agents).

Run with: python3 public_smoke_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    from logforge.aggregator import compute_summary, normalize_message
    from logforge.correlator import build_traces
    from logforge.exporter import export_csv, export_json, export_markdown
    from logforge.filters import filter_records
    from logforge.parser import parse_lines

    sample = [
        '{"ts":"2026-01-15T10:00:00Z","level":"INFO","service":"gateway","msg":"request start","req_id":"r1","latency_ms":10}',
        'ts=2026-01-15T10:00:01Z level=ERROR service=auth msg="bad token from 10.0.0.5" status=401 latency_ms=25.5 req_id=r1',
        '10.0.0.5 - - [15/Jan/2026:10:00:02 +0000] "POST /login HTTP/1.1" 500 128 80.0ms',
    ]
    records, errors = parse_lines(sample)
    assert len(records) == 3, f"expected 3 records, got {len(records)}"
    assert errors == [], f"expected 0 errors, got {errors}"

    errs = filter_records(records, min_level="ERROR")
    assert len(errs) == 2, f"expected 2 errors, got {len(errs)}"

    summary = compute_summary(records)
    assert summary["total"] == 3
    assert summary["error_count"] == 2
    assert "<IP>" in normalize_message("bad token from 10.0.0.5")

    traces = build_traces(records)
    assert len(traces) == 1
    assert traces[0]["request_id"] == "r1"
    assert traces[0]["has_error"] is True

    assert "gateway" in export_json(summary)
    assert "timestamp,level,service" in export_csv(records)
    assert "# LogForge Incident Report" in export_markdown(summary)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sample.log"
        p.write_text("\n".join(sample) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "logforge", "stats", str(p)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed ({proc.returncode}): {proc.stderr}"
        data = json.loads(proc.stdout)
        assert data["summary"]["total"] == 3

    print("PUBLIC SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
