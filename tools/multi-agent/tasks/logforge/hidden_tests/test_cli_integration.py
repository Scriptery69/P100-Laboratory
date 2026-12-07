"""Hidden integration tests for logforge CLI and package exports."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import logforge
from logforge.cli import main as cli_main


def _make_sample_logs() -> str:
    lines = [
        '{"ts":"2026-01-15T10:00:00Z","level":"INFO","service":"gateway","msg":"req start","req_id":"tr-1","latency_ms":10,"status":200}',
        'ts=2026-01-15T10:00:00.200Z level=ERROR service=db msg="query timeout 10.0.0.1" req_id=tr-1 latency_ms=250 status=504',
        'ts=2026-01-15T10:00:00.700Z level=ERROR service=gateway msg="upstream failed" req_id=tr-1 latency_ms=700 status=502',
        '10.0.0.5 - - [15/Jan/2026:10:01:00 +0000] "GET /health HTTP/1.1" 200 12 3.0ms',
        'malformed line should be counted not fatal',
    ]
    # Add a burst of 5 errors in minute 2
    for i in range(5):
        lines.append(
            f'ts=2026-01-15T10:02:0{i}Z level=ERROR service=auth msg="bad secret from 192.168.0.{i+1}" status=401 latency_ms=15'
        )
    return "\n".join(lines) + "\n"


def test_package_exports():
    for name in (
        "LogRecord",
        "parse_file",
        "filter_records",
        "compute_summary",
        "build_traces",
        "export_json",
        "export_csv",
        "export_markdown",
    ):
        assert hasattr(logforge, name), f"logforge missing export {name}"


def test_cli_filter_csv_and_query():
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "app.log.gz"
        with gzip.open(log_path, "wt", encoding="utf-8") as fh:
            fh.write(_make_sample_logs())
        out_csv = Path(td) / "filtered.csv"

        rc = cli_main([
            "filter",
            "--query",
            "level>=ERROR AND (service=db OR service=auth)",
            "--format",
            "csv",
            "-o",
            str(out_csv),
            str(log_path),
        ])
        assert rc == 0
        lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
        # header + 1 db + 5 auth = 7 lines
        assert len(lines) == 7


def test_cli_stats_and_fail_on_errors():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "app.log"
        p.write_text(_make_sample_logs(), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "logforge", "stats", "--fail-on-errors", str(p)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 3
        data = json.loads(proc.stdout)
        assert data["summary"]["total"] == 9
        assert data["summary"]["error_count"] == 7
        assert data["parse_errors_count"] == 1


def test_cli_traces_and_report_stdin():
    sample = _make_sample_logs()
    proc_tr = subprocess.run(
        [sys.executable, "-m", "logforge", "traces", "--slow-ms", "500", "--only-failing", "-"],
        input=sample,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tr.returncode == 0, proc_tr.stderr
    tr_data = json.loads(proc_tr.stdout)
    assert tr_data["total_traces"] == 1
    assert tr_data["traces"][0]["request_id"] == "tr-1"
    assert tr_data["traces"][0]["root_error_service"] == "db"

    proc_rep = subprocess.run(
        [sys.executable, "-m", "logforge", "report", "--format", "markdown", "--burst-min", "5", "-"],
        input=sample,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rep.returncode == 0, proc_rep.stderr
    assert "# LogForge Incident Report" in proc_rep.stdout
    assert "auth" in proc_rep.stdout


def test_cli_error_exit_codes():
    assert cli_main(["stats", "/nonexistent/path/does_not_exist.log"]) == 1
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ok.log"
        p.write_text('{"ts":"2026-01-15T10:00:00Z","level":"INFO","service":"a","msg":"ok"}\n', encoding="utf-8")
        assert cli_main(["filter", "--query", "(unclosed", str(p)]) == 2
        assert cli_main(["filter", "--status", "invalid", str(p)]) == 2
        assert cli_main(["filter", "--fail-on-errors", str(p)]) == 0
