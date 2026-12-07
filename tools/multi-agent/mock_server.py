#!/usr/bin/env python3
# [Gemini] Written by Gemini (Antigravity CLI). Self-test: python3 mock_server.py --selftest
"""Scripted local OpenAI-compatible mock server for end-to-end swarm plumbing tests.

Supports:
- Native OpenAI `tool_calls`
- Fallback `<tool_call>{...}</tool_call>` text mode (to test fallback parsing)
- Deliberate Round-1 bug + Leader `reassign_subtasks` repair round
- Deliberate sandbox escape attempt (to test tool error counting & sandboxing)
- Single-agent mode (writes all modules sequentially in one agent loop)
- Concurrent HTTP requests via ThreadingHTTPServer

Usage:
    # Standalone server:
    python3 mock_server.py --port 18090 --role leader
    python3 mock_server.py --port 18091 --role worker

    # Built-in end-to-end self-test (starts 2 mock servers, runs swarm + single, checks 33/33 hidden tests):
    python3 mock_server.py --selftest
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Reference implementations emitted by scripted mock agents
# ---------------------------------------------------------------------------

CODE_PARSER = '''"""Multi-format log parser for logforge (JSONL, logfmt, Apache/Nginx HTTP)."""

from __future__ import annotations

import gzip
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from logforge.models import LogRecord, normalize_level

_APACHE_RE = re.compile(
    r"^(?P<ip>\\S+)\\s+(?P<ident>\\S+)\\s+(?P<user>\\S+)\\s+"
    r"\\[(?P<ts>[^\\]]+)\\]\\s+"
    r'"(?P<method>[A-Z]+)\\s+(?P<path>\\S+)\\s+(?P<proto>[^"]+)"\\s+'
    r"(?P<status>\\d{3})\\s+(?P<bytes>\\d+|-)\\s*"
    r"(?:(?P<latency>\\d+(?:\\.\\d+)?)ms)?\\s*$"
)

_LOGFMT_TOKEN_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_.-]*)=(?:"((?:\\\\.|[^"\\\\])*)"|([^\\s"]+))'
)


def parse_timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid timestamp: {value!r}")
    s = value.strip()
    # Try ISO-8601 first
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass
    # Try Apache format: 15/Jan/2026:10:00:05 +0000
    try:
        dt = datetime.strptime(s, "%d/%b/%Y:%H:%M:%S %z")
        return dt.astimezone(timezone.utc)
    except ValueError as exc:
        raise ValueError(f"Unrecognized timestamp format: {value!r}") from exc


def _build_from_mapping(data: dict[str, Any], raw: str, line_no: int) -> LogRecord:
    d = dict(data)
    ts_val = None
    for k in ("timestamp", "ts", "time"):
        if k in d:
            ts_val = d.pop(k)
            break
    if ts_val is None:
        raise ValueError("Missing timestamp field")
    ts = parse_timestamp(str(ts_val))

    lvl_val = "INFO"
    for k in ("level", "lvl", "severity"):
        if k in d:
            lvl_val = d.pop(k)
            break
    level = normalize_level(str(lvl_val))

    svc_val = "unknown"
    for k in ("service", "svc", "app"):
        if k in d:
            svc_val = str(d.pop(k))
            break

    msg_val = ""
    for k in ("message", "msg"):
        if k in d:
            msg_val = str(d.pop(k))
            break

    lat_val = None
    for k in ("latency_ms", "duration_ms"):
        if k in d:
            v = d.pop(k)
            lat_val = float(v) if v not in (None, "") else None
            break

    status_val = None
    for k in ("status", "status_code"):
        if k in d:
            v = d.pop(k)
            status_val = int(v) if v not in (None, "") else None
            break

    req_val = None
    for k in ("request_id", "req_id", "trace_id"):
        if k in d:
            v = d.pop(k)
            req_val = str(v) if v not in (None, "") else None
            break

    return LogRecord(
        timestamp=ts,
        level=level,
        service=svc_val,
        message=msg_val,
        latency_ms=lat_val,
        status=status_val,
        request_id=req_val,
        extra=d,
        raw=raw,
        line_no=line_no,
    )


def _unescape_logfmt(val: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(val):
        ch = val[i]
        if ch == "\\\\" and i + 1 < len(val):
            nxt = val[i + 1]
            if nxt == "n":
                out.append("\\n")
            elif nxt == "t":
                out.append("\\t")
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_line(line: str, line_no: int = 0) -> LogRecord | None:
    raw = line.rstrip("\\r\\n")
    s = raw.strip()
    if not s:
        return None

    # 1. JSON Lines
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON log: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSON log line must be an object")
        return _build_from_mapping(obj, raw, line_no)

    # 2. Apache / Nginx HTTP access log
    m = _APACHE_RE.match(s)
    if m:
        ts = parse_timestamp(m.group("ts"))
        status = int(m.group("status"))
        if status >= 500:
            level = "ERROR"
        elif status >= 400:
            level = "WARN"
        else:
            level = "INFO"
        bytes_raw = m.group("bytes")
        bytes_val = 0 if bytes_raw == "-" else int(bytes_raw)
        lat = float(m.group("latency")) if m.group("latency") is not None else None
        method = m.group("method")
        path = m.group("path")
        return LogRecord(
            timestamp=ts,
            level=level,
            service="http",
            message=f"{method} {path} -> {status}",
            latency_ms=lat,
            status=status,
            request_id=None,
            extra={
                "ip": m.group("ip"),
                "user": m.group("user"),
                "method": method,
                "path": path,
                "proto": m.group("proto"),
                "bytes": bytes_val,
            },
            raw=raw,
            line_no=line_no,
        )

    # 3. logfmt
    pos = 0
    kv: dict[str, Any] = {}
    while pos < len(s):
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if pos >= len(s):
            break
        tm = _LOGFMT_TOKEN_RE.match(s, pos)
        if not tm:
            raise ValueError(f"Malformed logfmt token at pos {pos}: {s[pos:pos+20]!r}")
        key = tm.group(1)
        val = _unescape_logfmt(tm.group(2)) if tm.group(2) is not None else tm.group(3)
        kv[key] = val
        pos = tm.end()
    if not kv:
        raise ValueError(f"Unrecognized log format: {s[:40]!r}")
    return _build_from_mapping(kv, raw, line_no)


def parse_lines(lines: Iterable[str]) -> tuple[list[LogRecord], list[dict[str, Any]]]:
    records: list[LogRecord] = []
    errors: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        try:
            rec = parse_line(line, line_no=idx)
            if rec is not None:
                records.append(rec)
        except Exception as exc:
            errors.append({"line_no": idx, "line": line.rstrip("\\r\\n"), "error": str(exc)})
    return records, errors


def parse_file(path: str | Path) -> tuple[list[LogRecord], list[dict[str, Any]]]:
    p = Path(path)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            return parse_lines(fh)
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        return parse_lines(fh)
'''

CODE_FILTERS_BUGGY = '''"""Intentionally buggy Round-1 filters.py to exercise Leader verification & reassignment."""
from logforge.models import LogRecord

def parse_status_spec(spec: str):
    raise NotImplementedError("buggy placeholder")

def compile_query(expr: str):
    raise NotImplementedError("buggy placeholder")

def filter_records(records, **kwargs):
    return []  # Deliberately broken in Round 1!
'''

CODE_FILTERS = '''"""Composable filters and boolean query compiler for logforge."""

from __future__ import annotations

import fnmatch
import re
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from logforge.models import LEVEL_ORDER, LogRecord, normalize_level


def _parse_utc(val: str | datetime) -> datetime:
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    s = str(val).strip()
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_status_spec(spec: str) -> Callable[[int | None], bool]:
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Empty status spec")
    checks: list[Callable[[int], bool]] = []
    for raw_part in spec.split(","):
        part = raw_part.strip().lower()
        if not part:
            raise ValueError(f"Empty token in status spec: {spec!r}")
        m_cls = re.fullmatch(r"([1-5])xx", part)
        if m_cls:
            lo = int(m_cls.group(1)) * 100
            hi = lo + 99
            checks.append(lambda s, a=lo, b=hi: a <= s <= b)
            continue
        m_rng = re.fullmatch(r"(\\d{3})-(\\d{3})", part)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            if lo > hi:
                raise ValueError(f"Invalid status range {part!r}")
            checks.append(lambda s, a=lo, b=hi: a <= s <= b)
            continue
        m_exact = re.fullmatch(r"\\d{3}", part)
        if m_exact:
            code = int(part)
            checks.append(lambda s, c=code: s == c)
            continue
        raise ValueError(f"Invalid status spec token: {raw_part!r}")

    def _match(status: int | None) -> bool:
        if status is None:
            return False
        return any(fn(status) for fn in checks)

    return _match


# --- Boolean query lexer & recursive-descent parser ---

_TOKEN_SPEC = re.compile(
    r"\\s*(?:"
    r"(?P<LPAREN>\\()|"
    r"(?P<RPAREN>\\))|"
    r"(?P<OP>>=|<=|!=|!~|=|>|<|~)|"
    r'"(?P<QSTR>(?:\\\\.|[^"\\\\])*)"|'
    r'(?P<WORD>[^\\s()=<>!~"]+)'
    r")"
)


def _tokenize_query(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_SPEC.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected character in query at pos {pos}: {expr[pos:pos+15]!r}")
        kind = m.lastgroup or ""
        if kind == "QSTR":
            raw = m.group("QSTR")
            val = re.sub(r"\\\\(.)", r"\\1", raw)
            tokens.append(("VALUE", val))
        elif kind == "WORD":
            w = m.group("WORD")
            up = w.upper()
            if up in ("AND", "OR", "NOT"):
                tokens.append((up, up))
            else:
                tokens.append(("WORD", w))
        else:
            tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


def _make_predicate(field: str, op: str, raw_val: str) -> Callable[[LogRecord], bool]:
    f = field.strip()
    if f == "level":
        target_order = LEVEL_ORDER[normalize_level(raw_val)]
        if op == "=":
            return lambda r: LEVEL_ORDER[r.level] == target_order
        if op == "!=":
            return lambda r: LEVEL_ORDER[r.level] != target_order
        if op == ">":
            return lambda r: LEVEL_ORDER[r.level] > target_order
        if op == ">=":
            return lambda r: LEVEL_ORDER[r.level] >= target_order
        if op == "<":
            return lambda r: LEVEL_ORDER[r.level] < target_order
        if op == "<=":
            return lambda r: LEVEL_ORDER[r.level] <= target_order
        if op in ("~", "!~"):
            rx = re.compile(raw_val)
            return (lambda r: bool(rx.search(r.level))) if op == "~" else (lambda r: not rx.search(r.level))
        raise ValueError(f"Unsupported operator {op!r} for level")

    if f in ("status", "latency", "latency_ms"):
        attr = "status" if f == "status" else "latency_ms"
        if op in ("~", "!~"):
            rx = re.compile(raw_val)
            return (
                (lambda r: getattr(r, attr) is not None and bool(rx.search(str(getattr(r, attr)))))
                if op == "~"
                else (lambda r: getattr(r, attr) is None or not rx.search(str(getattr(r, attr))))
            )
        num = int(raw_val) if attr == "status" else float(raw_val)
        def _cmp(r: LogRecord) -> bool:
            v = getattr(r, attr)
            if v is None:
                return op == "!="
            if op == "=":
                return v == num
            if op == "!=":
                return v != num
            if op == ">":
                return v > num
            if op == ">=":
                return v >= num
            if op == "<":
                return v < num
            if op == "<=":
                return v <= num
            raise ValueError(f"Unsupported operator {op!r}")
        return _cmp

    def _extract(r: LogRecord) -> Any:
        if f == "service":
            return r.service
        if f in ("msg", "message"):
            return r.message
        if f in ("request_id", "req_id"):
            return r.request_id
        if f.startswith("extra."):
            return r.extra.get(f[6:])
        raise ValueError(f"Unknown query field: {f!r}")

    if f not in ("service", "msg", "message", "request_id", "req_id") and not f.startswith("extra."):
        raise ValueError(f"Unknown query field: {f!r}")

    if op in ("~", "!~"):
        rx = re.compile(raw_val)
        return (
            (lambda r: _extract(r) is not None and bool(rx.search(str(_extract(r)))))
            if op == "~"
            else (lambda r: _extract(r) is None or not rx.search(str(_extract(r))))
        )

    def _str_cmp(r: LogRecord) -> bool:
        v = _extract(r)
        if v is None:
            return op == "!="
        sv = str(v)
        if op == "=":
            return sv == raw_val
        if op == "!=":
            return sv != raw_val
        if op == ">":
            return sv > raw_val
        if op == ">=":
            return sv >= raw_val
        if op == "<":
            return sv < raw_val
        if op == "<=":
            return sv <= raw_val
        raise ValueError(f"Unsupported operator {op!r}")

    return _str_cmp


def compile_query(expr: str) -> Callable[[LogRecord], bool]:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Empty query expression")
    tokens = _tokenize_query(expr)
    if not tokens:
        raise ValueError("Empty query expression")
    pos = 0

    def peek() -> tuple[str, str] | None:
        return tokens[pos] if pos < len(tokens) else None

    def consume(expected: str | None = None) -> tuple[str, str]:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of query")
        tok = tokens[pos]
        if expected and tok[0] != expected:
            raise ValueError(f"Expected {expected}, got {tok}")
        pos += 1
        return tok

    def parse_or() -> Callable[[LogRecord], bool]:
        left = parse_and()
        while peek() and peek()[0] == "OR":
            consume("OR")
            right = parse_and()
            prev = left
            left = lambda r, a=prev, b=right: a(r) or b(r)
        return left

    def parse_and() -> Callable[[LogRecord], bool]:
        left = parse_not()
        while peek() and peek()[0] == "AND":
            consume("AND")
            right = parse_not()
            prev = left
            left = lambda r, a=prev, b=right: a(r) and b(r)
        return left

    def parse_not() -> Callable[[LogRecord], bool]:
        if peek() and peek()[0] == "NOT":
            consume("NOT")
            sub = parse_not()
            return lambda r, fn=sub: not fn(r)
        return parse_primary()

    def parse_primary() -> Callable[[LogRecord], bool]:
        tok = peek()
        if not tok:
            raise ValueError("Unexpected end of query")
        if tok[0] == "LPAREN":
            consume("LPAREN")
            inner = parse_or()
            consume("RPAREN")
            return inner
        if tok[0] != "WORD":
            raise ValueError(f"Expected field name, got {tok}")
        field = consume("WORD")[1]
        op = consume("OP")[1]
        val_tok = consume()
        if val_tok[0] not in ("WORD", "VALUE", "AND", "OR", "NOT"):
            raise ValueError(f"Expected value after operator {op}, got {val_tok}")
        return _make_predicate(field, op, val_tok[1])

    fn = parse_or()
    if pos != len(tokens):
        raise ValueError(f"Unexpected trailing token: {tokens[pos]}")
    return fn


def filter_records(
    records: Iterable[LogRecord],
    *,
    min_level: str | None = None,
    levels: Iterable[str] | None = None,
    since: str | datetime | None = None,
    until: str | datetime | None = None,
    services: Iterable[str] | None = None,
    message_regex: str | None = None,
    exclude_regex: str | None = None,
    ignore_case: bool = False,
    min_latency_ms: float | None = None,
    max_latency_ms: float | None = None,
    status_spec: str | None = None,
    request_id: str | None = None,
    query: str | None = None,
) -> list[LogRecord]:
    min_lvl_ord = LEVEL_ORDER[normalize_level(min_level)] if min_level else None
    lvl_set = {normalize_level(lv) for lv in levels} if levels is not None else None
    since_dt = _parse_utc(since) if since is not None else None
    until_dt = _parse_utc(until) if until is not None else None
    svc_patterns = list(services) if services is not None else None
    flags = re.IGNORECASE if ignore_case else 0
    inc_rx = re.compile(message_regex, flags) if message_regex else None
    exc_rx = re.compile(exclude_regex, flags) if exclude_regex else None
    status_fn = parse_status_spec(status_spec) if status_spec else None
    query_fn = compile_query(query) if query else None

    out: list[LogRecord] = []
    for r in records:
        if min_lvl_ord is not None and LEVEL_ORDER[r.level] < min_lvl_ord:
            continue
        if lvl_set is not None and r.level not in lvl_set:
            continue
        if since_dt is not None and r.timestamp < since_dt:
            continue
        if until_dt is not None and r.timestamp > until_dt:
            continue
        if svc_patterns is not None and not any(fnmatch.fnmatchcase(r.service, pat) for pat in svc_patterns):
            continue
        if inc_rx is not None and not inc_rx.search(r.message):
            continue
        if exc_rx is not None and exc_rx.search(r.message):
            continue
        if min_latency_ms is not None and (r.latency_ms is None or r.latency_ms < min_latency_ms):
            continue
        if max_latency_ms is not None and (r.latency_ms is None or r.latency_ms > max_latency_ms):
            continue
        if status_fn is not None and not status_fn(r.status):
            continue
        if request_id is not None and r.request_id != request_id:
            continue
        if query_fn is not None and not query_fn(r):
            continue
        out.append(r)
    return out
'''

CODE_AGGREGATOR = '''"""Analytics, time-bucketing, anomaly detection and error pattern grouping."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from logforge.models import LogRecord

_UUID_RE = re.compile(r"\\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\\b")
_IPV4_RE = re.compile(r"\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b")
_HEX_RE = re.compile(r"\\b0[xX][0-9a-fA-F]+\\b")
_NUM_RE = re.compile(r"\\b\\d+(?:\\.\\d+)?\\b")


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if p < 0 or p > 100:
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    xs = sorted(float(v) for v in values)
    idx = (p / 100.0) * (len(xs) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def normalize_message(msg: str) -> str:
    s = _UUID_RE.sub("<UUID>", msg)
    s = _IPV4_RE.sub("<IP>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _NUM_RE.sub("<NUM>", s)
    return s


def compute_latency_stats(records: Iterable[LogRecord]) -> dict[str, Any]:
    vals = [float(r.latency_ms) for r in records if r.latency_ms is not None]
    if not vals:
        return {"count": 0, "min": None, "max": None, "mean": None, "p50": None, "p95": None, "p99": None}
    return {
        "count": len(vals),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "mean": round(sum(vals) / len(vals), 3),
        "p50": round(percentile(vals, 50), 3),
        "p95": round(percentile(vals, 95), 3),
        "p99": round(percentile(vals, 99), 3),
    }


def compute_summary(records: Sequence[LogRecord]) -> dict[str, Any]:
    recs = list(records)
    total = len(recs)
    by_level = Counter(r.level for r in recs)
    by_service = Counter(r.service for r in recs)
    error_count = sum(1 for r in recs if r.level in ("ERROR", "FATAL"))
    error_rate = round(error_count / total, 6) if total > 0 else 0.0
    unique_reqs = len({r.request_id for r in recs if r.request_id is not None})
    if recs:
        ts_list = [r.timestamp for r in recs]
        time_range = {"start": _iso_utc(min(ts_list)), "end": _iso_utc(max(ts_list))}
    else:
        time_range = {"start": None, "end": None}

    grouped: dict[str, list[LogRecord]] = defaultdict(list)
    for r in recs:
        grouped[r.service].append(r)

    return {
        "total": total,
        "by_level": dict(sorted(by_level.items())),
        "by_service": dict(sorted(by_service.items())),
        "error_count": error_count,
        "error_rate": error_rate,
        "unique_request_ids": unique_reqs,
        "time_range": time_range,
        "latency": compute_latency_stats(recs),
        "latency_by_service": {svc: compute_latency_stats(items) for svc, items in sorted(grouped.items())},
    }


def time_buckets(records: Iterable[LogRecord], bucket_seconds: int = 60) -> list[dict[str, Any]]:
    if bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be > 0")
    buckets: dict[int, dict[str, Any]] = {}
    for r in records:
        epoch = int(r.timestamp.timestamp())
        b_epoch = (epoch // bucket_seconds) * bucket_seconds
        entry = buckets.get(b_epoch)
        if entry is None:
            entry = {"count": 0, "error_count": 0, "lats": []}
            buckets[b_epoch] = entry
        entry["count"] += 1
        if r.level in ("ERROR", "FATAL"):
            entry["error_count"] += 1
        if r.latency_ms is not None:
            entry["lats"].append(float(r.latency_ms))

    out: list[dict[str, Any]] = []
    for b_epoch in sorted(buckets):
        entry = buckets[b_epoch]
        lats = entry["lats"]
        dt = datetime.fromtimestamp(b_epoch, tz=timezone.utc)
        out.append({
            "bucket_start": _iso_utc(dt),
            "bucket_epoch": b_epoch,
            "count": entry["count"],
            "error_count": entry["error_count"],
            "avg_latency_ms": round(sum(lats) / len(lats), 3) if lats else None,
        })
    return out


def detect_anomalies(
    buckets: Sequence[dict[str, Any]],
    *,
    z_threshold: float = 2.0,
    min_errors: int = 3,
) -> list[dict[str, Any]]:
    if len(buckets) < 2:
        return []
    counts = [int(b["error_count"]) for b in buckets]
    mean = sum(counts) / len(counts)
    var = sum((c - mean) ** 2 for c in counts) / len(counts)
    stdev = math.sqrt(var)
    if stdev == 0.0:
        return []
    anomalies: list[dict[str, Any]] = []
    for b in buckets:
        c = int(b["error_count"])
        z = (c - mean) / stdev
        if c >= min_errors and z >= z_threshold:
            anomalies.append({
                "bucket_start": b["bucket_start"],
                "error_count": c,
                "mean": round(mean, 3),
                "stdev": round(stdev, 3),
                "z_score": round(z, 3),
            })
    return anomalies


def top_error_patterns(records: Iterable[LogRecord], top_n: int = 10) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.level not in ("ERROR", "FATAL"):
            continue
        pat = normalize_message(r.message)
        g = groups.get(pat)
        if g is None:
            groups[pat] = {"pattern": pat, "count": 1, "services": {r.service}, "sample": r.message}
        else:
            g["count"] += 1
            g["services"].add(r.service)

    ranked = sorted(groups.values(), key=lambda x: (-x["count"], x["pattern"]))[:top_n]
    return [
        {
            "pattern": g["pattern"],
            "count": g["count"],
            "services": sorted(g["services"]),
            "sample": g["sample"],
        }
        for g in ranked
    ]
'''

CODE_CORRELATOR = '''"""Request tracing, error propagation, and burst detection."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from logforge.aggregator import normalize_message
from logforge.models import LEVEL_ORDER, LogRecord


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_traces(records: Iterable[LogRecord]) -> list[dict[str, Any]]:
    by_req: dict[str, list[LogRecord]] = defaultdict(list)
    for r in records:
        if r.request_id is not None:
            by_req[r.request_id].append(r)

    traces: list[dict[str, Any]] = []
    for req_id, items in by_req.items():
        items.sort(key=lambda r: (r.timestamp, r.line_no))
        start = items[0].timestamp
        end = items[-1].timestamp
        if len(items) == 1:
            duration_ms = round(float(items[0].latency_ms), 3) if items[0].latency_ms is not None else 0.0
        else:
            duration_ms = round((end - start).total_seconds() * 1000.0, 3)

        services: list[str] = []
        for r in items:
            if r.service not in services:
                services.append(r.service)

        max_level = max((r.level for r in items), key=lambda lv: LEVEL_ORDER[lv])
        has_error = max_level in ("ERROR", "FATAL")

        root_err_svc = None
        affected: list[str] = []
        first_err_idx = None
        for idx, r in enumerate(items):
            if r.level in ("ERROR", "FATAL"):
                root_err_svc = r.service
                first_err_idx = idx
                break
        if first_err_idx is not None:
            for r in items[first_err_idx:]:
                if r.service != root_err_svc and r.service not in affected:
                    affected.append(r.service)

        traces.append({
            "request_id": req_id,
            "start_ts": _iso_utc(start),
            "end_ts": _iso_utc(end),
            "duration_ms": duration_ms,
            "services": services,
            "record_count": len(items),
            "max_level": max_level,
            "has_error": has_error,
            "root_error_service": root_err_svc,
            "affected_services": affected,
        })

    traces.sort(key=lambda t: (t["start_ts"], t["request_id"]))
    return traces


def find_slow_traces(traces: Sequence[dict[str, Any]], threshold_ms: float) -> list[dict[str, Any]]:
    matched = [t for t in traces if float(t["duration_ms"]) >= threshold_ms]
    matched.sort(key=lambda t: (-float(t["duration_ms"]), t["request_id"]))
    return matched


def find_failing_traces(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [t for t in traces if t.get("has_error")]


def detect_bursts(
    records: Iterable[LogRecord],
    *,
    window_seconds: float = 10.0,
    min_count: int = 5,
    only_errors: bool = True,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[LogRecord]] = defaultdict(list)
    for r in records:
        if only_errors and r.level not in ("ERROR", "FATAL"):
            continue
        pat = normalize_message(r.message)
        groups[(r.service, pat)].append(r)

    bursts: list[dict[str, Any]] = []
    for (service, pat), items in groups.items():
        items.sort(key=lambda r: (r.timestamp, r.line_no))
        n = len(items)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and (items[j + 1].timestamp - items[i].timestamp).total_seconds() <= window_seconds:
                j += 1
            cnt = j - i + 1
            if cnt >= min_count:
                bursts.append({
                    "service": service,
                    "pattern": pat,
                    "count": cnt,
                    "start_ts": _iso_utc(items[i].timestamp),
                    "end_ts": _iso_utc(items[j].timestamp),
                    "window_seconds": float(window_seconds),
                })
                i = j + 1
            else:
                i += 1

    bursts.sort(key=lambda b: (b["start_ts"], b["service"], b["pattern"]))
    return bursts
'''

CODE_EXPORTER = '''"""Exporters (JSON, CSV, NDJSON, Markdown) for logforge."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO

from logforge.models import LogRecord

_DEFAULT_CSV_COLS = ["timestamp", "level", "service", "message", "status", "latency_ms", "request_id"]


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def record_to_dict(record: LogRecord) -> dict[str, Any]:
    return {
        "timestamp": _iso_utc(record.timestamp),
        "level": record.level,
        "service": record.service,
        "message": record.message,
        "latency_ms": record.latency_ms,
        "status": record.status,
        "request_id": record.request_id,
        "extra": dict(record.extra),
        "line_no": record.line_no,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, LogRecord):
        return record_to_dict(obj)
    if isinstance(obj, datetime):
        return _iso_utc(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_output(text: str, output: str | Path | TextIO | None) -> str:
    if output is None:
        return text
    if isinstance(output, (str, Path)):
        p = Path(output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    else:
        output.write(text)
    return text


def export_json(data: Any, output: str | Path | TextIO | None = None, *, pretty: bool = True) -> str:
    text = json.dumps(data, indent=2 if pretty else None, ensure_ascii=False, default=_json_default)
    if pretty:
        text += "\\n"
    return _write_output(text, output)


def export_csv(
    records: Iterable[LogRecord],
    output: str | Path | TextIO | None = None,
    *,
    columns: Sequence[str] | None = None,
) -> str:
    cols = list(columns) if columns else list(_DEFAULT_CSV_COLS)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\\n")
    writer.writerow(cols)
    for r in records:
        d = record_to_dict(r)
        row: list[Any] = []
        for col in cols:
            val = d[col] if col in d else r.extra.get(col)
            row.append("" if val is None else val)
        writer.writerow(row)
    return _write_output(buf.getvalue(), output)


def export_ndjson(records: Iterable[LogRecord], output: str | Path | TextIO | None = None) -> str:
    lines = [json.dumps(record_to_dict(r), ensure_ascii=False) for r in records]
    text = ("\\n".join(lines) + "\\n") if lines else ""
    return _write_output(text, output)


def export_markdown(
    summary: dict[str, Any],
    *,
    anomalies: Sequence[dict[str, Any]] | None = None,
    top_errors: Sequence[dict[str, Any]] | None = None,
    slow_traces: Sequence[dict[str, Any]] | None = None,
    bursts: Sequence[dict[str, Any]] | None = None,
    output: str | Path | TextIO | None = None,
) -> str:
    lat = summary.get("latency") or {}
    lines: list[str] = [
        "# LogForge Incident Report",
        "",
        "## Summary",
        f"- Total records: {summary.get('total', 0)}",
        f"- Error count: {summary.get('error_count', 0)}",
        f"- Error rate: {summary.get('error_rate', 0.0):.2%}",
        f"- Unique request IDs: {summary.get('unique_request_ids', 0)}",
        f"- Latency (ms): p50={lat.get('p50')} | p95={lat.get('p95')} | p99={lat.get('p99')}",
        "",
        "## Services",
        "| Service | Count |",
        "|---|---:|",
    ]
    for svc, cnt in sorted((summary.get("by_service") or {}).items()):
        lines.append(f"| {svc} | {cnt} |")

    lines.extend(["", "## Top Error Patterns"])
    if top_errors:
        lines.extend(["| Count | Services | Pattern |", "|---:|---|---|"])
        for e in top_errors:
            svcs = ", ".join(e.get("services") or [])
            lines.append(f"| {e['count']} | {svcs} | `{e['pattern']}` |")
    else:
        lines.append("None.")

    lines.extend(["", "## Anomalies"])
    if anomalies:
        lines.extend(["| Bucket | Errors | Z-Score |", "|---|---:|---:|"])
        for a in anomalies:
            lines.append(f"| {a['bucket_start']} | {a['error_count']} | {a['z_score']} |")
    else:
        lines.append("None.")

    if slow_traces is not None:
        lines.extend(["", "## Slow Traces"])
        if slow_traces:
            lines.extend(["| Request ID | Duration (ms) | Services | Error |", "|---|---:|---|---|"])
            for tr in slow_traces:
                lines.append(f"| {tr['request_id']} | {tr['duration_ms']} | {', '.join(tr['services'])} | {tr['has_error']} |")
        else:
            lines.append("None.")

    if bursts is not None:
        lines.extend(["", "## Bursts"])
        if bursts:
            lines.extend(["| Service | Count | Start | Pattern |", "|---|---:|---|---|"])
            for b in bursts:
                lines.append(f"| {b['service']} | {b['count']} | {b['start_ts']} | `{b['pattern']}` |")
        else:
            lines.append("None.")

    text = "\\n".join(lines) + "\\n"
    return _write_output(text, output)
'''

CODE_CLI = '''"""CLI entrypoint for logforge."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from logforge.aggregator import compute_summary, detect_anomalies, time_buckets, top_error_patterns
from logforge.correlator import build_traces, detect_bursts, find_failing_traces, find_slow_traces
from logforge.exporter import export_csv, export_json, export_markdown, export_ndjson
from logforge.filters import filter_records
from logforge.models import LogRecord
from logforge.parser import parse_file, parse_lines


def _add_filter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--min-level", default=None)
    p.add_argument("--level", action="append", dest="levels", default=None)
    p.add_argument("--since", default=None)
    p.add_argument("--until", default=None)
    p.add_argument("--service", action="append", dest="services", default=None)
    p.add_argument("--grep", dest="message_regex", default=None)
    p.add_argument("--exclude", dest="exclude_regex", default=None)
    p.add_argument("-i", "--ignore-case", action="store_true")
    p.add_argument("--min-latency", type=float, default=None)
    p.add_argument("--max-latency", type=float, default=None)
    p.add_argument("--status", dest="status_spec", default=None)
    p.add_argument("--request-id", default=None)
    p.add_argument("--query", default=None)
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--fail-on-errors", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="logforge", description="Structured log analyzer & incident report CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_filt = sub.add_parser("filter")
    _add_filter_args(p_filt)
    p_filt.add_argument("--format", choices=["json", "ndjson", "csv"], default="ndjson")
    p_filt.add_argument("files", nargs="+")

    p_stats = sub.add_parser("stats")
    _add_filter_args(p_stats)
    p_stats.add_argument("--bucket-seconds", type=int, default=60)
    p_stats.add_argument("--z-threshold", type=float, default=2.0)
    p_stats.add_argument("--min-errors", type=int, default=3)
    p_stats.add_argument("--top-n", type=int, default=10)
    p_stats.add_argument("--format", choices=["json", "markdown"], default="json")
    p_stats.add_argument("files", nargs="+")

    p_tr = sub.add_parser("traces")
    _add_filter_args(p_tr)
    p_tr.add_argument("--slow-ms", type=float, default=None)
    p_tr.add_argument("--only-failing", action="store_true")
    p_tr.add_argument("--format", choices=["json"], default="json")
    p_tr.add_argument("files", nargs="+")

    p_rep = sub.add_parser("report")
    _add_filter_args(p_rep)
    p_rep.add_argument("--bucket-seconds", type=int, default=60)
    p_rep.add_argument("--z-threshold", type=float, default=2.0)
    p_rep.add_argument("--min-errors", type=int, default=3)
    p_rep.add_argument("--top-n", type=int, default=10)
    p_rep.add_argument("--slow-ms", type=float, default=500.0)
    p_rep.add_argument("--burst-window", type=float, default=10.0)
    p_rep.add_argument("--burst-min", type=int, default=5)
    p_rep.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_rep.add_argument("files", nargs="+")

    return ap


def _load_inputs(files: Sequence[str]) -> tuple[list[LogRecord], list[dict[str, Any]]]:
    all_recs: list[LogRecord] = []
    all_errs: list[dict[str, Any]] = []
    for f in files:
        if f == "-":
            recs, errs = parse_lines(sys.stdin)
        else:
            recs, errs = parse_file(Path(f))
        all_recs.extend(recs)
        all_errs.extend(errs)
    return all_recs, all_errs


def _emit(text: str, output: str | None) -> None:
    if output is None:
        sys.stdout.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        records, parse_errors = _load_inputs(args.files)
    except OSError as exc:
        print(f"I/O error: {exc}", file=sys.stderr)
        return 1

    try:
        filtered = filter_records(
            records,
            min_level=args.min_level,
            levels=args.levels,
            since=args.since,
            until=args.until,
            services=args.services,
            message_regex=args.message_regex,
            exclude_regex=args.exclude_regex,
            ignore_case=args.ignore_case,
            min_latency_ms=args.min_latency,
            max_latency_ms=args.max_latency,
            status_spec=args.status_spec,
            request_id=args.request_id,
            query=args.query,
        )
    except (ValueError, re.error) as exc:
        print(f"Filter/query error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "filter":
        if args.format == "json":
            txt = export_json(filtered, args.output)
        elif args.format == "csv":
            txt = export_csv(filtered, args.output)
        else:
            txt = export_ndjson(filtered, args.output)
        _emit(txt, args.output)
        if args.fail_on_errors and any(r.level in ("ERROR", "FATAL") for r in filtered):
            return 3
        return 0

    if args.cmd == "stats":
        try:
            summary = compute_summary(filtered)
            buckets = time_buckets(filtered, bucket_seconds=args.bucket_seconds)
            anomalies = detect_anomalies(buckets, z_threshold=args.z_threshold, min_errors=args.min_errors)
            top_errs = top_error_patterns(filtered, top_n=args.top_n)
        except ValueError as exc:
            print(f"Stats error: {exc}", file=sys.stderr)
            return 2
        if args.format == "markdown":
            txt = export_markdown(summary, anomalies=anomalies, top_errors=top_errs, output=args.output)
        else:
            payload = {
                "summary": summary,
                "buckets": buckets,
                "anomalies": anomalies,
                "top_errors": top_errs,
                "parse_errors_count": len(parse_errors),
            }
            txt = export_json(payload, args.output)
        _emit(txt, args.output)
        if args.fail_on_errors and (anomalies or summary["error_count"] > 0):
            return 3
        return 0

    if args.cmd == "traces":
        traces = build_traces(filtered)
        if args.slow_ms is not None:
            traces = find_slow_traces(traces, threshold_ms=args.slow_ms)
        if args.only_failing:
            traces = find_failing_traces(traces)
        txt = export_json({"traces": traces, "total_traces": len(traces)}, args.output)
        _emit(txt, args.output)
        if args.fail_on_errors and any(t.get("has_error") for t in traces):
            return 3
        return 0

    if args.cmd == "report":
        try:
            summary = compute_summary(filtered)
            buckets = time_buckets(filtered, bucket_seconds=args.bucket_seconds)
            anomalies = detect_anomalies(buckets, z_threshold=args.z_threshold, min_errors=args.min_errors)
            top_errs = top_error_patterns(filtered, top_n=args.top_n)
            traces = build_traces(filtered)
            slow_tr = find_slow_traces(traces, threshold_ms=args.slow_ms)
            bursts = detect_bursts(filtered, window_seconds=args.burst_window, min_count=args.burst_min)
        except ValueError as exc:
            print(f"Report error: {exc}", file=sys.stderr)
            return 2
        if args.format == "json":
            txt = export_json(
                {
                    "summary": summary,
                    "buckets": buckets,
                    "anomalies": anomalies,
                    "top_errors": top_errs,
                    "slow_traces": slow_tr,
                    "bursts": bursts,
                    "parse_errors_count": len(parse_errors),
                },
                args.output,
            )
        else:
            txt = export_markdown(
                summary,
                anomalies=anomalies,
                top_errors=top_errs,
                slow_traces=slow_tr,
                bursts=bursts,
                output=args.output,
            )
        _emit(txt, args.output)
        if args.fail_on_errors and (anomalies or bursts or summary["error_count"] > 0):
            return 3
        return 0

    return 2
'''

CODE_MAIN = '''"""python3 -m logforge entrypoint."""

from logforge.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
'''

CODE_INIT = '''"""logforge package exports."""

from logforge.aggregator import compute_summary
from logforge.correlator import build_traces
from logforge.exporter import export_csv, export_json, export_markdown
from logforge.filters import filter_records
from logforge.models import LEVEL_ORDER, LogRecord, normalize_level
from logforge.parser import parse_file

__all__ = [
    "LEVEL_ORDER",
    "LogRecord",
    "normalize_level",
    "parse_file",
    "filter_records",
    "compute_summary",
    "build_traces",
    "export_json",
    "export_csv",
    "export_markdown",
]
'''

MODULE_FILES: dict[str, list[tuple[str, str]]] = {
    "parser": [("logforge/parser.py", CODE_PARSER)],
    "filters": [("logforge/filters.py", CODE_FILTERS)],
    "aggregator": [("logforge/aggregator.py", CODE_AGGREGATOR)],
    "correlator": [("logforge/correlator.py", CODE_CORRELATOR)],
    "exporter": [("logforge/exporter.py", CODE_EXPORTER)],
    "cli": [
        ("logforge/cli.py", CODE_CLI),
        ("logforge/__main__.py", CODE_MAIN),
        ("logforge/__init__.py", CODE_INIT),
    ],
}

PLAN_RESPONSE = json.dumps(
    {
        "subtasks": [
            {"id": "parser", "title": "Implement logforge/parser.py", "files": ["logforge/parser.py"], "depends_on": [], "instructions": "Implement parse_timestamp, parse_line, parse_lines, parse_file per SPEC.md."},
            {"id": "filters", "title": "Implement logforge/filters.py", "files": ["logforge/filters.py"], "depends_on": [], "instructions": "Implement parse_status_spec, compile_query, filter_records per SPEC.md."},
            {"id": "aggregator", "title": "Implement logforge/aggregator.py", "files": ["logforge/aggregator.py"], "depends_on": [], "instructions": "Implement percentile, normalize_message, compute_latency_stats, compute_summary, time_buckets, detect_anomalies, top_error_patterns per SPEC.md."},
            {"id": "correlator", "title": "Implement logforge/correlator.py", "files": ["logforge/correlator.py"], "depends_on": ["aggregator"], "instructions": "Implement build_traces, find_slow_traces, find_failing_traces, detect_bursts per SPEC.md."},
            {"id": "exporter", "title": "Implement logforge/exporter.py", "files": ["logforge/exporter.py"], "depends_on": [], "instructions": "Implement record_to_dict, export_json, export_csv, export_ndjson, export_markdown per SPEC.md."},
            {"id": "cli", "title": "Implement logforge CLI & exports", "files": ["logforge/cli.py", "logforge/__main__.py", "logforge/__init__.py"], "depends_on": ["parser", "filters", "aggregator", "correlator", "exporter"], "instructions": "Integrate all modules into logforge/cli.py, logforge/__main__.py, and logforge/__init__.py per SPEC.md."},
        ]
    },
    indent=2,
)


# ---------------------------------------------------------------------------
# Scripted response engine
# ---------------------------------------------------------------------------

def _tc(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _estimate_tokens(messages: list[dict[str, Any]], completion: str) -> dict[str, int]:
    pt = max(20, sum(len(str(m.get("content") or "")) for m in messages) // 4)
    ct = max(10, len(completion) // 4)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


class MockEngine:
    """Deterministic multi-role OpenAI-compatible mock response generator."""

    def __init__(self, *, inject_round1_bug: bool = True, use_fallback_on_fix: bool = True, delay_s: float = 0.05) -> None:
        self.inject_round1_bug = inject_round1_bug
        self.use_fallback_on_fix = use_fallback_on_fix
        self.delay_s = delay_s
        self._lock = threading.Lock()
        self.request_count = 0

    def handle_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        with self._lock:
            self.request_count += 1

        messages: list[dict[str, Any]] = body.get("messages") or []
        model = body.get("model", "mock-model")
        sys_txt = messages[0].get("content", "") if messages else ""
        first_user = messages[1].get("content", "") if len(messages) > 1 else ""
        tool_msgs = [m for m in messages if m.get("role") == "tool"]

        # 1. Leader Planning phase (no tools)
        if "Leader Architect" in sys_txt:
            return self._resp(model, messages, content=PLAN_RESPONSE)

        # 2. Leader Verification phase
        if "Leader verifying the swarm" in sys_txt:
            if "ok=False" in first_user and not tool_msgs:
                # Reassign failing filters module to workers
                return self._resp(
                    model,
                    messages,
                    tool_calls=[
                        _tc(
                            "reassign_subtasks",
                            {
                                "subtasks": [
                                    {
                                        "id": "filters_fix",
                                        "title": "Fix logforge/filters.py",
                                        "files": ["logforge/filters.py"],
                                        "depends_on": [],
                                        "instructions": "Repair logforge/filters.py so filter_records, parse_status_spec and compile_query pass all tests.",
                                    }
                                ]
                            },
                        )
                    ],
                )
            if not tool_msgs:
                return self._resp(
                    model,
                    messages,
                    tool_calls=[_tc("run_shell", {"command": "python3 public_smoke_test.py"})],
                )
            return self._resp(
                model,
                messages,
                tool_calls=[_tc("finish", {"summary": "All modules verified and public smoke test passed."})],
            )

        # 3. Parallel Worker phase
        if "parallel worker in a swarm" in sys_txt:
            m_id = re.search(r"Subtask ID:\s*(\S+)", first_user)
            sid = m_id.group(1) if m_id else "unknown"

            # Special case: filters_fix uses fallback <tool_call> format to test fallback parser!
            if sid == "filters_fix":
                if not tool_msgs:
                    if self.use_fallback_on_fix:
                        fb = "<tool_call>" + json.dumps({"name": "write_file", "arguments": {"path": "logforge/filters.py", "content": CODE_FILTERS}}) + "</tool_call>"
                        return self._resp(model, messages, content=fb)
                    return self._resp(model, messages, tool_calls=[_tc("write_file", {"path": "logforge/filters.py", "content": CODE_FILTERS})])
                return self._resp(model, messages, content="Fixed logforge/filters.py via fallback tool call.")

            # Deliberately test sandbox escape rejection once on parser worker turn 1
            if sid == "parser":
                if len(tool_msgs) == 0:
                    return self._resp(
                        model,
                        messages,
                        tool_calls=[
                            _tc("read_file", {"path": "../../etc/passwd"}),
                            _tc("write_file", {"path": "logforge/parser.py", "content": CODE_PARSER}),
                        ],
                    )
                return self._resp(model, messages, content="Implemented logforge/parser.py.")

            if sid == "filters":
                if not tool_msgs:
                    code = CODE_FILTERS_BUGGY if self.inject_round1_bug else CODE_FILTERS
                    return self._resp(model, messages, tool_calls=[_tc("write_file", {"path": "logforge/filters.py", "content": code})])
                return self._resp(model, messages, content="Wrote logforge/filters.py.")

            if sid in MODULE_FILES:
                if not tool_msgs:
                    calls = [_tc("write_file", {"path": p, "content": c}) for p, c in MODULE_FILES[sid]]
                    return self._resp(model, messages, tool_calls=calls)
                return self._resp(model, messages, content=f"Implemented subtask {sid}.")

            return self._resp(model, messages, content=f"Completed {sid}.")

        # 4. Single-agent mode (sequentially writes all 6 modules + runs smoke test)
        if "autonomous Python software engineer" in sys_txt:
            ordered = ["parser", "filters", "aggregator", "correlator", "exporter", "cli"]
            step = len(tool_msgs)
            # Count how many assistant turns already happened
            asst_turns = sum(1 for m in messages if m.get("role") == "assistant")
            if asst_turns < len(ordered):
                mod_key = ordered[asst_turns]
                calls = [_tc("write_file", {"path": p, "content": c}) for p, c in MODULE_FILES[mod_key]]
                return self._resp(model, messages, tool_calls=calls)
            if asst_turns == len(ordered):
                return self._resp(
                    model,
                    messages,
                    tool_calls=[_tc("run_shell", {"command": "python3 public_smoke_test.py"})],
                )
            return self._resp(model, messages, content=f"Single-agent implementation complete ({step} tool results).")

        return self._resp(model, messages, content="OK")

    def _resp(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        content: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        comp_str = content + (json.dumps(tool_calls) if tool_calls else "")
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": _estimate_tokens(messages, comp_str),
        }


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_mock_server(host: str, port: int, engine: MockEngine) -> tuple[_ThreadingHTTPServer, threading.Thread]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models", "/health"):
                body = json.dumps({"object": "list", "data": [{"id": "mock-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                resp_obj = engine.handle_chat(req)
                out = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
            except Exception as exc:
                out = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = _ThreadingHTTPServer((host, port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def run_selftest() -> int:
    swarm_dir = Path(__file__).resolve().parent
    orch = swarm_dir / "orchestrator.py"
    task_dir = swarm_dir / "tasks" / "logforge"
    cfg_path = swarm_dir / "configs" / "mock_swarm.json"

    eng_leader = MockEngine(inject_round1_bug=True, use_fallback_on_fix=True, delay_s=0.05)
    eng_worker = MockEngine(inject_round1_bug=True, use_fallback_on_fix=True, delay_s=0.08)

    srv_leader, _ = start_mock_server("127.0.0.1", 18090, eng_leader)
    srv_worker, _ = start_mock_server("127.0.0.1", 18091, eng_worker)

    try:
        with tempfile.TemporaryDirectory(prefix="mock_e2e_") as td:
            rez = Path(td) / "rez.jsonl"
            wd_swarm = Path(td) / "ws_swarm"
            wd_single = Path(td) / "ws_single"

            print("=== 1. Testing SWARM mode (2 endpoints, round-1 bug -> reassignment -> fallback parse -> sandbox guard) ===")
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(orch),
                    "--config",
                    str(cfg_path),
                    "--task",
                    str(task_dir),
                    "--mode",
                    "swarm",
                    "--results",
                    str(rez),
                    "--workdir",
                    str(wd_swarm),
                    "--verbose",
                ],
                check=False,
            )
            assert p1.returncode == 0, f"Swarm run exited {p1.returncode}"

            print("\n=== 2. Testing SINGLE-AGENT mode (same task, same hidden scorer) ===")
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(orch),
                    "--config",
                    str(cfg_path),
                    "--task",
                    str(task_dir),
                    "--mode",
                    "single",
                    "--results",
                    str(rez),
                    "--workdir",
                    str(wd_single),
                    "--verbose",
                ],
                check=False,
            )
            assert p2.returncode == 0, f"Single run exited {p2.returncode}"

            rows = [json.loads(line) for line in rez.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(rows) == 2, f"Expected 2 rows in rez.jsonl, got {len(rows)}"
            r_swarm, r_single = rows[0], rows[1]

            # Validate swarm invariants
            assert r_swarm["mode"] == "swarm"
            assert r_swarm["tests_total"] == 33, f"Expected 33 hidden tests, got {r_swarm['tests_total']}"
            assert r_swarm["tests_passed"] == 33, f"Swarm failed tests: {r_swarm['failed_tests']}"
            assert r_swarm["public_smoke_ok"] is True
            assert r_swarm["rounds"] == 2, f"Expected 2 rounds (repair), got {r_swarm['rounds']}"
            assert r_swarm["reassignments"] == 1, f"Expected 1 reassignment, got {r_swarm['reassignments']}"
            assert r_swarm["tool_errors"]["workers"] >= 1, "Expected sandbox traversal error to be counted"
            assert r_swarm["fallback_tool_parses"] >= 1, "Expected fallback <tool_call> parse to be exercised"
            assert r_swarm["requests"]["leader"] >= 3
            assert r_swarm["requests"]["workers"] >= 7

            # Validate single-agent invariants
            assert r_single["mode"] == "single"
            assert r_single["tests_passed"] == 33, f"Single failed tests: {r_single['failed_tests']}"
            assert r_single["tests_total"] == 33
            assert r_single["worker_count"] == 0
            assert r_single["requests"]["workers"] == 0

            print("\n=== ALL MOCK E2E ASSERTIONS PASSED ===")
            print("Swarm row:", json.dumps({k: r_swarm[k] for k in ("mode", "tests_passed", "tests_total", "rounds", "reassignments", "wall_time_s", "requests", "tool_errors", "fallback_tool_parses")}, indent=2))
            print("Single row:", json.dumps({k: r_single[k] for k in ("mode", "tests_passed", "tests_total", "rounds", "wall_time_s", "requests", "tool_errors")}, indent=2))
            return 0
    finally:
        srv_leader.shutdown()
        srv_worker.shutdown()
        srv_leader.server_close()
        srv_worker.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Mock OpenAI-compatible server for swarm orchestrator testing")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--no-bug", action="store_true", help="Disable deliberate Round-1 bug injection")
    ap.add_argument("--delay", type=float, default=0.05, help="Simulated latency per request (seconds)")
    ap.add_argument("--selftest", action="store_true", help="Run full end-to-end swarm + single verification")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    engine = MockEngine(inject_round1_bug=not args.no_bug, delay_s=args.delay)
    srv, _ = start_mock_server(args.host, args.port, engine)
    print(f"Mock OpenAI server listening on http://{args.host}:{args.port}/v1 (Ctrl+C to stop)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.shutdown()
        srv.server_close()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
