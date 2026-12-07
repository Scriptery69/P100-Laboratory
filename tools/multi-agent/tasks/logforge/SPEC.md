<!-- Autor: Claude (English translation; the measured runs used the original Romanian spec) -->
# Task: `logforge` — CLI tool for log analysis and correlation

> Translation note: the runs reported in `docs/multi-agent.md` gave the agents the original Romanian version of this
> specification. This is a faithful English translation; the requirements are identical.

Implement the Python package `logforge` (Python 3.11+ standard library only, no external dependencies) in the current working directory.

The directory already contains:
- `logforge/models.py` — the shared data contract (`LogRecord`, `LEVEL_ORDER`, `normalize_level`). **Do not change the signature of the existing `LogRecord` fields**.
- `public_smoke_test.py` — a minimal smoke test you can run with `python3 public_smoke_test.py` to check imports and basic cases. Final grading runs an extended suite of hidden tests.

## Architecture — 5 independent modules + 1 CLI integration module

### 1. `logforge/parser.py`
Parses log lines in 3 formats into `LogRecord` objects (defined in `logforge.models`):
- **JSON Lines**: lines starting with `{`. Accepted aliases:
  - timestamp: `timestamp`, `ts`, `time`
  - level: `level`, `lvl`, `severity` (default `"INFO"`)
  - service: `service`, `svc`, `app` (default `"unknown"`)
  - message: `message`, `msg` (default `""`)
  - latency_ms: `latency_ms`, `duration_ms` (float or `None`)
  - status: `status`, `status_code` (int or `None`)
  - request_id: `request_id`, `req_id`, `trace_id` (str or `None`)
  - all other keys go into `extra: dict[str, Any]`
- **logfmt**: space-separated `key=value` pairs, with support for double quotes and escapes (`\"`, `\\`), e.g.:
  `ts=2026-01-15T10:00:00Z level=ERROR service=auth msg="login \"failed\" for user" status=401 latency_ms=42.5 req_id=r-1 env=prod`
  Same field aliases as JSON; the remaining keys go into `extra`.
- **HTTP access log (extended Apache/Nginx combined)**:
  `<ip> <ident> <user> [<DD/Mon/YYYY:HH:MM:SS +ZZZZ>] "<METHOD> <PATH> <PROTO>" <STATUS> <BYTES> [optional <LATENCY>ms]`
  Examples:
  `192.168.1.10 - - [15/Jan/2026:10:00:05 +0000] "POST /api/login HTTP/1.1" 500 1234 152.3ms`
  `10.0.0.1 - alice [15/Jan/2026:10:00:06 +0200] "GET /health HTTP/1.1" 200 12`
  Mapping rules:
  - `service = "http"`
  - `level`: `status >= 500` -> `"ERROR"`, `400 <= status < 500` -> `"WARN"`, otherwise `"INFO"`
  - `message`: `f"{method} {path} -> {status}"`
  - `status`: int, `latency_ms`: float (if the `ms` suffix is present) or `None`
  - `extra`: includes at least `{"ip": ip, "method": method, "path": path, "bytes": int(bytes_val)}` (if bytes is `-`, use `0`).

**Required functions in `logforge/parser.py`:**
- `parse_timestamp(value: str) -> datetime`: returns a timezone-aware `datetime` in **UTC**. Supports ISO-8601 (`Z`, `+HH:MM`, `-HH:MM`, no tz = assume UTC, fractional seconds) and the Apache format (`15/Jan/2026:10:00:05 +0000`). Raises `ValueError` for invalid values.
- `parse_line(line: str, line_no: int = 0) -> LogRecord | None`:
  - empty or whitespace-only lines -> `None`
  - malformed lines (match no valid format, or invalid timestamp) -> raise `ValueError`
  - normalizes `level` with `normalize_level` (`WARNING` -> `WARN`, `CRITICAL`/`CRIT` -> `FATAL`, case-insensitive; unknown -> `ValueError`).
  - sets `raw = line.rstrip("\r\n")` and `line_no = line_no`.
- `parse_lines(lines: Iterable[str]) -> tuple[list[LogRecord], list[dict[str, Any]]]`:
  - returns `(records, errors)` where each error is `{"line_no": int, "line": str, "error": str}`. Does not crash on malformed lines.
- `parse_file(path: str | Path) -> tuple[list[LogRecord], list[dict[str, Any]]]`:
  - reads UTF-8 text files **and** `.gz` files (detected by the `.gz` extension).

---

### 2. `logforge/filters.py`
Composable filtering and a boolean query engine over `Iterable[LogRecord]`.

**Required functions in `logforge/filters.py`:**
- `parse_status_spec(spec: str) -> Callable[[int | None], bool]`:
  - accepts comma-separated specs: exact code (`"500"`), class (`"5xx"`, `"4xx"`), range (`"400-499"`), combinations (`"404,5xx,420-429"`). If `status is None`, returns `False`. Invalid spec -> `ValueError`.
- `filter_records(records: Iterable[LogRecord], *, min_level: str | None = None, levels: Iterable[str] | None = None, since: str | datetime | None = None, until: str | datetime | None = None, services: Iterable[str] | None = None, message_regex: str | None = None, exclude_regex: str | None = None, ignore_case: bool = False, min_latency_ms: float | None = None, max_latency_ms: float | None = None, status_spec: str | None = None, request_id: str | None = None, query: str | None = None) -> list[LogRecord]`:
  - `min_level`: keep `LEVEL_ORDER[r.level] >= LEVEL_ORDER[normalize_level(min_level)]`.
  - `levels`: keep only the normalized levels in the list.
  - `since` / `until`: inclusive bounds in UTC (accept an ISO-8601 string or a `datetime`).
  - `services`: matched with `fnmatch.fnmatchcase` (e.g. `"api-*"` matches `"api-v1"`).
  - `message_regex` / `exclude_regex`: regex on `r.message` (with `re.IGNORECASE` if `ignore_case=True`).
  - `min_latency_ms` / `max_latency_ms`: inclusive bounds; records with `latency_ms is None` do not pass when the filter is set.
  - `status_spec`: uses `parse_status_spec`.
  - `request_id`: exact equality.
  - `query`: applies `compile_query(query)` if set.
- `compile_query(expr: str) -> Callable[[LogRecord], bool]`:
  - Parses boolean expressions with correct precedence: parentheses `(...)` > `NOT` > `AND` > `OR` (keywords `AND`, `OR`, `NOT` are case-insensitive).
  - Supported atomic predicates (`field op value`, where `value` is either a plain word without spaces or double-quoted `"..."`):
    - Fields: `level`, `service`, `msg` (alias `message`), `status`, `latency` (alias `latency_ms`), `request_id` (alias `req_id`), or `extra.<key>`.
    - Operators: `=`, `!=`, `>`, `>=`, `<`, `<=`, `~` (regex search on the string), `!~` (negated regex search).
    - For `level`, ordering comparisons (`>=`, `>`, `<=`, `<`) use `LEVEL_ORDER` (e.g. `level>=WARN` matches `WARN`, `ERROR`, `FATAL`), with normalization (`WARNING`->`WARN`).
    - For `status` and `latency`, numeric comparisons convert the value to `int`/`float`; if the field is `None`, the comparisons `=`, `>`, `>=`, `<`, `<=` return `False` and `!=` returns `True`.
  - Invalid syntax (unclosed parentheses, unknown operator, missing token, empty expression) -> raise `ValueError`.

---

### 3. `logforge/aggregator.py`
Statistics, time-window aggregation, anomaly detection and grouping of error messages.

**Required functions in `logforge/aggregator.py`:**
- `percentile(values: Sequence[float], p: float) -> float`:
  - `p` in `[0, 100]`. Empty list -> `ValueError`.
  - Uses standard linear interpolation (NumPy/Excel `method="linear"`):
    sort `xs`, `idx = (p / 100.0) * (len(xs) - 1)`, `lo = floor(idx)`, `hi = ceil(idx)`, `xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)`.
- `normalize_message(msg: str) -> str`:
  - Normalizes variable tokens in a deterministic order, to group similar errors:
    1. UUIDs (8-4-4-4-12 hex, case-insensitive) -> `<UUID>`
    2. IPv4 addresses (`d.d.d.d`) -> `<IP>`
    3. Hex numbers with a `0x` prefix (`0x[0-9a-fA-F]+`) -> `<HEX>`
    4. Standalone integers or decimals / in values (without breaking the already replaced `<UUID>`, `<IP>`, `<HEX>` tokens), e.g. `\b\d+(?:\.\d+)?\b` -> `<NUM>`
- `compute_latency_stats(records: Iterable[LogRecord]) -> dict[str, Any]`:
  - Computes statistics over all `r.latency_ms` that are not `None`.
  - If there is no latency at all: `{"count": 0, "min": None, "max": None, "mean": None, "p50": None, "p95": None, "p99": None}`.
  - Otherwise: `{"count": int, "min": float, "max": float, "mean": float, "p50": float, "p95": float, "p99": float}` (rounded to 3 decimals).
- `compute_summary(records: Sequence[LogRecord]) -> dict[str, Any]`:
  - Returns a dict with the keys:
    - `"total"`: int
    - `"by_level"`: dict level -> count (only the levels present, or all of them, but the values for the present ones must be exact)
    - `"by_service"`: dict service -> count
    - `"error_count"`: number of `ERROR` or `FATAL` records
    - `"error_rate"`: `round(error_count / total, 6)` if `total > 0` else `0.0`
    - `"unique_request_ids"`: int (number of distinct non-None `request_id`s)
    - `"time_range"`: `{"start": iso_utc_str, "end": iso_utc_str}` or `{"start": None, "end": None}` if the list is empty
    - `"latency"`: the result of `compute_latency_stats(records)`
    - `"latency_by_service"`: dict `service -> compute_latency_stats(service_records)`
- `time_buckets(records: Iterable[LogRecord], bucket_seconds: int = 60) -> list[dict[str, Any]]`:
  - `bucket_seconds <= 0` -> `ValueError`.
  - Aligns each timestamp to `epoch_bucket = (int(r.timestamp.timestamp()) // bucket_seconds) * bucket_seconds`.
  - Returns the list sorted ascending by `bucket_start` (ISO-8601 UTC string with `Z`), each element being:
    `{"bucket_start": str, "bucket_epoch": int, "count": int, "error_count": int, "avg_latency_ms": float | None}` (`avg_latency_ms` rounded to 3 decimals).
- `detect_anomalies(buckets: Sequence[dict[str, Any]], *, z_threshold: float = 2.0, min_errors: int = 3) -> list[dict[str, Any]]`:
  - Computes the mean and the standard deviation (population, `pstdev` = `sqrt(sum((x-m)**2)/N)`) of `error_count` over all buckets.
  - If `len(buckets) < 2` or `stdev == 0`: return `[]`.
  - A bucket is an anomaly if `error_count >= min_errors` and `z = (error_count - mean) / stdev >= z_threshold`.
  - Returns a list of dicts `{"bucket_start": str, "error_count": int, "mean": float, "stdev": float, "z_score": float}` (rounded to 3 decimals).
- `top_error_patterns(records: Iterable[LogRecord], top_n: int = 10) -> list[dict[str, Any]]`:
  - Takes only records whose `level` is in `{"ERROR", "FATAL"}`.
  - Groups by `normalize_message(r.message)`.
  - Sorts descending by `count`, then alphabetically by `pattern` (for determinism).
  - Returns at most `top_n` dicts: `{"pattern": str, "count": int, "services": sorted_unique_services_list, "sample": first_raw_message}`.

---

### 4. `logforge/correlator.py`
Correlation by `request_id`, error propagation across services, and burst detection.

**Required functions in `logforge/correlator.py`:**
- `build_traces(records: Iterable[LogRecord]) -> list[dict[str, Any]]`:
  - Ignores records without a `request_id`.
  - Groups by `request_id`; inside each trace, sorts records by `(timestamp, line_no)`.
  - For each trace builds a dict:
    - `"request_id"`: str
    - `"start_ts"`: ISO-8601 UTC (`Z`)
    - `"end_ts"`: ISO-8601 UTC (`Z`)
    - `"duration_ms"`: float rounded to 3 decimals = `(end - start).total_seconds() * 1000.0`; if there is a single record with `latency_ms` set, use `round(r.latency_ms, 3)` (otherwise `0.0`).
    - `"services"`: list of unique services in order of first appearance in the trace.
    - `"record_count"`: int
    - `"max_level"`: the most severe level in the trace (by `LEVEL_ORDER`).
    - `"has_error"`: bool (`max_level in {"ERROR", "FATAL"}`).
    - `"root_error_service"`: the service of the first `ERROR`/`FATAL` record in the trace, or `None`.
    - `"affected_services"`: list of unique services (in order of appearance, excluding `root_error_service`) that appear at or after the first error in the same trace (or `[]` if there is no error).
  - The final list of traces is sorted ascending by `(start_ts, request_id)`.
- `find_slow_traces(traces: Sequence[dict[str, Any]], threshold_ms: float) -> list[dict[str, Any]]`:
  - Returns the traces with `duration_ms >= threshold_ms`, sorted descending by `duration_ms`, then ascending by `request_id`.
- `find_failing_traces(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]`:
  - Returns the traces with `has_error == True`.
- `detect_bursts(records: Iterable[LogRecord], *, window_seconds: float = 10.0, min_count: int = 5, only_errors: bool = True) -> list[dict[str, Any]]`:
  - Uses `normalize_message` (from `logforge.aggregator` or an identical equivalent).
  - If `only_errors=True`, takes only `ERROR` and `FATAL`.
  - Groups by `(service, normalized_message)` and sorts chronologically.
  - Detects maximal sliding windows (no duplicate overlaps for the same group: after reporting a burst that starts at `i` and covers all elements up to `j` with `ts[j] - ts[i] <= window_seconds`, advance `i = j + 1`) that have at least `min_count` occurrences within `<= window_seconds`.
  - Returns a list sorted by `(start_ts, service, pattern)` of dicts:
    `{"service": str, "pattern": str, "count": int, "start_ts": str, "end_ts": str, "window_seconds": float}`.

---

### 5. `logforge/exporter.py`
Serialization and report generation in JSON, CSV, NDJSON and Markdown.

**Required functions in `logforge/exporter.py`:**
- `record_to_dict(record: LogRecord) -> dict[str, Any]`:
  - Converts a `LogRecord` into a JSON-serializable dict with the keys: `timestamp` (ISO-8601 UTC with `Z`), `level`, `service`, `message`, `latency_ms`, `status`, `request_id`, `extra`, `line_no`.
- `export_json(data: Any, output: str | Path | TextIO | None = None, *, pretty: bool = True) -> str`:
  - Serializes `data` (handling `LogRecord` and `datetime` automatically). Returns the JSON string and, if `output` is given (path or stream), writes it there.
- `export_csv(records: Iterable[LogRecord], output: str | Path | TextIO | None = None, *, columns: Sequence[str] | None = None) -> str`:
  - Default columns: `["timestamp", "level", "service", "message", "status", "latency_ms", "request_id"]`.
  - Unknown columns may be looked up in `record.extra` (e.g. `"ip"`). `None` values become `""`.
  - Uses `csv.writer` (RFC-4180, `\n` line terminator). Returns the CSV text and writes it to `output` if given.
- `export_ndjson(records: Iterable[LogRecord], output: str | Path | TextIO | None = None) -> str`:
  - One JSON object per line (using `record_to_dict`). Returns the string and writes it to `output` if given.
- `export_markdown(summary: dict[str, Any], *, anomalies: Sequence[dict[str, Any]] | None = None, top_errors: Sequence[dict[str, Any]] | None = None, slow_traces: Sequence[dict[str, Any]] | None = None, bursts: Sequence[dict[str, Any]] | None = None, output: str | Path | TextIO | None = None) -> str`:
  - Generates a readable Markdown report with the sections: `# LogForge Incident Report`, `## Summary` (total, error_count, error_rate, latency p50/p95/p99), `## Services` (Markdown table), `## Top Error Patterns`, `## Anomalies`, `## Slow Traces` (if data is given), `## Bursts` (if data is given). Returns the string and writes it to `output` if given.

---

### 6. `logforge/cli.py`, `logforge/__main__.py`, `logforge/__init__.py`
Integration and a CLI invoked as `python3 -m logforge <subcommand> [options] <files...>`.

**Subcommands:**
1. `filter <files...>` — filters the logs and exports them.
   - Common filtering options (available on all subcommands):
     `--min-level`, `--level` (repeatable), `--since`, `--until`, `--service` (repeatable), `--grep` (`message_regex`), `--exclude` (`exclude_regex`), `-i/--ignore-case`, `--min-latency`, `--max-latency`, `--status`, `--request-id`, `--query`.
   - Output options: `--format {json,ndjson,csv}` (default `ndjson`), `-o/--output FILE`.
   - `--fail-on-errors`: if at least one filtered record has level `ERROR`/`FATAL`, exit with code `3`.
2. `stats <files...>` — computes statistics, time buckets, anomalies, top errors.
   - Options: `--bucket-seconds INT` (default `60`), `--z-threshold FLOAT` (default `2.0`), `--min-errors INT` (default `3`), `--top-n INT` (default `10`), `--format {json,markdown}` (default `json`), `-o/--output FILE`, `--fail-on-errors` (code `3` if there are anomalies or `error_count > 0`).
   - In `json` format, the object contains the keys: `summary`, `buckets`, `anomalies`, `top_errors`, `parse_errors_count`.
3. `traces <files...>` — correlates requests.
   - Options: `--slow-ms FLOAT` (optional, filters to slow traces), `--only-failing` (flag), `--format {json}` (default `json`), `-o/--output FILE`, `--fail-on-errors` (code `3` if there are traces with `has_error=True`).
   - In `json` format, the object contains `traces` and `total_traces`.
4. `report <files...>` — full report (combines `stats`, slow/failing `traces` and `bursts`).
   - Options: `--bucket-seconds` (60), `--z-threshold` (2.0), `--min-errors` (3), `--top-n` (10), `--slow-ms` (500.0), `--burst-window` (10.0), `--burst-min` (5), `--format {markdown,json}` (default `markdown`), `-o/--output FILE`, `--fail-on-errors` (code `3` if there are anomalies, bursts or `error_count > 0`).

**Additional CLI requirements:**
- Supports `-` in the file list to read from `stdin`.
- Supports `.gz` files transparently (via `parse_file`).
- `main(argv: Sequence[str] | None = None) -> int` in `logforge/cli.py` returns the exit code:
  - `0`: success
  - `1`: missing file / I/O error
  - `2`: invalid arguments, invalid `--query`, invalid regex or invalid `--status`
  - `3`: triggered by `--fail-on-errors`
- `logforge/__main__.py` calls `raise SystemExit(main())`.
- `logforge/__init__.py` exports at least `LogRecord`, `parse_file`, `filter_records`, `compute_summary`, `build_traces`, `export_json`, `export_csv`, `export_markdown`.
