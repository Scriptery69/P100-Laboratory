"""Shared data contract for logforge.

Do not change existing field names or types on LogRecord.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

LEVEL_ORDER: dict[str, int] = {
    "DEBUG": 10,
    "INFO": 20,
    "WARN": 30,
    "ERROR": 40,
    "FATAL": 50,
}

_LEVEL_ALIASES: dict[str, str] = {
    "DEBUG": "DEBUG",
    "DBG": "DEBUG",
    "INFO": "INFO",
    "INF": "INFO",
    "WARN": "WARN",
    "WARNING": "WARN",
    "ERR": "ERROR",
    "ERROR": "ERROR",
    "FATAL": "FATAL",
    "CRIT": "FATAL",
    "CRITICAL": "FATAL",
}


def normalize_level(level: str) -> str:
    """Normalize a log level string to one of DEBUG, INFO, WARN, ERROR, FATAL."""
    if not isinstance(level, str) or not level.strip():
        raise ValueError(f"Invalid log level: {level!r}")
    key = level.strip().upper()
    if key not in _LEVEL_ALIASES:
        raise ValueError(f"Unknown log level: {level!r}")
    return _LEVEL_ALIASES[key]


@dataclass
class LogRecord:
    timestamp: datetime
    level: str
    service: str
    message: str
    latency_ms: float | None = None
    status: int | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    line_no: int = 0
