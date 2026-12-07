#!/usr/bin/env python3
# [Gemini] Written by Gemini (Antigravity CLI); [Claude] fixes for truncated replies and tool-less answers (2026-12-07).
"""Multi-agent (leader + workers swarm) & single-agent benchmark orchestrator.

Works with any local OpenAI-compatible HTTP endpoint (Strata/Scream, llama.cpp,
vLLM, Ollama, mock_server.py) using Python 3 stdlib (+ requests if installed).

Usage:
    python3 orchestrator.py --config configs/q4-swarm3.json --task tasks/logforge
    python3 orchestrator.py --config configs/single_model_4x.json --task tasks/logforge --mode single
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import requests as _requests
except ImportError:
    _requests = None


# ---------------------------------------------------------------------------
# Tool schemas (OpenAI function calling)
# ---------------------------------------------------------------------------

WORKER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line"},
                    "end_line": {"type": "integer", "description": "Optional 1-based end line (inclusive)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file inside the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command inside the workspace sandbox with timeout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout_s": {"type": "integer", "description": "Optional timeout in seconds (max 120)"},
                },
                "required": ["command"],
            },
        },
    },
]

LEADER_VERIFY_EXTRA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "reassign_subtasks",
            "description": "Re-assign failing or missing work to parallel workers for the next repair round.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subtasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "files": {"type": "array", "items": {"type": "string"}},
                                "depends_on": {"type": "array", "items": {"type": "string"}},
                                "instructions": {"type": "string"},
                            },
                            "required": ["id", "title", "instructions"],
                        },
                    }
                },
                "required": ["subtasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Declare the project complete after verifying files and tests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Short final verification summary"},
                },
                "required": ["summary"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Metrics collector (thread-safe)
# ---------------------------------------------------------------------------

@dataclass
class RoleMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    api_errors: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    fallback_tool_parses: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "requests": self.requests,
            "api_errors": self.api_errors,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "fallback_tool_parses": self.fallback_tool_parses,
        }


class MetricsTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.roles: dict[str, RoleMetrics] = {}
        self.tool_counts: dict[str, int] = {}
        self.trace: list[dict[str, Any]] = []

    def _get(self, role: str) -> RoleMetrics:
        if role not in self.roles:
            self.roles[role] = RoleMetrics()
        return self.roles[role]

    def record_llm(
        self,
        role: str,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        error: bool = False,
        fallback_parses: int = 0,
    ) -> None:
        with self._lock:
            m = self._get(role)
            m.requests += 1
            m.prompt_tokens += max(0, int(prompt_tokens or 0))
            m.completion_tokens += max(0, int(completion_tokens or 0))
            if error:
                m.api_errors += 1
            m.fallback_tool_parses += fallback_parses

    def record_tool(self, role: str, tool_name: str, *, ok: bool) -> None:
        with self._lock:
            m = self._get(role)
            m.tool_calls += 1
            if not ok:
                m.tool_errors += 1
            self.tool_counts[tool_name] = self.tool_counts.get(tool_name, 0) + 1

    def add_trace(self, event: dict[str, Any]) -> None:
        with self._lock:
            event["ts"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            self.trace.append(event)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            per_role = {k: v.to_dict() for k, v in sorted(self.roles.items())}
            leader = self.roles.get("leader", RoleMetrics()).to_dict()
            workers_agg = RoleMetrics()
            for name, rm in self.roles.items():
                if name.startswith("worker"):
                    workers_agg.prompt_tokens += rm.prompt_tokens
                    workers_agg.completion_tokens += rm.completion_tokens
                    workers_agg.requests += rm.requests
                    workers_agg.api_errors += rm.api_errors
                    workers_agg.tool_calls += rm.tool_calls
                    workers_agg.tool_errors += rm.tool_errors
                    workers_agg.fallback_tool_parses += rm.fallback_tool_parses
            total = RoleMetrics()
            for rm in self.roles.values():
                total.prompt_tokens += rm.prompt_tokens
                total.completion_tokens += rm.completion_tokens
                total.requests += rm.requests
                total.api_errors += rm.api_errors
                total.tool_calls += rm.tool_calls
                total.tool_errors += rm.tool_errors
                total.fallback_tool_parses += rm.fallback_tool_parses
            return {
                "leader": leader,
                "workers": workers_agg.to_dict(),
                "total": total.to_dict(),
                "by_role": per_role,
                "tool_counts": dict(sorted(self.tool_counts.items())),
            }


# ---------------------------------------------------------------------------
# Sandboxed workspace tools
# ---------------------------------------------------------------------------

class SandboxError(Exception):
    pass


class SandboxTools:
    """File and shell tools strictly confined to workspace_dir."""

    _FORBIDDEN_SHELL_PATTERNS = (
        r"\bhidden_tests\b",
        r"\btasks/",
        r"\.\./\.\./",
    )

    def __init__(self, workspace_dir: Path, shell_timeout_s: int = 30) -> None:
        self.root = workspace_dir.resolve()
        self.shell_timeout_s = shell_timeout_s
        self._fs_lock = threading.Lock()

    def _resolve_safe(self, rel_path: str) -> Path:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise SandboxError("Empty path")
        p = Path(rel_path)
        if p.is_absolute():
            candidate = p.resolve()
        else:
            candidate = (self.root / p).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise SandboxError(f"Path escapes sandbox: {rel_path!r}") from exc
        return candidate

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        target = self._resolve_safe(path)
        if not target.is_file():
            raise SandboxError(f"File not found: {path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        if start_line is not None or end_line is not None:
            s = max(1, int(start_line or 1)) - 1
            e = int(end_line) if end_line is not None else len(lines)
            lines = lines[s:e]
            numbered = [f"{s + idx + 1}: {ln}" for idx, ln in enumerate(lines)]
            out = "\n".join(numbered)
        else:
            out = text
        if len(out) > 24000:
            out = out[:24000] + "\n... [truncated]"
        return out

    def write_file(self, path: str, content: str) -> str:
        if not isinstance(content, str):
            raise SandboxError("content must be a string")
        target = self._resolve_safe(path)
        with self._fs_lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        rel = target.relative_to(self.root)
        return f"Wrote {len(content)} bytes to {rel}"

    def list_dir(self, path: str = ".") -> str:
        target = self._resolve_safe(path or ".")
        if not target.is_dir():
            raise SandboxError(f"Directory not found: {path}")
        entries: list[str] = []
        for item in sorted(target.rglob("*")):
            rel = item.relative_to(self.root)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            kind = "dir" if item.is_dir() else f"file ({item.stat().st_size}B)"
            entries.append(f"{rel} [{kind}]")
        return "\n".join(entries) if entries else "(empty directory)"

    def run_shell(self, command: str, timeout_s: int | None = None) -> str:
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("Empty command")
        for pat in self._FORBIDDEN_SHELL_PATTERNS:
            if re.search(pat, command):
                raise SandboxError(f"Command blocked by sandbox policy: matches {pat}")
        eff_timeout = min(max(1, int(timeout_s or self.shell_timeout_s)), 120)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                ["/bin/bash", "-lc", command],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                env=env,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"EXIT_CODE: -1\nERROR: Command timed out after {eff_timeout}s"
        stdout = (proc.stdout or "")[-10000:]
        stderr = (proc.stderr or "")[-6000:]
        return f"EXIT_CODE: {proc.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}".strip()

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        try:
            if name == "read_file":
                return True, self.read_file(
                    args["path"],
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                )
            if name == "write_file":
                return True, self.write_file(args["path"], args["content"])
            if name == "list_dir":
                return True, self.list_dir(args.get("path", "."))
            if name == "run_shell":
                return True, self.run_shell(args["command"], timeout_s=args.get("timeout_s"))
            return False, f"Unknown tool: {name}"
        except (SandboxError, KeyError, TypeError, ValueError, OSError) as exc:
            return False, f"TOOL_ERROR ({name}): {exc}"


# ---------------------------------------------------------------------------
# OpenAI-compatible client + fallback tool-call parser
# ---------------------------------------------------------------------------

@dataclass
class EndpointConfig:
    id: str
    base_url: str
    model: str
    api_key: str = "local"
    temperature: float = 0.0
    max_tokens: int = 4096
    extra_body: dict[str, Any] = field(default_factory=dict)


def parse_fallback_tool_calls(content: str, allowed_tools: set[str]) -> list[dict[str, Any]]:
    """Extract tool calls from assistant text when a local model does not emit native tool_calls.

    Supports:
    - <tool_call>{"name": "...", "arguments": {...}}</tool_call> (Qwen native format)
    - ```json ... ``` blocks containing {"name": ..., "arguments": ...} or {"tool": ..., "args": ...}
    - Bare JSON object(s) if the whole message is a tool call JSON
    """
    if not content:
        return []

    candidates: list[str] = []
    # 1. XML <tool_call>...</tool_call> blocks
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())

    # 2. Fenced JSON blocks
    if not candidates:
        for m in re.finditer(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", content, re.DOTALL | re.IGNORECASE):
            candidates.append(m.group(1).strip())

    # 3. Bare JSON if entire stripped text looks like JSON
    stripped = content.strip()
    if not candidates and ((stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]"))):
        candidates.append(stripped)

    parsed_calls: list[dict[str, Any]] = []
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("tool") or item.get("function")
            if isinstance(name, dict):
                args = name.get("arguments") or name.get("args") or {}
                name = name.get("name")
            else:
                args = item.get("arguments") if "arguments" in item else item.get("args", item.get("parameters", {}))
            if isinstance(name, str) and name in allowed_tools:
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                parsed_calls.append({
                    "id": f"fallback_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args) if isinstance(args, dict) else str(args),
                    },
                })
    return parsed_calls


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from LLM text (raw JSON or fenced code block)."""
    if not text:
        raise ValueError("Empty response")
    stripped = text.strip()
    # Try direct parse
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Try fenced json blocks
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Try outermost braces
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(text[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("No valid JSON object found in response")


class OpenAIClient:
    """Minimal thread-safe OpenAI Chat Completions client (requests or urllib)."""

    def __init__(self, endpoint: EndpointConfig, timeout_s: int = 600) -> None:
        self.ep = endpoint
        self.timeout_s = timeout_s
        self.url = endpoint.base_url.rstrip("/") + "/chat/completions"
        self._supports_tools = True
        self._lock = threading.Lock()
        self._session = _requests.Session() if _requests is not None else None

    def _post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.ep.api_key or 'local'}",
        }
        if self._session is not None:
            resp = self._session.post(self.url, json=payload, headers=headers, timeout=self.timeout_s)
            try:
                return resp.status_code, resp.json()
            except ValueError:
                return resp.status_code, resp.text
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(body)
            except ValueError:
                return exc.code, body

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        metrics: MetricsTracker,
        role: str,
        retries: int = 2,
    ) -> tuple[dict[str, Any], int]:
        """Return (assistant_message_dict, fallback_parse_count)."""
        payload: dict[str, Any] = {
            "model": self.ep.model,
            "messages": messages,
            "temperature": self.ep.temperature,
            "max_tokens": self.ep.max_tokens,
        }
        if self.ep.extra_body:
            payload.update(self.ep.extra_body)

        use_tools = bool(tools) and self._supports_tools
        if use_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        last_err = ""
        for attempt in range(retries + 1):
            try:
                status, body = self._post(payload)
            except Exception as exc:
                last_err = str(exc)
                metrics.record_llm(role, 0, 0, error=True)
                if attempt < retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
                    continue
                raise RuntimeError(f"HTTP error calling {self.url}: {last_err}") from exc

            # Fallback if endpoint rejects `tools` parameter (HTTP 400/422)
            if status in (400, 422) and use_tools and "tools" in payload:
                with self._lock:
                    self._supports_tools = False
                use_tools = False
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                continue

            if status >= 400 or not isinstance(body, dict):
                last_err = f"HTTP {status}: {str(body)[:400]}"
                metrics.record_llm(role, 0, 0, error=True)
                if status in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                raise RuntimeError(f"LLM API failed ({self.url}): {last_err}")

            usage = body.get("usage") or {}
            choices = body.get("choices") or []
            if not choices:
                metrics.record_llm(role, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), error=True)
                raise RuntimeError(f"Empty choices from {self.url}")

            msg = dict(choices[0].get("message") or {})
            msg["_finish"] = choices[0].get("finish_reason")  # [Claude] 2026-12-07: used to resume truncated replies
            fallback_count = 0
            if tools and not msg.get("tool_calls"):
                allowed = {t["function"]["name"] for t in tools}
                fb = parse_fallback_tool_calls(msg.get("content") or "", allowed)
                if fb:
                    msg["tool_calls"] = fb
                    fallback_count = len(fb)

            metrics.record_llm(
                role,
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
                fallback_parses=fallback_count,
            )
            return msg, fallback_count

        raise RuntimeError(f"Exhausted retries for {self.url}: {last_err}")


# ---------------------------------------------------------------------------
# Generic tool-calling agent loop
# ---------------------------------------------------------------------------

def _decode_tool_args(raw_args: Any) -> tuple[bool, dict[str, Any] | str]:
    if isinstance(raw_args, dict):
        return True, raw_args
    if raw_args is None or raw_args == "":
        return True, {}
    if isinstance(raw_args, str):
        try:
            obj = json.loads(raw_args)
            if isinstance(obj, dict):
                return True, obj
            return False, f"Tool arguments JSON must be an object, got {type(obj).__name__}"
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON in tool arguments: {exc}"
    return False, f"Unsupported tool arguments type: {type(raw_args).__name__}"


def run_agent_loop(
    *,
    client: OpenAIClient,
    role: str,
    system_prompt: str,
    user_prompt: str,
    sandbox: SandboxTools,
    tools: list[dict[str, Any]],
    metrics: MetricsTracker,
    max_turns: int,
    extra_tool_handler: Any = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run a multi-turn tool-calling agent until completion or max_turns."""
    fallback_hint = (
        "\n\nTool usage protocol: prefer native tool calls. If native tool calls are unavailable, "
        'emit <tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>.'
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt + fallback_hint},
        {"role": "user", "content": user_prompt},
    ]
    special_result: dict[str, Any] | None = None
    final_text = ""

    for turn in range(1, max_turns + 1):
        msg, fb_count = client.chat(messages, tools=tools, metrics=metrics, role=role)
        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""

        finish = msg.pop("_finish", None)  # [Claude] 2026-12-07
        # Store clean assistant message in history
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        metrics.add_trace({
            "role": role,
            "turn": turn,
            "tool_calls": [tc.get("function", {}).get("name") for tc in tool_calls],
            "fallback_parses": fb_count,
            "content_preview": content[:200],
        })

        if verbose:
            names = [tc.get("function", {}).get("name") for tc in tool_calls]
            print(f"[{role}] turn {turn}/{max_turns} tools={names}", flush=True)

        if not tool_calls:
            # [Claude] 2026-12-07: a reply cut by max_tokens does not mean "done": ask to continue in smaller pieces
            if finish == "length" and turn < max_turns:
                messages.append({"role": "user", "content": "Your last reply was cut off by the output limit and no tool call was received. "
                                 "Continue with tool calls, writing large files in several smaller write_file calls (or one module at a time)."})
                continue
            # [Claude] 2026-12-07: some models (Flash) answer with prose instead of tool calls before finishing; up to 2 nudges
            nudges = sum(1 for m_ in messages if m_.get("role") == "user" and str(m_.get("content", "")).startswith("[orchestrator]"))
            if nudges < 2 and turn < max_turns and "DONE" not in content:
                if verbose:
                    print(f"[{role}] no tool calls (finish={finish}): {content[:300]!r}", flush=True)
                messages.append({"role": "user", "content": "[orchestrator] No tool call received. If your work is fully complete "
                                 "(files written and the smoke test passes), reply with the single word DONE. Otherwise continue now using tool calls."})
                continue
            final_text = content
            break

        stop_loop = False
        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "")
            ok_args, parsed_args = _decode_tool_args(fn.get("arguments"))

            if not ok_args:
                metrics.record_tool(role, tool_name or "invalid", ok=False)
                result_text = f"TOOL_ERROR: {parsed_args}"
            elif extra_tool_handler is not None and tool_name in extra_tool_handler:
                ok_exec, result_text, stop_flag, payload = extra_tool_handler[tool_name](parsed_args)
                metrics.record_tool(role, tool_name, ok=ok_exec)
                if stop_flag:
                    special_result = {"tool": tool_name, "payload": payload}
                    stop_loop = True
            else:
                ok_exec, result_text = sandbox.execute(tool_name, parsed_args)  # type: ignore[arg-type]
                metrics.record_tool(role, tool_name, ok=ok_exec)

            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": tool_name,
                "content": result_text,
            })

        if stop_loop:
            break

    return {
        "final_text": final_text,
        "special": special_result,
        "turns": min(turn, max_turns) if max_turns > 0 else 0,
    }


# ---------------------------------------------------------------------------
# Dependency wave scheduler
# ---------------------------------------------------------------------------

def build_waves(subtasks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Topological wave grouping of subtasks by depends_on; breaks cycles gracefully."""
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for idx, st in enumerate(subtasks):
        sid = str(st.get("id") or f"task_{idx+1}")
        st = dict(st)
        st["id"] = sid
        st["depends_on"] = [str(d) for d in (st.get("depends_on") or []) if d]
        by_id[sid] = st
        order.append(sid)

    remaining = list(order)
    done: set[str] = set()
    waves: list[list[dict[str, Any]]] = []
    while remaining:
        ready = [sid for sid in remaining if all(d in done or d not in by_id for d in by_id[sid]["depends_on"])]
        if not ready:
            # Break cycle by releasing the first remaining subtask
            ready = [remaining[0]]
        waves.append([by_id[sid] for sid in ready])
        for sid in ready:
            done.add(sid)
            remaining.remove(sid)
    return waves


# ---------------------------------------------------------------------------
# Hidden & public test runner (pytest first, built-in fallback if no pytest)
# ---------------------------------------------------------------------------

def _run_builtin_test_suite(tests_dir: Path, workspace_dir: Path) -> dict[str, Any]:
    """Run pytest-style test_*.py files in a clean subprocess without requiring pytest."""
    runner_code = r"""
import importlib.util, inspect, json, sys, traceback
from pathlib import Path

tests_dir = Path(sys.argv[1])
passed = 0
failed = 0
failed_tests = []
logs = []

for test_file in sorted(tests_dir.glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(test_file.stem, test_file)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        failed += 1
        failed_tests.append(f"{test_file.name}::<import>")
        logs.append(f"IMPORT ERROR {test_file.name}:\n{traceback.format_exc()}")
        continue
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if not name.startswith("test_"):
            continue
        fq = f"{test_file.name}::{name}"
        try:
            fn()
            passed += 1
        except Exception:
            failed += 1
            failed_tests.append(fq)
            logs.append(f"FAIL {fq}:\n{traceback.format_exc()}")

print(json.dumps({
    "runner": "builtin",
    "passed": passed,
    "failed": failed,
    "total": passed + failed,
    "failed_tests": failed_tests,
    "output": "\n".join(logs)[-8000:],
}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(workspace_dir.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", runner_code, str(tests_dir.resolve())],
        cwd=str(workspace_dir.resolve()),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "runner": "builtin",
            "passed": 0,
            "failed": 1,
            "total": 1,
            "failed_tests": ["<runner_crash>"],
            "output": (proc.stdout + "\n" + proc.stderr)[-4000:],
        }
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_hidden_tests(hidden_tests_dir: Path, workspace_dir: Path) -> dict[str, Any]:
    """Score the workspace against hidden pytest tests (never exposed to the agent)."""
    with tempfile.TemporaryDirectory(prefix="logforge_score_") as td:
        copied_tests = Path(td) / "tests"
        shutil.copytree(hidden_tests_dir, copied_tests)

        pytest_cmd = None
        if shutil.which("pytest"):
            pytest_cmd = ["pytest"]
        else:
            probe = subprocess.run(
                [sys.executable, "-m", "pytest", "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0:
                pytest_cmd = [sys.executable, "-m", "pytest"]

        if pytest_cmd is not None:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(workspace_dir.resolve())
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [*pytest_cmd, "-q", "--tb=short", str(copied_tests)],
                cwd=str(workspace_dir.resolve()),
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
                check=False,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            m_pass = re.search(r"(\d+)\s+passed", out)
            m_fail = re.search(r"(\d+)\s+failed", out)
            m_err = re.search(r"(\d+)\s+error", out)
            passed = int(m_pass.group(1)) if m_pass else 0
            failed = (int(m_fail.group(1)) if m_fail else 0) + (int(m_err.group(1)) if m_err else 0)
            failed_names = re.findall(r"^FAILED\s+(\S+)", out, re.MULTILINE)
            total = passed + failed
            if total == 0 and proc.returncode != 0:
                failed = 1
                total = 1
                failed_names = ["<pytest_collection_error>"]
            return {
                "runner": "pytest",
                "passed": passed,
                "failed": failed,
                "total": total,
                "failed_tests": failed_names,
                "output": out[-8000:],
            }

        return _run_builtin_test_suite(copied_tests, workspace_dir)


def run_public_check(public_cmd: str | None, workspace_dir: Path) -> tuple[bool, str]:
    """Run syntax check + optional public smoke test."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(workspace_dir.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py_files = [str(p.relative_to(workspace_dir)) for p in sorted(workspace_dir.rglob("*.py"))]
    syntax_errors: list[str] = []
    for rel in py_files:
        p = subprocess.run(
            [sys.executable, "-m", "py_compile", rel],
            cwd=str(workspace_dir),
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if p.returncode != 0:
            syntax_errors.append(f"{rel}: {p.stderr.strip()}")
    if syntax_errors:
        return False, "SYNTAX ERRORS:\n" + "\n".join(syntax_errors)
    if not public_cmd:
        return True, "py_compile OK (no public smoke test configured)"
    proc = subprocess.run(
        ["/bin/bash", "-lc", public_cmd],
        cwd=str(workspace_dir),
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        check=False,
    )
    ok = proc.returncode == 0
    out = f"PUBLIC TEST EXIT={proc.returncode}\nSTDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
    return ok, out.strip()


# ---------------------------------------------------------------------------
# Swarm & Single-Agent execution
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    leader_raw = cfg["leader"]
    leader = EndpointConfig(
        id="leader",
        base_url=leader_raw["base_url"],
        model=leader_raw["model"],
        api_key=leader_raw.get("api_key", "local"),
        temperature=float(leader_raw.get("temperature", 0.0)),
        max_tokens=int(leader_raw.get("max_tokens", 4096)),
        extra_body=dict(leader_raw.get("extra_body") or {}),
    )
    workers_raw = cfg.get("workers", [])
    workers: list[EndpointConfig] = []
    if isinstance(workers_raw, dict):
        count = int(workers_raw.get("count", 1))
        for i in range(1, count + 1):
            workers.append(
                EndpointConfig(
                    id=f"worker_{i}",
                    base_url=workers_raw["base_url"],
                    model=workers_raw["model"],
                    api_key=workers_raw.get("api_key", "local"),
                    temperature=float(workers_raw.get("temperature", 0.0)),
                    max_tokens=int(workers_raw.get("max_tokens", 4096)),
                    extra_body=dict(workers_raw.get("extra_body") or {}),
                )
            )
    elif isinstance(workers_raw, list):
        for i, w in enumerate(workers_raw, start=1):
            wid = str(w.get("id") or f"worker_{i}")
            if not wid.startswith("worker"):
                wid = f"worker_{wid}"
            workers.append(
                EndpointConfig(
                    id=wid,
                    base_url=w["base_url"],
                    model=w["model"],
                    api_key=w.get("api_key", "local"),
                    temperature=float(w.get("temperature", 0.0)),
                    max_tokens=int(w.get("max_tokens", 4096)),
                    extra_body=dict(w.get("extra_body") or {}),
                )
            )
    cfg["_leader_ep"] = leader
    cfg["_worker_eps"] = workers
    return cfg


def run_swarm(
    *,
    cfg: dict[str, Any],
    spec_text: str,
    public_test_cmd: str | None,
    sandbox: SandboxTools,
    metrics: MetricsTracker,
    verbose: bool,
) -> dict[str, Any]:
    timeout_s = int(cfg.get("request_timeout_s", 600))
    max_rounds = int(cfg.get("max_rounds", 3))
    worker_max_turns = int(cfg.get("worker_max_turns", 20))
    leader_max_turns = int(cfg.get("leader_max_turns", 20))

    leader_client = OpenAIClient(cfg["_leader_ep"], timeout_s=timeout_s)
    worker_eps: list[EndpointConfig] = cfg["_worker_eps"]
    if not worker_eps:
        raise ValueError("Swarm mode requires at least 1 worker in config")
    worker_clients = [OpenAIClient(ep, timeout_s=timeout_s) for ep in worker_eps]

    # --- Phase 1: Leader Planning / Decomposition ---
    t_plan_0 = time.monotonic()
    ws_listing = sandbox.list_dir(".")
    starter_models = ""
    if (sandbox.root / "logforge" / "models.py").is_file():
        starter_models = sandbox.read_file("logforge/models.py")

    plan_system = (
        "You are the Leader Architect of a multi-agent software engineering swarm. "
        "Your job is to decompose the project specification into clean, independent subtasks "
        "that parallel workers can implement simultaneously without file collisions. "
        "Independent modules MUST have `depends_on: []` so they run in Wave 1 in parallel; "
        "integration/CLI modules that import them MUST list those IDs in `depends_on` so they run in Wave 2. "
        "Respond ONLY with a valid JSON object matching:\n"
        '{"subtasks": [{"id": "short_id", "title": "...", "files": ["path/to/file.py"], '
        '"depends_on": [], "instructions": "Detailed self-contained requirements and exact signatures"}]}'
    )
    plan_user = (
        f"Current workspace files:\n{ws_listing}\n\n"
        + (f"Starter `logforge/models.py`:\n```python\n{starter_models}\n```\n\n" if starter_models else "")
        + f"Full specification:\n{spec_text}\n\n"
        f"Available parallel workers: {len(worker_clients)}. "
        "Produce the JSON decomposition plan now."
    )

    plan_msgs = [
        {"role": "system", "content": plan_system},
        {"role": "user", "content": plan_user},
    ]
    subtasks: list[dict[str, Any]] = []
    for attempt in range(2):
        msg, _ = leader_client.chat(plan_msgs, tools=None, metrics=metrics, role="leader")
        raw_plan = msg.get("content") or ""
        try:
            plan_obj = extract_json_object(raw_plan)
            if isinstance(plan_obj.get("subtasks"), list) and plan_obj["subtasks"]:
                subtasks = plan_obj["subtasks"]
                break
        except Exception as exc:
            if attempt == 0:
                plan_msgs.append({"role": "assistant", "content": raw_plan})
                plan_msgs.append({"role": "user", "content": f"Invalid JSON ({exc}). Return ONLY valid JSON with key 'subtasks'."})
    if not subtasks:
        raise RuntimeError("Leader failed to produce a valid JSON subtask plan")
    plan_time_s = time.monotonic() - t_plan_0
    metrics.add_trace({"role": "leader", "phase": "plan", "subtask_count": len(subtasks), "ids": [s.get("id") for s in subtasks]})
    if verbose:
        print(f"[leader] planned {len(subtasks)} subtasks in {plan_time_s:.1f}s", flush=True)

    def dispatch_subtasks(tasks_to_run: list[dict[str, Any]], round_idx: int) -> list[dict[str, Any]]:
        waves = build_waves(tasks_to_run)
        results: list[dict[str, Any]] = []
        rr_counter = 0
        for wave_idx, wave in enumerate(waves, start=1):
            if verbose:
                print(f"[swarm] round {round_idx} wave {wave_idx}: {[s['id'] for s in wave]}", flush=True)

            def _run_one(subtask: dict[str, Any], worker_idx: int) -> dict[str, Any]:
                w_client = worker_clients[worker_idx % len(worker_clients)]
                w_role = w_client.ep.id
                ws_now = sandbox.list_dir(".")
                w_sys = (
                    "You are an expert Python software engineer working as a parallel worker in a swarm. "
                    "Implement ONLY the files assigned to your subtask cleanly, completely, and strictly "
                    "matching the specification and exact function signatures. "
                    "Use `write_file` to create your code and `run_shell` to run quick self-checks (e.g. py_compile / python3 -c ...). "
                    "Do NOT touch unrelated modules owned by other workers. When done, give a concise summary."
                )
                files_str = ", ".join(subtask.get("files") or []) or "(see instructions)"
                w_user = (
                    f"Subtask ID: {subtask['id']}\n"
                    f"Title: {subtask.get('title', subtask['id'])}\n"
                    f"Owned files: {files_str}\n\n"
                    f"Workspace files currently present:\n{ws_now}\n\n"
                    f"Instructions from Leader:\n{subtask['instructions']}\n\n"
                    f"Reference specification (implement your assigned part strictly):\n{spec_text}"
                )
                t0 = time.monotonic()
                try:
                    res = run_agent_loop(
                        client=w_client,
                        role=w_role,
                        system_prompt=w_sys,
                        user_prompt=w_user,
                        sandbox=sandbox,
                        tools=WORKER_TOOLS,
                        metrics=metrics,
                        max_turns=worker_max_turns,
                        verbose=verbose,
                    )
                    return {
                        "id": subtask["id"],
                        "worker": w_role,
                        "status": "ok",
                        "turns": res["turns"],
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "summary": (res["final_text"] or "")[:1200],
                    }
                except Exception as exc:
                    return {
                        "id": subtask["id"],
                        "worker": w_role,
                        "status": "error",
                        "error": str(exc),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }

            max_par = min(len(worker_clients), len(wave))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_par) as pool:
                futs = []
                for st in wave:
                    futs.append(pool.submit(_run_one, st, rr_counter))
                    rr_counter += 1
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
        return results

    # --- Phase 2: Parallel Work + Leader Verification & Reassignment Rounds ---
    work_time_s = 0.0
    verify_time_s = 0.0
    rounds_run = 0
    reassignments = 0
    pending_tasks = subtasks

    for round_idx in range(1, max_rounds + 1):
        rounds_run = round_idx
        t_w0 = time.monotonic()
        worker_reports = dispatch_subtasks(pending_tasks, round_idx)
        work_time_s += time.monotonic() - t_w0

        # Leader verifies workspace & public tests
        t_v0 = time.monotonic()
        pub_ok, pub_out = run_public_check(public_test_cmd, sandbox.root)
        ws_after = sandbox.list_dir(".")

        def _handle_reassign(args: dict[str, Any]):
            sts = args.get("subtasks")
            if not isinstance(sts, list) or not sts:
                return False, "reassign_subtasks requires a non-empty 'subtasks' list", False, None
            return True, f"Accepted {len(sts)} subtasks for repair round", True, sts

        def _handle_finish(args: dict[str, Any]):
            return True, "Swarm marked complete", True, args.get("summary", "")

        leader_verify_sys = (
            "You are the Leader verifying the swarm's output. "
            "Inspect files if needed, run verification commands via `run_shell`, and check all requirements from SPEC.md. "
            "If modules are missing, failing tests, or have spec bugs:\n"
            "- For multi-module or substantial fixes, call `reassign_subtasks` to delegate fixes to workers in parallel.\n"
            "- For tiny glue fixes you may use `write_file` directly.\n"
            "Once everything passes and matches SPEC.md, call `finish(summary=...)`."
        )
        leader_verify_user = (
            f"Round {round_idx}/{max_rounds} completed.\n\n"
            f"Worker reports:\n{json.dumps(worker_reports, indent=2)}\n\n"
            f"Current workspace files:\n{ws_after}\n\n"
            f"Automated syntax & public smoke check (ok={pub_ok}):\n{pub_out}\n\n"
            f"Verify completeness against SPEC.md. "
            + ("This is the FINAL round; fix any remaining issues directly and call `finish`."
               if round_idx == max_rounds
               else "Either call `reassign_subtasks` for failing modules or `finish` when ready.")
        )

        verify_res = run_agent_loop(
            client=leader_client,
            role="leader",
            system_prompt=leader_verify_sys,
            user_prompt=leader_verify_user,
            sandbox=sandbox,
            tools=WORKER_TOOLS + LEADER_VERIFY_EXTRA_TOOLS,
            metrics=metrics,
            max_turns=leader_max_turns,
            extra_tool_handler={"reassign_subtasks": _handle_reassign, "finish": _handle_finish},
            verbose=verbose,
        )
        verify_time_s += time.monotonic() - t_v0

        special = verify_res.get("special")
        if special and special["tool"] == "reassign_subtasks" and round_idx < max_rounds:
            pending_tasks = special["payload"]
            reassignments += len(pending_tasks)
            metrics.add_trace({"role": "leader", "phase": "reassign", "round": round_idx, "count": len(pending_tasks)})
            continue
        break

    return {
        "plan_time_s": round(plan_time_s, 3),
        "work_time_s": round(work_time_s, 3),
        "verify_time_s": round(verify_time_s, 3),
        "rounds": rounds_run,
        "reassignments": reassignments,
    }


def run_single(
    *,
    cfg: dict[str, Any],
    spec_text: str,
    public_test_cmd: str | None,
    sandbox: SandboxTools,
    metrics: MetricsTracker,
    verbose: bool,
) -> dict[str, Any]:
    timeout_s = int(cfg.get("request_timeout_s", 600))
    max_turns = int(cfg.get("single_max_turns", 60))
    ep = cfg["_leader_ep"]
    client = OpenAIClient(ep, timeout_s=timeout_s)

    ws_listing = sandbox.list_dir(".")
    sys_prompt = (
        "You are an autonomous Python software engineer. Implement the full project described in SPEC.md "
        "inside the current workspace using the provided tools (`read_file`, `write_file`, `list_dir`, `run_shell`). "
        "Before finishing, verify syntax, run the public smoke test, and write thorough checks for all edge cases."
    )
    user_prompt = (
        f"Current workspace files:\n{ws_listing}\n\n"
        f"Public smoke test command: {public_test_cmd or 'none'}\n\n"
        f"Specification:\n{spec_text}\n\n"
        "Implement all required modules and verify them before giving your final summary."
    )
    t0 = time.monotonic()
    run_agent_loop(
        client=client,
        role="leader",
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        sandbox=sandbox,
        tools=WORKER_TOOLS,
        metrics=metrics,
        max_turns=max_turns,
        verbose=verbose,
    )
    elapsed = time.monotonic() - t0
    return {
        "plan_time_s": 0.0,
        "work_time_s": round(elapsed, 3),
        "verify_time_s": 0.0,
        "rounds": 1,
        "reassignments": 0,
    }


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-agent swarm / single-agent benchmark orchestrator")
    ap.add_argument("--config", required=True, help="Path to JSON configuration file")
    ap.add_argument("--task", required=True, help="Path to task directory containing task.json")
    ap.add_argument("--mode", choices=["swarm", "single"], default=None, help="Override config mode")
    ap.add_argument("--results", default="rez.jsonl", help="Output JSONL metrics file (default: rez.jsonl)")
    ap.add_argument("--workdir", default=None, help="Optional fixed workspace directory (default: runs/<run_id>)")
    ap.add_argument("--verbose", action="store_true", help="Print turn-by-turn progress")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    task_dir = Path(args.task).resolve()
    task_meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    cfg = load_config(cfg_path)

    mode = args.mode or cfg.get("mode", "swarm")
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{mode}_{uuid.uuid4().hex[:6]}"

    if args.workdir:
        workspace_dir = Path(args.workdir).resolve()
        if workspace_dir.exists():
            shutil.rmtree(workspace_dir)
        workspace_dir.mkdir(parents=True, exist_ok=True)
    else:
        workspace_dir = (Path.cwd() / "runs" / run_id).resolve()
        workspace_dir.mkdir(parents=True, exist_ok=True)

    starter_dir = task_dir / task_meta.get("starter_dir", "starter")
    if starter_dir.is_dir():
        shutil.copytree(starter_dir, workspace_dir, dirs_exist_ok=True)

    spec_text = (task_dir / task_meta["spec"]).read_text(encoding="utf-8")
    public_cmd = task_meta.get("public_test_cmd")
    hidden_dir = task_dir / task_meta["hidden_tests_dir"]

    sandbox = SandboxTools(workspace_dir, shell_timeout_s=int(cfg.get("shell_timeout_s", 30)))
    metrics = MetricsTracker()

    t_start = time.monotonic()
    run_error: str | None = None
    phase_info: dict[str, Any] = {"plan_time_s": 0.0, "work_time_s": 0.0, "verify_time_s": 0.0, "rounds": 0, "reassignments": 0}
    try:
        if mode == "swarm":
            phase_info = run_swarm(
                cfg=cfg,
                spec_text=spec_text,
                public_test_cmd=public_cmd,
                sandbox=sandbox,
                metrics=metrics,
                verbose=args.verbose,
            )
        else:
            phase_info = run_single(
                cfg=cfg,
                spec_text=spec_text,
                public_test_cmd=public_cmd,
                sandbox=sandbox,
                metrics=metrics,
                verbose=args.verbose,
            )
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        if args.verbose:
            traceback.print_exc()

    # Score against hidden tests (never visible during agent run)
    t_score_0 = time.monotonic()
    pub_ok, _ = run_public_check(public_cmd, workspace_dir)
    score = run_hidden_tests(hidden_dir, workspace_dir)
    score_time_s = round(time.monotonic() - t_score_0, 3)
    wall_time_s = round(time.monotonic() - t_start, 3)

    m_summary = metrics.summary()
    result_row = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "config_name": cfg.get("name", cfg_path.stem),
        "mode": mode,
        "task": task_meta.get("name", task_dir.name),
        "leader_model": cfg["_leader_ep"].model,
        "worker_models": [w.model for w in cfg["_worker_eps"]] if mode == "swarm" else [],
        "worker_count": len(cfg["_worker_eps"]) if mode == "swarm" else 0,
        "wall_time_s": wall_time_s,
        "score_time_s": score_time_s,
        **phase_info,
        "public_smoke_ok": pub_ok,
        "tests_passed": score["passed"],
        "tests_total": score["total"],
        "tests_failed": score["failed"],
        "pass_rate": round(score["passed"] / score["total"], 4) if score["total"] else 0.0,
        "test_runner": score["runner"],
        "failed_tests": score["failed_tests"],
        "tokens": {
            "leader": {
                "prompt": m_summary["leader"]["prompt_tokens"],
                "completion": m_summary["leader"]["completion_tokens"],
                "total": m_summary["leader"]["total_tokens"],
            },
            "workers": {
                "prompt": m_summary["workers"]["prompt_tokens"],
                "completion": m_summary["workers"]["completion_tokens"],
                "total": m_summary["workers"]["total_tokens"],
            },
            "total": {
                "prompt": m_summary["total"]["prompt_tokens"],
                "completion": m_summary["total"]["completion_tokens"],
                "total": m_summary["total"]["total_tokens"],
            },
        },
        "requests": {
            "leader": m_summary["leader"]["requests"],
            "workers": m_summary["workers"]["requests"],
            "total": m_summary["total"]["requests"],
        },
        "tool_calls": m_summary["total"]["tool_calls"],
        "tool_errors": {
            "leader": m_summary["leader"]["tool_errors"],
            "workers": m_summary["workers"]["tool_errors"],
            "total": m_summary["total"]["tool_errors"],
        },
        "fallback_tool_parses": m_summary["total"]["fallback_tool_parses"],
        "by_role": m_summary["by_role"],
        "tool_counts": m_summary["tool_counts"],
        "run_error": run_error,
        "workspace_dir": str(workspace_dir),
    }

    # Save trace alongside workspace & append summary row to rez.jsonl
    (workspace_dir / ".orchestrator_trace.json").write_text(
        json.dumps({"result": result_row, "score_output": score.get("output", ""), "trace": metrics.trace}, indent=2),
        encoding="utf-8",
    )
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(result_row, ensure_ascii=False) + "\n")

    print(
        f"RUN {run_id} | mode={mode} | tests={score['passed']}/{score['total']} ({score['runner']}) | "
        f"wall={wall_time_s}s | reqs={m_summary['total']['requests']} | "
        f"tok_in={m_summary['total']['prompt_tokens']} tok_out={m_summary['total']['completion_tokens']} | "
        f"tool_err={m_summary['total']['tool_errors']} | fb_parse={m_summary['total']['fallback_tool_parses']}"
    )
    if run_error:
        print(f"RUN ERROR: {run_error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
