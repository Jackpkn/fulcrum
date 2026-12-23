"""Model-agnostic multimodal VLM provider abstraction (SOLID Open/Closed & Dependency Inversion).

Swap OpenAI-compatible (GPT, vLLM, Ollama, OpenRouter), Anthropic Claude, or Google Gemini
(both AI Studio and Vertex AI Express) with zero changes to the robot kernel or MCP tool layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import http.client
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import urllib.parse


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 120.0,
) -> dict[str, Any]:
    """POST JSON cleanly over direct TLS or HTTP CONNECT proxy using relative request paths."""
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    if not host:
        raise ValueError(f"Invalid URL without host: {url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    body_bytes = json.dumps(payload).encode("utf-8")

    proxy = (
        os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        if parsed.scheme == "https"
        else os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    )
    if parsed.scheme == "https" and proxy:
        pp = urllib.parse.urlsplit(proxy)
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            pp.hostname or "127.0.0.1", pp.port or 80, timeout=timeout
        )
        conn.set_tunnel(host, port)
    elif parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    elif proxy:
        pp = urllib.parse.urlsplit(proxy)
        conn = http.client.HTTPConnection(pp.hostname or "127.0.0.1", pp.port or 80, timeout=timeout)
        path = url
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)

    try:
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:500]}")
        return json.loads(raw)
    finally:
        conn.close()


def load_env_file(path: str | Path) -> None:
    """Load simple KEY=VALUE lines into `os.environ` without overriding already-set variables."""
    env_path = Path(path).expanduser()
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class VLMProvider(ABC):
    last_usage: dict[str, int]

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]: ...

    def reset_session(self) -> None:
        """Optional hook for stateful CLI providers to start a fresh episode session."""

    def close(self) -> None:
        """Optional hook to release persistent provider resources."""


class OpenAICompatProvider(VLMProvider):
    """Works with OpenAI (any GPT model via OPENAI_MODEL), OpenRouter, vLLM, or local servers."""

    def __init__(self, *, model: str | None = None, base_url: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5.4")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.last_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        user_content: Any
        if images_b64:
            parts: list[dict[str, Any]] = []
            for label, b64 in images_b64:
                parts.append({"type": "text", "text": f"[Camera view: {label}]"})
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            parts.append({"type": "text", "text": json.dumps({"goal": user_goal, "world": world_state})})
            user_content = parts
        else:
            user_content = json.dumps({"goal": user_goal, "world": world_state})

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = _post_json(f"{self.base_url}/chat/completions", payload, headers, timeout=60.0)
        u = body.get("usage") or {}
        in_t = int(u.get("prompt_tokens", 0))
        out_t = int(u.get("completion_tokens", 0))
        self.last_usage = {"input_tokens": in_t, "output_tokens": out_t, "total_tokens": int(u.get("total_tokens", in_t + out_t))}
        return json.loads(body["choices"][0]["message"]["content"])


class AnthropicProvider(VLMProvider):
    """Direct Anthropic Messages API provider (any Claude model via ANTHROPIC_MODEL)."""

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.last_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        for label, b64 in images_b64 or []:
            parts.append({"type": "text", "text": f"[Camera view: {label}]"})
            parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
        parts.append({"type": "text", "text": json.dumps({"goal": user_goal, "world": world_state})})
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": parts}],
        }
        body = _post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout=60.0,
        )
        u = body.get("usage") or {}
        in_t = int(u.get("input_tokens", 0))
        out_t = int(u.get("output_tokens", 0))
        self.last_usage = {"input_tokens": in_t, "output_tokens": out_t, "total_tokens": in_t + out_t}
        text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
        return json.loads(text)


class GeminiStudioProvider(VLMProvider):
    """Direct Google Gemini multimodal provider (supports AI Studio, Vertex Express, & Vertex ADC)."""

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
        self.project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global") or "global"
        self.last_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    @property
    def name(self) -> str:
        return f"gemini:{self.model}"

    def _vertex_access_token(self) -> str:
        for cmd in (
            ["gcloud", "auth", "application-default", "print-access-token"],
            ["gcloud", "auth", "print-access-token"],
        ):
            try:
                out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=8).strip()
                if out:
                    return out
            except Exception:
                continue
        return ""

    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.use_vertex and self.project:
            token = self._vertex_access_token()
            if token:
                host = "aiplatform.googleapis.com" if self.location == "global" else f"{self.location}-aiplatform.googleapis.com"
                url = (
                    f"https://{host}/v1beta1/projects/{self.project}/locations/{self.location}"
                    f"/publishers/google/models/{self.model}:generateContent"
                )
                headers["Authorization"] = f"Bearer {token}"
                headers["x-goog-user-project"] = self.project
            else:
                url = (
                    f"https://aiplatform.googleapis.com/v1beta1/publishers/google/models/"
                    f"{self.model}:generateContent?key={self.api_key}"
                )
        elif self.use_vertex:
            url = (
                f"https://aiplatform.googleapis.com/v1beta1/publishers/google/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )
        else:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )
        parts: list[dict[str, Any]] = []
        for label, b64 in images_b64 or []:
            parts.append({"text": f"[Camera view: {label}]"})
            parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
        parts.append({"text": json.dumps({"goal": user_goal, "world": world_state})})
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 4096,
                "thinkingConfig": {"thinkingLevel": "LOW"} if self.model.startswith("gemini-4") else {"thinkingBudget": 512},
                "responseMimeType": "application/json",
            },
        }
        last_exc: Exception | None = None
        attempts = getattr(self,"max_attempts",4)
        for attempt in range(attempts):
            try:
                body = _post_json(url, payload, headers, timeout=45.0)
                u = body.get("usageMetadata") or {}
                in_t = int(u.get("promptTokenCount", 0))
                out_t = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
                self.last_usage = {
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "total_tokens": int(u.get("totalTokenCount", in_t + out_t)),
                }
                out_parts = body["candidates"][0]["content"]["parts"]
                text = next(p["text"] for p in reversed(out_parts) if not p.get("thought") and p.get("text"))
                return json.loads(text)
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "HTTP 400" in msg or "HTTP 401" in msg or "HTTP 403" in msg:
                    raise
                if attempt+1 < attempts:
                    time.sleep(4.0 * (2**attempt) if "HTTP 429" in msg else 2.0)
        raise last_exc if last_exc is not None else RuntimeError("Gemini request failed")


def _last_result_event(stdout: str) -> dict[str, Any] | None:
    """Final `result` event of a stream-json transcript; non-JSON lines are skipped, not fatal."""
    found: dict[str, Any] | None = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            found = event
    return found


class ClaudeCliProvider(VLMProvider):
    """Stateless `claude -p` provider: one fresh, tool-less call per decision (no history replay).

    Uses the logged-in Claude Code account, so no API key is needed. Each call reports its own
    USD cost, which the runner sums against a per-episode budget.
    """

    def __init__(self, *, model: str | None = None, output_schema: dict[str, Any] | None = None) -> None:
        self.model = model or os.environ.get("CLAUDE_CLI_MODEL", "sonnet")
        self.output_schema = output_schema
        self.last_usage: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}

    @property
    def name(self) -> str:
        return f"claude-cli:{self.model}"

    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        from agent.agy_provider import extract_json_object

        parts: list[dict[str, Any]] = []
        for label, b64 in images_b64 or []:
            parts.append({"type": "text", "text": f"[Camera view: {label}]"})
            parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
        parts.append({"type": "text", "text": json.dumps({"goal": user_goal, "world": world_state})})
        msg = {"type": "user", "message": {"role": "user", "content": parts}}
        cmd = [
            "claude", "-p", "--model", self.model,
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--tools", "", "--strict-mcp-config", "--setting-sources", "",
            "--no-session-persistence", "--system-prompt", system_prompt,
        ]
        if self.output_schema is not None:
            # Schema-constrained output: the reply is validated against the schema, never free text.
            cmd += ["--json-schema", json.dumps(self.output_schema)]
        last_err = ""
        cap = getattr(self, "call_budget_usd", None)
        if cap is not None:
            cmd += ["--max-budget-usd", str(cap)]
        for _attempt in range(1 if cap is not None else 2):
            proc = subprocess.run(cmd, input=json.dumps(msg) + "\n", capture_output=True, text=True, timeout=180)
            result = _last_result_event(proc.stdout)
            if result is None or result.get("is_error"):
                last_err = f"rc={proc.returncode} stderr={proc.stderr[-300:]!r} result={str(result)[:300]}"
                continue
            u = result.get("usage") or {}
            in_t = sum(int(u.get(k, 0)) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            out_t = int(u.get("output_tokens", 0))
            self.last_usage = {
                "input_tokens": in_t,
                "output_tokens": out_t,
                "total_tokens": in_t + out_t,
                "cost_usd": float(result.get("total_cost_usd") or 0.0),
            }
            structured = result.get("structured_output")
            if isinstance(structured, dict):
                return structured
            try:
                return extract_json_object(str(result.get("result", "")))
            except ValueError as exc:
                last_err = f"unparseable reply: {exc}"
        raise RuntimeError(f"claude CLI gave no usable reply: {last_err}")


def create_provider(backend: str, *, model: str | None = None, base_url: str | None = None) -> VLMProvider:
    key = backend.strip().lower()
    if key in ("openai", "gpt", "local"):
        return OpenAICompatProvider(model=model, base_url=base_url)
    if key in ("anthropic", "claude"):
        return AnthropicProvider(model=model)
    if key in ("claude-cli", "claude_cli"):
        from agent.benchmark_runner import PLAN_SCHEMA

        return ClaudeCliProvider(model=model, output_schema=PLAN_SCHEMA)
    if key in ("gemini", "google"):
        return GeminiStudioProvider(model=model)
    if key in ("agy", "antigravity"):
        from agent.agy_provider import AntigravityCliProvider

        return AntigravityCliProvider(model=model)
    raise ValueError(f"Unknown VLM provider {backend!r} (choose openai|anthropic|gemini|agy|local)")
