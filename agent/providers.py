"""Model-agnostic multimodal VLM provider abstraction (SOLID Open/Closed & Dependency Inversion).

Swap OpenAI-compatible (GPT, vLLM, Ollama, OpenRouter), Anthropic Claude, or Google Gemini
(both AI Studio and Vertex AI Express) with zero changes to the robot kernel or MCP tool layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
import subprocess
from typing import Any
import urllib.request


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


class OpenAICompatProvider(VLMProvider):
    """Works with OpenAI (any GPT model via OPENAI_MODEL), OpenRouter, vLLM, or local servers."""

    def __init__(self, *, model: str | None = None, base_url: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5.4")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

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
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return json.loads(body["choices"][0]["message"]["content"])


class AnthropicProvider(VLMProvider):
    """Direct Anthropic Messages API provider (any Claude model via ANTHROPIC_MODEL)."""

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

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
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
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
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        last_exc: Exception | None = None
        for _ in range(2):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                out_parts = body["candidates"][0]["content"]["parts"]
                text = next(p["text"] for p in reversed(out_parts) if not p.get("thought") and p.get("text"))
                return json.loads(text)
            except Exception as exc:
                last_exc = exc
        raise last_exc if last_exc is not None else RuntimeError("Gemini request failed")


def create_provider(backend: str, *, model: str | None = None, base_url: str | None = None) -> VLMProvider:
    key = backend.strip().lower()
    if key in ("openai", "gpt", "local"):
        return OpenAICompatProvider(model=model, base_url=base_url)
    if key in ("anthropic", "claude"):
        return AnthropicProvider(model=model)
    if key in ("gemini", "google"):
        return GeminiStudioProvider(model=model)
    raise ValueError(f"Unknown VLM provider {backend!r} (choose openai|anthropic|gemini|local)")
