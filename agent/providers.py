"""Model-agnostic VLM provider abstraction (SOLID Open/Closed & Dependency Inversion).

Swap OpenAI-compatible (GPT, vLLM, Ollama, OpenRouter), Anthropic Claude, or Google Gemini
with zero changes to the robot kernel or MCP tool layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
from typing import Any
import urllib.request


class VLMProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def decide_tool_call(self, system_prompt: str, world_state: dict[str, Any], user_goal: str) -> dict[str, Any]: ...


class OpenAICompatProvider(VLMProvider):
    """Works with OpenAI (any GPT model via OPENAI_MODEL), OpenRouter, vLLM, or local servers."""

    def __init__(self, *, model: str | None = None, base_url: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5.4")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    def decide_tool_call(self, system_prompt: str, world_state: dict[str, Any], user_goal: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps({"goal": user_goal, "world": world_state})},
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

    def decide_tool_call(self, system_prompt: str, world_state: dict[str, Any], user_goal: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": json.dumps({"goal": user_goal, "world": world_state})}],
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
    """Direct Google AI Studio Gemini provider (any Gemini model via GEMINI_MODEL)."""

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")

    @property
    def name(self) -> str:
        return f"gemini:{self.model}"

    def decide_tool_call(self, system_prompt: str, world_state: dict[str, Any], user_goal: str) -> dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps({"goal": user_goal, "world": world_state})}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        parts = body["candidates"][0]["content"]["parts"]
        text = next(p["text"] for p in reversed(parts) if not p.get("thought") and p.get("text"))
        return json.loads(text)


def create_provider(backend: str, *, model: str | None = None, base_url: str | None = None) -> VLMProvider:
    key = backend.strip().lower()
    if key in ("openai", "gpt", "local"):
        return OpenAICompatProvider(model=model, base_url=base_url)
    if key in ("anthropic", "claude"):
        return AnthropicProvider(model=model)
    if key in ("gemini", "google"):
        return GeminiStudioProvider(model=model)
    raise ValueError(f"Unknown VLM provider {backend!r} (choose openai|anthropic|gemini|local)")
