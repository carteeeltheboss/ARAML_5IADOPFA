# ==============================================================================
# Unified LLM Runtime Wrapper (Ollama + MockLLM)
# ==============================================================================

from __future__ import annotations

import json
import logging
import time
from typing import Any, Generator, Protocol
from pydantic import BaseModel, Field

import requests

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    """Standardized chat message structure."""
    role: str = Field(description="'system', 'user', 'assistant', or 'tool'")
    content: str = Field(description="Message body text")


class BaseLLMClient(Protocol):
    """Abstract protocol for language model interactions."""

    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
        stop: list[str] | None = None,
    ) -> str:
        ...

    def stream_chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> Generator[str, None, None]:
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class OllamaClient:
    """Production client for local Ollama server with retries and timeout controls."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 60,
        max_retries: int = 3,
    ) -> None:
        import os
        resolved_url = (
            base_url
            or os.environ.get("OLLAMA_HOST")
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://localhost:11434"
        )
        self.base_url = resolved_url.rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or "qwen2.5:7b-instruct"
        self.timeout = timeout
        self.max_retries = max_retries

    def check_health(self) -> bool:
        """Check if local Ollama daemon is reachable and responding."""
        try:
            resp = requests.get(f"{self.base_url}/", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        """List locally pulled models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception as e:
            logger.warning("Failed to list models from Ollama: %s", e)
        return []

    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
        stop: list[str] | None = None,
    ) -> str:
        """Execute non-streaming chat completion with automatic retries."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if stop:
            payload["options"]["stop"] = stop

        endpoint = f"{self.base_url}/api/chat"
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(endpoint, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                return data.get("message", {}).get("content", "")
            except Exception as e:
                last_err = e
                logger.warning("Ollama chat attempt %d failed: %s", attempt, e)
                if attempt < self.max_retries:
                    time.sleep(1.0 * attempt)

        raise RuntimeError(f"Ollama chat failed after {self.max_retries} attempts: {last_err}")

    def stream_chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> Generator[str, None, None]:
        """Stream chunks from Ollama line-by-line."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "stream": True,
            "options": {
                "temperature": temperature,
            },
        }
        if json_mode:
            payload["format"] = "json"

        endpoint = f"{self.base_url}/api/chat"
        try:
            with requests.post(endpoint, json=payload, stream=True, timeout=self.timeout) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if line:
                        chunk = json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
        except Exception as e:
            logger.error("Error during streaming from Ollama: %s", e)
            yield f"\n[Error streaming from Ollama: {e}]"

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for input texts."""
        embeddings: list[list[float]] = []
        endpoint = f"{self.base_url}/api/embeddings"
        for text in texts:
            try:
                resp = requests.post(
                    endpoint,
                    json={"model": self.model, "prompt": text},
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                embeddings.append(resp.json().get("embedding", []))
            except Exception as e:
                logger.error("Embedding generation failed for text '%s': %s", text[:40], e)
                embeddings.append([])
        return embeddings


class LlamaServerClient:
    """Chat client for the OpenAI-compatible endpoint in llama.cpp."""

    def __init__(self, base_url: str, model: str, timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
        stop: list[str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if stop:
            payload["stop"] = stop
        response = requests.post(
            f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("llama-server returned an empty chat response")
        return content


class MockLLM:
    """Fast, deterministic, offline mock client for unit testing and CI."""

    def __init__(self, canned_response: str = "Mocked Assistant Response") -> None:
        self.canned_response = canned_response
        self.call_history: list[list[ChatMessage]] = []
        self.embedding_dim = 384

    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
        stop: list[str] | None = None,
    ) -> str:
        self.call_history.append(messages)
        if json_mode:
            return json.dumps({
                "status": "success",
                "message": self.canned_response,
                "action": "direct",
                "steps": ["step1", "step2"],
            })
        return self.canned_response

    def stream_chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> Generator[str, None, None]:
        self.call_history.append(messages)
        full_text = self.chat(messages, temperature=temperature, json_mode=json_mode)
        words = full_text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Deterministic dummy vectors based on text length
        vectors = []
        for text in texts:
            val = float(len(text) % 100) / 100.0
            vectors.append([val] * self.embedding_dim)
        return vectors
