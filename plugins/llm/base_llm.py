"""
LLM plugin base class — unified interface for all LLM providers.

Supports:
- Streaming and non-streaming chat
- Any model accessible via OpenAI-compatible API
- Cloud APIs (DeepSeek, Qwen, OpenAI)
- Local models (Ollama, vLLM, llama.cpp, LM Studio)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import AsyncIterator

logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    """
    Abstract base for all LLM providers.

    Subclasses must implement:
    - chat_stream(messages, system_prompt, **kwargs) → AsyncIterator[str]
    - chat(messages, system_prompt, **kwargs) → str
    - health_check() → bool

    The OpenAI-compatible API format is used as the universal message format:
        {"role": "system"|"user"|"assistant", "content": "..."}
    """

    provider: str          # "openai_compatible" | "deepseek" | "qwen"
    model: str             # Model name, e.g. "qwen2.5:7b"
    timeout: int = 30
    max_retries: int = 3

    def __init__(self, model: str = "", timeout: int = 30, max_retries: int = 3):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    @abstractmethod
    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Stream a chat response, yielding text chunks.

        Args:
            messages: List of {"role": "...", "content": "..."} dicts.
            system_prompt: Optional system-level instruction.
            **kwargs: Provider-specific parameters (temperature, max_tokens, etc.).

        Yields:
            Text chunks as they arrive from the LLM.
        """
        ...

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        **kwargs,
    ) -> str:
        """
        Non-streaming chat response.

        Args:
            messages: List of message dicts.
            system_prompt: Optional system instruction.

        Returns:
            Complete response text from the LLM.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the LLM service is available."""
        ...

    def _build_messages(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        """Build the final message list with system prompt."""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend(messages)
        return result
