"""
OpenAI-compatible LLM adapter.

Unified interface for ANY service that exposes an OpenAI-compatible
/v1/chat/completions endpoint. This covers:

Cloud APIs:
- DeepSeek:    https://api.deepseek.com/v1
- Qwen API:    https://dashscope.aliyuncs.com/compatible-mode/v1
- OpenAI:      https://api.openai.com/v1
- Groq:        https://api.groq.com/openai/v1
- Together:    https://api.together.xyz/v1

Local models:
- Ollama:      http://localhost:11434/v1
- vLLM:        http://localhost:8000/v1
- llama.cpp:   http://localhost:8080/v1
- LM Studio:   http://localhost:1234/v1
- TextGen WebUI: http://localhost:5000/v1
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

from plugins.llm.base_llm import BaseLLM
from plugins import PluginType, register

logger = logging.getLogger(__name__)


@register(PluginType.LLM, "openai_compatible")
class OpenAICompatibleLLM(BaseLLM):
    """
    LLM provider for any OpenAI-compatible API endpoint.

    Configuration via environment variables or constructor args:

        LLM_BASE_URL  →  base_url (default: http://localhost:11434/v1)
        LLM_API_KEY   →  api_key  (default: "ollama")
        LLM_MODEL     →  model   (default: "qwen2.5:7b")

    Example config.yaml:
        llm:
          provider: "openai_compatible"
          base_url: "http://localhost:11434/v1"
          api_key: "ollama"
          model: "qwen2.5:7b"
    """

    provider = "openai_compatible"

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout: int = 30,
        max_retries: int = 3,
    ):
        super().__init__(model=model, timeout=timeout, max_retries=max_retries)

        import os
        self._base_url = base_url or os.environ.get(
            "LLM_BASE_URL", "http://localhost:11434/v1"
        )
        self._api_key = api_key or os.environ.get("LLM_API_KEY", "ollama")
        self.model = model or os.environ.get("LLM_MODEL", "qwen2.5:7b")

        self._client = None   # Lazily initialized

    @property
    def client(self):
        """Lazy-init the OpenAI client."""
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=float(self.timeout),
                max_retries=self.max_retries,
            )
        return self._client

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Stream a chat completion response.

        Each yielded value is a text chunk (may be a few tokens).
        """
        full_messages = self._build_messages(messages, system_prompt)
        temperature = kwargs.get("temperature", 0.8)
        max_tokens = kwargs.get("max_tokens", 512)

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": False},
            )

            async for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield delta.content

        except Exception as e:
            logger.warning(
                f"[{self.provider}] Chat stream error: {e}. "
                f"Model: {self.model}, Base URL: {self._base_url}"
            )
            raise

    async def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        **kwargs,
    ) -> str:
        """Non-streaming chat completion. Returns the full response text."""
        full_messages = self._build_messages(messages, system_prompt)
        temperature = kwargs.get("temperature", 0.8)
        max_tokens = kwargs.get("max_tokens", 512)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        return response.choices[0].message.content or ""

    async def health_check(self) -> bool:
        """Verify the LLM is reachable by listing models or sending a ping."""
        try:
            # Some providers don't support /models, so try a lightweight chat
            await self.client.models.list()
            return True
        except Exception:
            try:
                # Fallback: try the chat endpoint with minimal input
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": "ping"}],
                    max_tokens=1,
                    stream=False,
                )
                return response.choices is not None
            except Exception as e:
                logger.warning(f"[{self.provider}] Health check failed: {e}")
                return False

    @property
    def info(self) -> dict:
        """Provider info for the admin panel."""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self._base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
