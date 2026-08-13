"""LLM plugins — auto-import to register all implementations."""

from plugins.llm.base_llm import BaseLLM
from plugins.llm.persona_manager import Persona, PersonaManager

# Auto-register all LLM provider implementations
from plugins.llm import openai_compatible  # noqa: F401

__all__ = [
    "BaseLLM",
    "Persona",
    "PersonaManager",
]
