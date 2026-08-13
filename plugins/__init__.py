"""
Plugin registry system for digital-human-livestream.

Extends the LiveTalking v2.0 registry.py pattern to support
danmaku collectors, LLM providers, content filters, and
context memory backends as pluggable components.

Usage:
    from plugins.danmaku.bilibili_danmaku import BilibiliCollector
    from plugins.llm.openai_compatible import OpenAICompatibleLLM
    from plugins.filter.wordlist_filter import WordlistFilter

All plugins are auto-discovered via Python's import system.
"""

from enum import Enum
from typing import Any


class PluginType(str, Enum):
    """Types of pluggable components in the system."""
    DANMAKU = "danmaku"
    LLM = "llm"
    FILTER = "filter"
    MEMORY = "memory"


_registry: dict[PluginType, dict[str, type[Any]]] = {
    PluginType.DANMAKU: {},
    PluginType.LLM: {},
    PluginType.FILTER: {},
    PluginType.MEMORY: {},
}


def register(plugin_type: PluginType, name: str):
    """
    Decorator to register a plugin class.

    Args:
        plugin_type: The category of plugin (DANMAKU, LLM, FILTER, MEMORY).
        name: Unique name within the category, e.g. "bilibili", "openai_compatible".

    Example:
        @register(PluginType.LLM, "openai_compatible")
        class OpenAICompatibleLLM(BaseLLM):
            ...
    """
    def decorator(cls):
        _registry[plugin_type][name] = cls
        return cls
    return decorator


def get_plugin(plugin_type: PluginType, name: str) -> type[Any] | None:
    """Look up a registered plugin class by type and name."""
    return _registry.get(plugin_type, {}).get(name)


def list_plugins(plugin_type: PluginType) -> list[str]:
    """List all registered plugin names for a given type."""
    return list(_registry.get(plugin_type, {}).keys())


def create(plugin_type: PluginType, name: str, *args, **kwargs) -> Any:
    """
    Factory function: instantiate a registered plugin.

    Args:
        plugin_type: The plugin category.
        name: The registered plugin name.
        *args, **kwargs: Passed to the plugin constructor.

    Returns:
        An instance of the plugin class.

    Raises:
        ValueError: If the plugin is not found.
    """
    cls = get_plugin(plugin_type, name)
    if cls is None:
        available = list_plugins(plugin_type)
        raise ValueError(
            f"Unknown {plugin_type.value} plugin '{name}'. "
            f"Available: {available}"
        )
    return cls(*args, **kwargs)
