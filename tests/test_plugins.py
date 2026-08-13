"""
Tests for the plugin registry system.
"""

import pytest
from plugins import PluginType, register, get_plugin, list_plugins, create


class TestPluginRegistry:
    """Test the plugin registration and lookup system."""

    def test_register_and_lookup(self):
        """Plugins can be registered and looked up."""
        @register(PluginType.LLM, "test_llm_plugin")
        class TestLLM:
            pass

        cls = get_plugin(PluginType.LLM, "test_llm_plugin")
        assert cls is TestLLM

    def test_list_plugins(self):
        """List all registered plugins for a type."""
        @register(PluginType.DANMAKU, "test_danmaku_plugin")
        class TestDanmaku:
            pass

        plugins = list_plugins(PluginType.DANMAKU)
        assert "test_danmaku_plugin" in plugins

    def test_create_factory(self):
        """Factory creates instances with constructor args."""
        @register(PluginType.LLM, "factory_test")
        class FactoryLLM:
            def __init__(self, model="default"):
                self.model = model

        instance = create(PluginType.LLM, "factory_test", model="gpt-4")
        assert instance.model == "gpt-4"

    def test_unknown_plugin_raises(self):
        """Creating an unknown plugin raises ValueError."""
        with pytest.raises(ValueError, match="Unknown"):
            create(PluginType.LLM, "nonexistent_plugin")

    def test_different_types_isolated(self):
        """Plugins in different types are isolated."""
        @register(PluginType.LLM, "same_name")
        class LLMVersion:
            pass

        @register(PluginType.DANMAKU, "same_name")
        class DanmakuVersion:
            pass

        assert get_plugin(PluginType.LLM, "same_name") is LLMVersion
        assert get_plugin(PluginType.DANMAKU, "same_name") is DanmakuVersion
