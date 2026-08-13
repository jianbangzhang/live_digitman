"""
Tests for the persona manager.
"""

import tempfile
from pathlib import Path

import pytest
import yaml

from plugins.llm.persona_manager import Persona, PersonaManager, DEFAULT_PERSONA_DATA


class TestPersona:
    """Test the Persona data class."""

    def test_to_system_prompt(self):
        """System prompt generation includes all fields."""
        persona = Persona(
            id="test",
            name="测试助手",
            personality="幽默",
            style="简短",
            knowledge_scope=["Python", "测试"],
            forbidden_topics=["政治"],
            speaking_rules=["每句不超过30字"],
        )
        prompt = persona.to_system_prompt()
        assert "你是测试助手" in prompt
        assert "性格特点：幽默" in prompt
        assert "说话风格：简短" in prompt
        assert "知识范围：Python、测试" in prompt
        assert "禁止谈论以下话题：政治" in prompt
        assert "每句不超过30字" in prompt

    def test_to_dict_roundtrip(self):
        """to_dict produces a complete representation."""
        persona = Persona(
            id="test",
            name="Test",
            personality="Friendly",
            style="Concise",
            knowledge_scope=["tech"],
            scenario="general",
        )
        d = persona.to_dict()
        assert d["id"] == "test"
        assert d["scenario"] == "general"
        assert d["knowledge_scope"] == ["tech"]

    def test_default_persona(self):
        """Default persona has valid data."""
        p = Persona(**DEFAULT_PERSONA_DATA)
        prompt = p.to_system_prompt()
        assert len(prompt) > 0


class TestPersonaManager:
    """Test the PersonaManager."""

    @pytest.fixture
    def persona_dir(self):
        """Create a temporary persona config directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "personas"
            config_dir.mkdir()

            # Write default persona
            default = {
                "persona": {
                    "id": "default",
                    "name": "默认助手",
                    "personality": "友好",
                    "speaking_style": "简洁",
                    "knowledge_scope": ["日常"],
                    "tone": "cheerful",
                    "scenario": "general",
                }
            }
            with open(config_dir / "default.yaml", "w", encoding="utf-8") as f:
                yaml.dump(default, f, allow_unicode=True)

            # Write shopping persona
            shopping = {
                "persona": {
                    "id": "shopping",
                    "name": "小美",
                    "personality": "热情",
                    "speaking_style": "口语化",
                    "knowledge_scope": ["美妆", "护肤"],
                    "tone": "cheerful",
                    "scenario": "livestream_shopping",
                    "speaking_rules": ["每句不超过35字"],
                }
            }
            with open(config_dir / "shopping.yaml", "w", encoding="utf-8") as f:
                yaml.dump(shopping, f, allow_unicode=True)

            yield str(config_dir)

    def test_load_all(self, persona_dir):
        """PersonaManager loads all YAML files from directory."""
        pm = PersonaManager(config_dir=persona_dir)
        assert len(pm.list_all()) >= 2
        assert "default" in pm._personas
        assert "shopping" in pm._personas

    def test_activate(self, persona_dir):
        """Can activate a specific persona."""
        pm = PersonaManager(config_dir=persona_dir, active_id="shopping")
        assert pm.active.id == "shopping"
        assert pm.active.name == "小美"

    def test_fallback_on_missing(self, persona_dir):
        """Activating missing persona falls back to first available."""
        pm = PersonaManager(config_dir=persona_dir, active_id="nonexistent")
        assert pm.active.id in pm._personas

    def test_get_system_prompt(self, persona_dir):
        """Can get system prompt for active persona."""
        pm = PersonaManager(config_dir=persona_dir, active_id="default")
        prompt = pm.get_system_prompt()
        assert "默认助手" in prompt

    def test_save_and_reload(self, persona_dir):
        """Can save a new persona and reload it."""
        pm = PersonaManager(config_dir=persona_dir)
        count_before = len(pm.list_all())

        success = pm.save_persona({
            "id": "custom",
            "name": "自定义",
            "personality": "严肃",
            "speaking_style": "正式",
            "knowledge_scope": ["法律"],
        })
        assert success
        assert len(pm.list_all()) == count_before + 1
        assert pm.get("custom") is not None

    def test_delete_persona(self, persona_dir):
        """Can delete a persona."""
        pm = PersonaManager(config_dir=persona_dir)
        assert pm.delete_persona("shopping")
        assert pm.get("shopping") is None

    def test_missing_directory_loads_default(self):
        """Missing config directory uses built-in default."""
        pm = PersonaManager(config_dir="/nonexistent/path")
        assert pm.active.id == "default"
        prompt = pm.get_system_prompt()
        assert "小助手" in prompt

    def test_list_all(self, persona_dir):
        """list_all returns dicts suitable for API responses."""
        pm = PersonaManager(config_dir=persona_dir)
        personas = pm.list_all()
        assert isinstance(personas, list)
        assert all(isinstance(p, dict) for p in personas)
        assert all("id" in p for p in personas)
