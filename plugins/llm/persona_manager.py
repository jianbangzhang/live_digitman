"""
Persona (人设) manager — character configuration and system prompt generation.

Manages persona YAML configs with hot-reload support.
Each persona defines the digital human's character, speaking style,
knowledge scope, and other behavioral parameters.

Replaces: digital-human-livestream persona_config.py (JSON → YAML)
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Default persona — used as fallback when no config is available
DEFAULT_PERSONA_DATA = {
    "id": "default",
    "name": "小助手",
    "personality": "热情友好、耐心细致、幽默风趣",
    "style": "轻松活泼，喜欢用简短的句子，偶尔加入网络流行语",
    "knowledge_scope": ["日常闲聊", "生活百科", "娱乐八卦"],
    "tone": "cheerful",
    "language": "zh-CN",
    "scenario": "general",
    "forbidden_topics": ["政治", "宗教"],
    "speaking_rules": [
        "每句话不超过40个字",
        "使用口语化表达",
        "遇到不知道的问题诚实回答",
    ],
}


@dataclass
class Persona:
    """Character persona definition."""
    id: str                              # Unique ID (filename without .yaml)
    name: str                            # Display name, e.g. "小美"
    personality: str                     # Personality description
    style: str                           # Speaking style
    knowledge_scope: list[str] = field(default_factory=list)
    tone: str = "cheerful"               # cheerful | calm | professional | humorous
    language: str = "zh-CN"              # zh-CN | en-US | ja-JP etc.
    scenario: str = "general"            # general | livestream_shopping | customer_service | education | virtual_streamer
    forbidden_topics: list[str] = field(default_factory=list)
    speaking_rules: list[str] = field(default_factory=list)
    custom_prompt: str = ""              # Additional custom system prompt (appended at end)

    def to_system_prompt(self) -> str:
        """Generate the full system prompt for this persona."""
        parts = [f"你是{self.name}。"]

        if self.personality:
            parts.append(f"性格特点：{self.personality}")
        if self.style:
            parts.append(f"说话风格：{self.style}")
        if self.knowledge_scope:
            scope = "、".join(self.knowledge_scope)
            parts.append(f"知识范围：{scope}")
        if self.forbidden_topics:
            topics = "、".join(self.forbidden_topics)
            parts.append(f"禁止谈论以下话题：{topics}")
        if self.speaking_rules:
            rules = "\n".join(f"- {r}" for r in self.speaking_rules)
            parts.append(f"回复规则：\n{rules}")

        if self.custom_prompt:
            parts.append(self.custom_prompt)

        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dict (for API responses)."""
        return {
            "id": self.id,
            "name": self.name,
            "personality": self.personality,
            "style": self.style,
            "knowledge_scope": self.knowledge_scope,
            "tone": self.tone,
            "language": self.language,
            "scenario": self.scenario,
            "forbidden_topics": self.forbidden_topics,
            "speaking_rules": self.speaking_rules,
            "custom_prompt": self.custom_prompt,
        }


class PersonaManager:
    """
    Manages persona configurations from YAML files.

    Features:
    - Load personas from a config directory
    - Hot-reload on file changes (watchdog)
    - Activate/deactivate personas at runtime
    - Fallback to DEFAULT_PERSONA on errors
    """

    def __init__(self, config_dir: str | Path = "config/personas", active_id: str = "default"):
        self._config_dir = Path(config_dir)
        self._active_id = active_id
        self._personas: dict[str, Persona] = {}
        self._active_persona: Persona | None = None
        self._watcher: Any = None

        self.load_all()

    # --- Loading -----------------------------------------------------------

    def load_all(self) -> None:
        """Load all persona configs from the config directory."""
        self._personas.clear()

        if not self._config_dir.exists():
            logger.warning(
                f"Persona config dir not found: {self._config_dir}. "
                "Using default persona."
            )
            self._load_default()
            return

        loaded = False
        for filepath in self._config_dir.glob("*.yaml"):
            try:
                persona = self._load_file(filepath)
                if persona:
                    self._personas[persona.id] = persona
                    loaded = True
                    logger.debug(f"Loaded persona: {persona.id} from {filepath}")
            except Exception:
                logger.exception(f"Failed to load persona: {filepath}")

        if not loaded:
            self._load_default()
        else:
            # Activate the selected persona
            self.activate(self._active_id)

        logger.info(
            f"PersonaManager loaded {len(self._personas)} persona(s). "
            f"Active: {self._active_id}"
        )

    def _load_file(self, filepath: Path) -> Persona | None:
        """Load a single persona YAML file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not data or not isinstance(data, dict):
            logger.warning(f"Invalid persona file: {filepath}")
            return None

        # Support both root-level keys and nested 'persona' key
        persona_data = data.get("persona", data)

        # Validate required fields
        name = persona_data.get("name", "")
        if not name or not str(name).strip():
            logger.warning(f"Persona has no name: {filepath}")
            return None

        persona_id = persona_data.get("id", filepath.stem)

        return Persona(
            id=str(persona_id),
            name=str(name),
            personality=str(persona_data.get("personality", "")),
            style=str(persona_data.get("speaking_style", persona_data.get("style", ""))),
            knowledge_scope=self._parse_list(persona_data.get("knowledge_scope", [])),
            tone=str(persona_data.get("tone", "cheerful")),
            language=str(persona_data.get("language", "zh-CN")),
            scenario=str(persona_data.get("scenario", "general")),
            forbidden_topics=self._parse_list(persona_data.get("forbidden_topics", [])),
            speaking_rules=self._parse_list(persona_data.get("speaking_rules", [])),
            custom_prompt=str(persona_data.get("custom_prompt", "")),
        )

    def _load_default(self) -> None:
        """Load the built-in default persona."""
        default = Persona(
            id=DEFAULT_PERSONA_DATA["id"],
            name=DEFAULT_PERSONA_DATA["name"],
            personality=DEFAULT_PERSONA_DATA["personality"],
            style=DEFAULT_PERSONA_DATA["style"],
            knowledge_scope=list(DEFAULT_PERSONA_DATA["knowledge_scope"]),
            tone=DEFAULT_PERSONA_DATA["tone"],
            language=DEFAULT_PERSONA_DATA["language"],
            scenario=DEFAULT_PERSONA_DATA["scenario"],
            forbidden_topics=list(DEFAULT_PERSONA_DATA["forbidden_topics"]),
            speaking_rules=list(DEFAULT_PERSONA_DATA["speaking_rules"]),
        )
        self._personas[default.id] = default
        self._active_persona = default
        self._active_id = default.id

    @staticmethod
    def _parse_list(value: Any) -> list[str]:
        """Normalize a value to a list of strings."""
        if isinstance(value, list):
            return [str(v) for v in value if v]
        if isinstance(value, str):
            return [value] if value else []
        return []

    # --- Activation --------------------------------------------------------

    def activate(self, persona_id: str) -> bool:
        """Activate a persona by ID."""
        persona = self._personas.get(persona_id)
        if persona:
            self._active_persona = persona
            self._active_id = persona_id
            logger.info(f"Activated persona: {persona_id}")
            return True
        elif self._personas:
            # Fall back to first available
            first = next(iter(self._personas.values()))
            self._active_persona = first
            self._active_id = first.id
            logger.warning(
                f"Persona '{persona_id}' not found, "
                f"falling back to '{first.id}'"
            )
            return False
        else:
            self._load_default()
            return False

    # --- Hot-reload --------------------------------------------------------

    def reload(self) -> None:
        """Hot-reload all persona configs from disk."""
        self.load_all()
        logger.info("PersonaManager hot-reloaded.")

    def reload_persona(self, persona_id: str) -> bool:
        """Reload a single persona file."""
        filepath = self._config_dir / f"{persona_id}.yaml"
        if not filepath.exists():
            logger.warning(f"Persona file not found: {filepath}")
            return False

        try:
            persona = self._load_file(filepath)
            if persona:
                self._personas[persona.id] = persona
                if self._active_id == persona.id:
                    self._active_persona = persona
                logger.info(f"Reloaded persona: {persona.id}")
                return True
        except Exception:
            logger.exception(f"Failed to reload persona: {persona_id}")
        return False

    def start_watching(self) -> None:
        """Start watching the config directory for changes (if watchdog is installed)."""
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer

            class PersonaHandler(FileSystemEventHandler):
                def on_modified(self, event):
                    if event.src_path.endswith(".yaml"):
                        logger.info(f"Persona file changed: {event.src_path}")
                        self.reload()

            handler = PersonaHandler()
            handler.reload = self.reload

            self._watcher = Observer()
            self._watcher.schedule(handler, str(self._config_dir), recursive=False)
            self._watcher.start()
            logger.info("PersonaManager watching for changes...")
        except ImportError:
            logger.debug("watchdog not installed, hot-reload via file watching disabled.")

    def stop_watching(self) -> None:
        """Stop the file watcher."""
        if self._watcher:
            self._watcher.stop()
            self._watcher.join()
            self._watcher = None

    # --- Query -------------------------------------------------------------

    @property
    def active(self) -> Persona:
        """Get the currently active persona."""
        if not self._active_persona:
            self._load_default()
        return self._active_persona

    def get_system_prompt(self, persona_id: str | None = None) -> str:
        """Get the system prompt for a persona (defaults to active)."""
        if persona_id:
            persona = self._personas.get(persona_id)
            return persona.to_system_prompt() if persona else ""
        return self.active.to_system_prompt() if self.active else ""

    def get(self, persona_id: str) -> Persona | None:
        """Get a persona by ID."""
        return self._personas.get(persona_id)

    def list_all(self) -> list[dict[str, Any]]:
        """List all personas as dicts (for API responses)."""
        return [p.to_dict() for p in self._personas.values()]

    def save_persona(self, persona_data: dict[str, Any]) -> bool:
        """Save a persona to file and reload. Returns True on success."""
        persona_id = persona_data.get("id", "custom")
        filepath = self._config_dir / f"{persona_id}.yaml"

        try:
            self._config_dir.mkdir(parents=True, exist_ok=True)

            with open(filepath, "w", encoding="utf-8") as f:
                yaml.dump(
                    {"persona": persona_data},
                    f,
                    allow_unicode=True,
                    default_flow_style=False,
                    sort_keys=False,
                )

            return self.reload_persona(persona_id)
        except Exception:
            logger.exception(f"Failed to save persona: {persona_id}")
            return False

    def delete_persona(self, persona_id: str) -> bool:
        """Delete a persona file and unload it."""
        filepath = self._config_dir / f"{persona_id}.yaml"
        try:
            if filepath.exists():
                filepath.unlink()
            self._personas.pop(persona_id, None)
            if self._active_id == persona_id:
                self._load_default()
            return True
        except Exception:
            logger.exception(f"Failed to delete persona: {persona_id}")
            return False
