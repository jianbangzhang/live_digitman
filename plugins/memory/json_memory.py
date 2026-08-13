"""
Context memory — per-user conversation history with TTL expiration.

Manages global and per-user conversation history used to build
LLM context. Includes automatic expiration, size limits, and
JSON persistence.

Replaces: digital-human-livestream context_memory.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A single message in conversation history."""
    role: str           # "user" | "assistant"
    content: str
    timestamp: float
    user_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "user_id": self.user_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=data.get("timestamp", time.time()),
            user_id=data.get("user_id"),
        )


class ContextMemory:
    """
    Conversation context memory.

    Features:
    - Global conversation history (across all users)
    - Per-user conversation history
    - TTL-based expiration (default: 30 minutes)
    - JSON file persistence with atomic writes
    - Background auto-save and cleanup
    - Size limits: global max rounds, per-user max messages

    Usage:
        memory = ContextMemory(ttl_seconds=1800)
        memory.add("user_123", "user", "今天天气怎么样？")
        memory.add("user_123", "assistant", "今天天气不错哦！")
        ctx = memory.get_context("user_123", max_tokens=2000)
    """

    def __init__(
        self,
        ttl_seconds: int = 1800,
        global_max_rounds: int = 100,
        per_user_max: int = 20,
        persist_path: str | Path = "data/context_memory.json",
        auto_save_interval: int = 300,
    ):
        self._ttl = ttl_seconds
        self._global_max = global_max_rounds
        self._per_user_max = per_user_max
        self._persist_path = Path(persist_path)
        self._auto_save_interval = auto_save_interval

        self._global_history: list[Message] = []
        self._user_contexts: dict[str, list[Message]] = defaultdict(list)

        # Background tasks
        self._cleanup_task: asyncio.Task | None = None
        self._save_task: asyncio.Task | None = None
        self._running = False

        # Load from disk on init
        self._load()

    # --- Message management ------------------------------------------------

    def add(self, user_id: str | None, role: str, content: str) -> None:
        """Add a message to both global and per-user history."""
        msg = Message(
            role=role,
            content=content,
            timestamp=time.time(),
            user_id=user_id,
        )

        # Add to global history
        self._global_history.append(msg)
        if len(self._global_history) > self._global_max:
            self._global_history = self._global_history[-self._global_max:]

        # Add to per-user history
        if user_id:
            self._user_contexts[user_id].append(msg)
            if len(self._user_contexts[user_id]) > self._per_user_max:
                self._user_contexts[user_id] = (
                    self._user_contexts[user_id][-self._per_user_max:]
                )

    def get_context(
        self, user_id: str | None = None, max_tokens: int = 2000
    ) -> list[dict[str, str]]:
        """
        Get the conversation context for LLM prompting.

        Returns a list of {"role": "...", "content": "..."} dicts,
        prioritizing per-user history over global history.

        Rough token estimation: ~2 chars per token for Chinese.
        """
        max_chars = max_tokens * 1.5  # Rough estimate for mixed CJK/EN

        # Get relevant messages (per-user first, then recent global)
        messages = []
        if user_id and user_id in self._user_contexts:
            messages = list(self._user_contexts[user_id])

        # If per-user context is empty, use recent global
        if not messages:
            messages = list(self._global_history[-self._global_max:])

        # Build context, newest last, respecting token budget
        result = []
        total_chars = 0
        for msg in reversed(messages):
            if total_chars + len(msg.content) > max_chars:
                break
            result.insert(0, {"role": msg.role, "content": msg.content})
            total_chars += len(msg.content)

        return result

    # --- Expiration --------------------------------------------------------

    def clear_expired(self) -> int:
        """Remove expired user contexts. Returns number of users cleared."""
        cutoff = time.time() - self._ttl
        cleared = 0

        for user_id in list(self._user_contexts.keys()):
            ctx = self._user_contexts[user_id]
            # Remove expired messages
            self._user_contexts[user_id] = [
                m for m in ctx if m.timestamp > cutoff
            ]
            # Remove user if all messages expired
            if not self._user_contexts[user_id]:
                del self._user_contexts[user_id]
                cleared += 1

        # Also clean up global history
        self._global_history = [
            m for m in self._global_history if m.timestamp > cutoff
        ]

        if cleared:
            logger.debug(f"Cleared {cleared} expired user context(s)")
        return cleared

    def clear_user(self, user_id: str) -> None:
        """Clear all context for a specific user."""
        self._user_contexts.pop(user_id, None)

    def clear_all(self) -> None:
        """Clear all context (global + all users)."""
        self._global_history.clear()
        self._user_contexts.clear()

    # --- Persistence -------------------------------------------------------

    def _load(self) -> None:
        """Load context from JSON file."""
        if not self._persist_path.exists():
            return

        try:
            with open(self._persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self._global_history = [
                Message.from_dict(m) for m in data.get("global", [])
            ]
            self._user_contexts = defaultdict(list)
            for uid, msgs in data.get("users", {}).items():
                self._user_contexts[uid] = [
                    Message.from_dict(m) for m in msgs
                ]

            logger.info(
                f"Loaded context memory: {len(self._global_history)} global, "
                f"{len(self._user_contexts)} users from {self._persist_path}"
            )
        except Exception:
            logger.exception("Failed to load context memory")

    def save(self) -> None:
        """Save context to JSON file atomically."""
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "global": [m.to_dict() for m in self._global_history[-self._global_max:]],
                "users": {
                    uid: [m.to_dict() for m in msgs[-self._per_user_max:]]
                    for uid, msgs in self._user_contexts.items()
                },
                "saved_at": time.time(),
            }

            # Atomic write: write to temp file, then rename
            fd, tmp_path = tempfile.mkstemp(
                dir=self._persist_path.parent,
                prefix=".context_memory.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, self._persist_path)
            except Exception:
                os.unlink(tmp_path)
                raise

            logger.debug(f"Context memory saved to {self._persist_path}")

        except Exception:
            logger.exception("Failed to save context memory")

    # --- Background tasks --------------------------------------------------

    async def start_background_tasks(self) -> None:
        """Start auto-cleanup and auto-save background tasks."""
        if self._running:
            return
        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        self._save_task = asyncio.create_task(self._save_loop())
        logger.info("Context memory background tasks started.")

    async def stop_background_tasks(self) -> None:
        """Stop background tasks and save one final time."""
        self._running = False
        for task in (self._cleanup_task, self._save_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self.save()
        logger.info("Context memory background tasks stopped.")

    async def _cleanup_loop(self) -> None:
        """Periodically clean up expired contexts (every 5 min)."""
        while self._running:
            try:
                await asyncio.sleep(300)
                self.clear_expired()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Context memory cleanup error")

    async def _save_loop(self) -> None:
        """Periodically persist context to disk."""
        while self._running:
            try:
                await asyncio.sleep(self._auto_save_interval)
                self.save()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Context memory save error")

    # --- Stats -------------------------------------------------------------

    @property
    def stats(self) -> dict[str, Any]:
        """Memory statistics for admin panel."""
        return {
            "global_messages": len(self._global_history),
            "user_count": len(self._user_contexts),
            "total_user_messages": sum(
                len(v) for v in self._user_contexts.values()
            ),
            "ttl_seconds": self._ttl,
            "persist_path": str(self._persist_path),
        }
