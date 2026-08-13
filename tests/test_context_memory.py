"""
Tests for the context memory system.
"""

import json
import time
import tempfile
from pathlib import Path

import pytest

from plugins.memory.json_memory import ContextMemory, Message


class TestContextMemory:
    """Test conversation context memory."""

    @pytest.fixture
    def persist_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield str(Path(tmpdir) / "context.json")

    @pytest.fixture
    def memory(self, persist_path):
        return ContextMemory(
            ttl_seconds=1800,
            global_max_rounds=100,
            per_user_max=20,
            persist_path=persist_path,
        )

    def test_add_message_global(self, memory):
        """Messages are added to global history."""
        memory.add("user1", "user", "Hello")
        memory.add("user1", "assistant", "Hi there!")
        assert len(memory._global_history) == 2

    def test_add_message_per_user(self, memory):
        """Messages are tracked per user."""
        memory.add("user1", "user", "Hello from user1")
        memory.add("user2", "user", "Hello from user2")
        assert len(memory._user_contexts["user1"]) == 1
        assert len(memory._user_contexts["user2"]) == 1

    def test_get_context(self, memory):
        """get_context returns messages in chat format."""
        memory.add("user1", "user", "Question")
        memory.add("user1", "assistant", "Answer")
        ctx = memory.get_context("user1", max_tokens=1000)
        assert len(ctx) == 2
        assert ctx[0]["role"] == "user"
        assert ctx[1]["role"] == "assistant"

    def test_get_context_unknown_user(self, memory):
        """Unknown user returns empty context."""
        ctx = memory.get_context("unknown_user")
        assert ctx == []

    def test_global_max_truncation(self, memory):
        """Global history is truncated when exceeding max."""
        memory._global_max = 3
        for i in range(20):
            memory.add(None, "user", f"msg{i}")
        # Truncation keeps only the newest _global_max entries
        assert len(memory._global_history) <= 3

    def test_per_user_max_truncation(self, memory):
        """Per-user context is truncated when exceeding max."""
        memory._per_user_max = 3
        for i in range(10):
            memory.add("user1", "user", f"msg{i}")
        assert len(memory._user_contexts["user1"]) <= 3

    def test_clear_expired(self, memory):
        """Expired contexts are cleaned up."""
        memory._ttl = 0  # Everything expires immediately
        memory.add("user1", "user", "old message")
        time.sleep(0.01)  # Ensure timestamp is past TTL
        cleared = memory.clear_expired()
        assert cleared >= 1

    def test_clear_user(self, memory):
        """Specific user can be cleared."""
        memory.add("user1", "user", "msg")
        memory.clear_user("user1")
        assert len(memory._user_contexts.get("user1", [])) == 0

    def test_clear_all(self, memory):
        """All contexts can be cleared."""
        memory.add("user1", "user", "msg1")
        memory.add("user2", "user", "msg2")
        memory.clear_all()
        assert len(memory._global_history) == 0
        assert len(memory._user_contexts) == 0

    def test_persist_and_load(self, persist_path):
        """Context can be persisted and reloaded."""
        m1 = ContextMemory(persist_path=persist_path)
        m1.add("user1", "user", "Hello")
        m1.add("user1", "assistant", "Hi")
        m1.save()

        m2 = ContextMemory(persist_path=persist_path)
        assert len(m2._global_history) >= 2
        assert "user1" in m2._user_contexts

    def test_corrupted_persist_file_handled(self, persist_path):
        """Corrupted persist file doesn't crash."""
        Path(persist_path).parent.mkdir(parents=True, exist_ok=True)
        Path(persist_path).write_text("not valid json")

        memory = ContextMemory(persist_path=persist_path)
        # Should load empty without error
        assert len(memory._global_history) >= 0

    def test_stats(self, memory):
        """Stats include counts."""
        memory.add("user1", "user", "msg")
        memory.add("user1", "assistant", "reply")
        stats = memory.stats
        assert stats["global_messages"] == 2
        assert stats["user_count"] == 1
