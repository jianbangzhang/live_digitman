"""
Tests for the event bus system.
"""

import asyncio
import pytest

from event_bus.event_bus import EventBus
from event_bus.events import EventType, PipelineEvent


class TestEventBus:
    """Test the in-process async event bus."""

    @pytest.fixture
    def bus(self):
        return EventBus()

    @pytest.mark.asyncio
    async def test_publish_no_subscribers(self, bus):
        """Publishing with no subscribers doesn't error."""
        event = await bus.publish(EventType.DANMAKU_RECEIVED, {"msg": "hello"})
        assert event.event_type == EventType.DANMAKU_RECEIVED
        assert event.trace_id  # UUID assigned
        assert event.data["msg"] == "hello"

    @pytest.mark.asyncio
    async def test_subscribe_and_receive(self, bus):
        """Subscribers receive published events."""
        received = []

        async def handler(event: PipelineEvent):
            received.append(event)

        bus.subscribe(EventType.DANMAKU_RECEIVED, handler)
        await bus.publish(EventType.DANMAKU_RECEIVED, {"msg": "test"})

        assert len(received) == 1
        assert received[0].event_type == EventType.DANMAKU_RECEIVED

    @pytest.mark.asyncio
    async def test_multiple_subscribers(self, bus):
        """Multiple subscribers all receive the event."""
        results = []

        async def handler1(event): results.append(1)
        async def handler2(event): results.append(2)
        async def handler3(event): results.append(3)

        bus.subscribe(EventType.LLM_RESPONSE_CHUNK, handler1)
        bus.subscribe(EventType.LLM_RESPONSE_CHUNK, handler2)
        bus.subscribe(EventType.LLM_RESPONSE_CHUNK, handler3)

        await bus.publish(EventType.LLM_RESPONSE_CHUNK, {"chunk": "hello"})

        assert sorted(results) == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_subscriber_error_doesnt_block_others(self, bus):
        """An error in one subscriber doesn't prevent others from receiving."""
        results = []

        async def bad_handler(event):
            raise RuntimeError("simulated error")

        async def good_handler(event):
            results.append("ok")

        bus.subscribe(EventType.SYSTEM_ALERT, bad_handler)
        bus.subscribe(EventType.SYSTEM_ALERT, good_handler)

        # Should not raise
        await bus.publish(EventType.SYSTEM_ALERT, {"msg": "test"})

        assert results == ["ok"]

    @pytest.mark.asyncio
    async def test_unsubscribe(self, bus):
        """Unsubscribed handlers don't receive events."""
        received = []

        async def handler(event):
            received.append(event)

        bus.subscribe(EventType.DANMAKU_RECEIVED, handler)
        bus.unsubscribe(EventType.DANMAKU_RECEIVED, handler)

        await bus.publish(EventType.DANMAKU_RECEIVED, {"msg": "test"})
        assert len(received) == 0

    @pytest.mark.asyncio
    async def test_duplicate_subscribe(self, bus):
        """Same callback isn't added twice."""
        results = []

        async def handler(event):
            results.append(1)

        bus.subscribe(EventType.DANMAKU_RECEIVED, handler)
        bus.subscribe(EventType.DANMAKU_RECEIVED, handler)

        await bus.publish(EventType.DANMAKU_RECEIVED, {"msg": "test"})
        assert len(results) == 1  # Not 2

    @pytest.mark.asyncio
    async def test_trace_id_unique(self, bus):
        """Each published event gets a unique trace_id."""
        ids = set()
        for _ in range(100):
            event = await bus.publish(EventType.SYSTEM_HEARTBEAT, {})
            ids.add(event.trace_id)
        assert len(ids) == 100

    @pytest.mark.asyncio
    async def test_stats(self, bus):
        """Stats track event count."""
        for _ in range(5):
            await bus.publish(EventType.SYSTEM_HEARTBEAT, {})
        assert bus.stats["total_events"] == 5
        assert bus.stats["uptime_seconds"] >= 0

    @pytest.mark.asyncio
    async def test_shutdown_clears_subscribers(self, bus):
        """Shutdown clears all subscribers."""
        async def handler(event): pass
        bus.subscribe(EventType.DANMAKU_RECEIVED, handler)

        await bus.shutdown()

        assert len(bus._subscribers.get(EventType.DANMAKU_RECEIVED, [])) == 0
