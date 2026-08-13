"""
Central event bus — publish-subscribe pattern with asyncio.

All modules communicate exclusively through the EventBus.
This keeps modules decoupled and enables independent testing.

Design:
- In-process pub/sub using asyncio primitives
- Topics are EventType enum values
- Zero external dependencies
- Abstracted behind BaseEventBus for future Redis/Kafka migration
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Awaitable, Callable

from event_bus.events import EventType, PipelineEvent

logger = logging.getLogger(__name__)

Callback = Callable[[PipelineEvent], Awaitable[Any]]


class BaseEventBus(ABC):
    """Abstract event bus interface.

    Applications code against this interface; swap implementations
    (in-memory, Redis, Kafka) by changing the concrete class.
    """

    @abstractmethod
    async def publish(self, event_type: EventType, data: dict[str, Any],
                      error: str | None = None) -> PipelineEvent:
        """Publish an event. Returns the event with trace_id assigned."""
        ...

    @abstractmethod
    def subscribe(self, event_type: EventType, callback: Callback) -> None:
        """Subscribe to an event type."""
        ...

    @abstractmethod
    def unsubscribe(self, event_type: EventType, callback: Callback) -> None:
        """Unsubscribe from an event type."""
        ...

    @abstractmethod
    async def shutdown(self) -> None:
        """Clean up resources."""
        ...


class EventBus(BaseEventBus):
    """
    In-process async event bus.

    Subscribers are called concurrently (via asyncio.gather) when an
    event is published. Exceptions in subscriber callbacks are logged
    but do NOT prevent other subscribers from receiving the event.
    """

    def __init__(self):
        self._subscribers: dict[EventType, list[Callback]] = defaultdict(list)
        self._event_count: int = 0
        self._start_time: float = time.time()

    async def publish(self, event_type: EventType, data: dict[str, Any],
                      error: str | None = None) -> PipelineEvent:
        """Publish an event to all subscribers of that type."""
        event = PipelineEvent(
            event_type=event_type,
            trace_id=str(uuid.uuid4()),
            timestamp=time.time(),
            data=data,
            error=error,
        )
        self._event_count += 1

        callbacks = self._subscribers.get(event_type, [])
        if not callbacks:
            logger.debug(f"No subscribers for {event_type.value}")
            return event

        # Fire all callbacks concurrently; don't let one failure block others
        tasks = []
        for cb in callbacks:
            tasks.append(self._safe_invoke(cb, event))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        return event

    async def _safe_invoke(self, callback: Callback, event: PipelineEvent) -> None:
        """Invoke a callback, catching and logging any exceptions."""
        try:
            await callback(event)
        except Exception:
            logger.exception(
                f"Subscriber error for {event.event_type.value} "
                f"(trace_id={event.trace_id})"
            )

    def subscribe(self, event_type: EventType, callback: Callback) -> None:
        """Register a subscriber for an event type.

        The same callback will not be added twice.
        """
        subs = self._subscribers[event_type]
        if callback not in subs:
            subs.append(callback)
            logger.debug(f"Subscribed to {event_type.value}")

    def unsubscribe(self, event_type: EventType, callback: Callback) -> None:
        """Remove a subscriber."""
        subs = self._subscribers[event_type]
        if callback in subs:
            subs.remove(callback)
            logger.debug(f"Unsubscribed from {event_type.value}")

    async def shutdown(self) -> None:
        """Clear all subscribers."""
        self._subscribers.clear()
        logger.info("EventBus shut down.")

    @property
    def stats(self) -> dict[str, Any]:
        """Runtime statistics."""
        uptime = time.time() - self._start_time
        return {
            "total_events": self._event_count,
            "uptime_seconds": round(uptime, 1),
            "events_per_second": round(self._event_count / max(uptime, 1), 2),
            "active_subscriptions": sum(len(v) for v in self._subscribers.values()),
        }
