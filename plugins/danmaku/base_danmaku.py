"""
Base class for danmaku (livestream chat) collectors.

All platform-specific collectors MUST inherit from BaseDanmakuCollector
and produce DanmakuEvent instances in the standardized format.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable

logger = logging.getLogger(__name__)

Callback = Callable[["DanmakuEvent"], Awaitable[None]]


class CollectorStatus(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"


@dataclass
class DanmakuEvent:
    """Unified danmaku event — all platforms normalize to this format."""

    platform: str          # "bilibili" | "douyin" | "youtube" | "kuaishou" | "twitch"
    room_id: str           # Live room ID
    user_id: str           # Sender unique ID
    user_name: str         # Sender display name
    content: str           # Message text
    message_type: str      # "danmaku" | "gift" | "super_chat" | "subscribe" | "enter_room"
    timestamp: float       # Unix timestamp when received
    gift_name: str | None = None
    gift_value: float = 0.0
    raw_data: dict[str, Any] = field(default_factory=dict)

    @property
    def is_chat(self) -> bool:
        return self.message_type in ("danmaku", "super_chat")

    @property
    def is_gift(self) -> bool:
        return self.message_type == "gift"


class BaseDanmakuCollector(ABC):
    """
    Abstract base for all danmaku collectors.

    Subclasses must implement:
    - connect(room_id, credentials) → bool
    - disconnect() → None
    - listen(callback) → None

    The collector manages its own event queue and dispatches
    DanmakuEvent instances to registered callbacks.
    """

    platform: str                     # Set by subclass, e.g. "bilibili"
    max_queue_size: int = 200
    max_retries: int = 10
    retry_delay: float = 5.0

    def __init__(self):
        import asyncio
        self._queue: asyncio.Queue[DanmakuEvent] = asyncio.Queue(
            maxsize=self.max_queue_size
        )
        self._callbacks: list[Callback] = []
        self._status = CollectorStatus.DISCONNECTED
        self._room_id: str | None = None

    # --- Public interface --------------------------------------------------

    @abstractmethod
    async def connect(self, room_id: str, credentials: dict[str, Any] | None = None) -> bool:
        """
        Establish connection to the platform's live chat.

        Args:
            room_id: The live room/channel ID.
            credentials: Platform-specific auth (cookies, API keys, etc.).

        Returns:
            True if connected successfully.
        """
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect and clean up resources."""
        ...

    @abstractmethod
    async def listen(self, callback: Callback | None = None) -> None:
        """
        Start listening for messages.

        Each received message is:
        1. Parsed into a DanmakuEvent
        2. Enqueued internally (for get_message())
        3. Dispatched to all registered callbacks

        Args:
            callback: Optional callback for each event (in addition to queue).
        """
        ...

    # --- Queue interface ---------------------------------------------------

    async def get_message(self) -> DanmakuEvent:
        """Get the next danmaku event from the internal queue (blocking)."""
        import asyncio
        return await self._queue.get()

    def get_message_nowait(self) -> DanmakuEvent | None:
        """Get the next event without blocking. Returns None if empty."""
        import asyncio
        try:
            return self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    # --- Callback management -----------------------------------------------

    def on_message(self, callback: Callback) -> None:
        """Register a callback for every received message."""
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_callback(self, callback: Callback) -> None:
        """Remove a previously registered callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    async def _dispatch(self, event: DanmakuEvent) -> None:
        """Dispatch an event to all registered callbacks."""
        import asyncio
        for cb in self._callbacks:
            try:
                await cb(event)
            except Exception:
                logger.exception(f"Callback error for {self.platform} danmaku")

    async def _enqueue(self, event: DanmakuEvent) -> None:
        """Add an event to the internal queue, dropping oldest if full."""
        import asyncio
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            # Drop oldest to make room
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            self._queue.put_nowait(event)
            logger.debug(f"[{self.platform}] Queue full, dropped oldest message")

    # --- Status ------------------------------------------------------------

    @property
    def status(self) -> CollectorStatus:
        return self._status

    @property
    def room_id(self) -> str | None:
        return self._room_id

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def _set_status(self, status: CollectorStatus) -> None:
        old = self._status
        self._status = status
        if old != status:
            logger.info(f"[{self.platform}] Status: {old.value} → {status.value}")
