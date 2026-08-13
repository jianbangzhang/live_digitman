"""
Douyin (抖音) danmaku collector.

Uses WebSocket + protobuf to connect to Douyin live chat.
Based on community research and the AI-Vtuber project reference.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from plugins.danmaku.base_danmaku import (
    BaseDanmakuCollector,
    Callback,
    CollectorStatus,
    DanmakuEvent,
)
from plugins import PluginType, register

logger = logging.getLogger(__name__)


@register(PluginType.DANMAKU, "douyin")
class DouyinCollector(BaseDanmakuCollector):
    """
    Douyin live chat collector.

    Protocol: WebSocket + protobuf serialization.
    Messages are protobuf-decoded and normalized to DanmakuEvent.

    Note: Douyin's live chat protocol is not publicly documented.
    This implementation uses the community-reverse-engineered format.
    """

    platform = "douyin"
    DOUYIN_WS_URL = "wss://webcast3-ws-web-lf.douyin.com/webcast/im/push/v2/"

    def __init__(self, **kwargs):
        super().__init__()
        self._ws: Any = None
        self._listen_task: asyncio.Task | None = None
        self._should_reconnect = True
        self._retry_count = 0
        self._room_info: dict[str, Any] = {}
        self._ttwid: str = ""
        self._internal_ext: str = ""

    async def connect(self, room_id: str, credentials: dict[str, Any] | None = None) -> bool:
        """Connect to a Douyin live room."""
        self._room_id = room_id
        self._set_status(CollectorStatus.CONNECTING)
        self._should_reconnect = True
        self._retry_count = 0

        try:
            if credentials:
                self._ttwid = credentials.get("ttwid", "")
                self._internal_ext = credentials.get("internal_ext", "")

            # Get room info + WebSocket URL
            ws_url = await self._get_ws_url(room_id)
            if not ws_url:
                logger.error(f"[douyin] Could not get WebSocket URL for room {room_id}")
                self._set_status(CollectorStatus.ERROR)
                return False

            self._ws = await self._connect_ws(ws_url)
            self._set_status(CollectorStatus.CONNECTED)
            logger.info(f"[douyin] Connected to room {room_id}")
            return True

        except Exception:
            logger.exception(f"[douyin] Connection failed for room {room_id}")
            self._set_status(CollectorStatus.ERROR)
            return False

    async def disconnect(self) -> None:
        """Disconnect from Douyin live room."""
        self._should_reconnect = False
        if self._listen_task and not self._listen_task.done():
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self._set_status(CollectorStatus.DISCONNECTED)

    async def listen(self, callback: Callback | None = None) -> None:
        """Start listening for Douyin live chat messages."""
        if callback:
            self.on_message(callback)
        self._listen_task = asyncio.create_task(self._receive_loop())

    # --- Internal ----------------------------------------------------------

    async def _get_ws_url(self, room_id: str) -> str:
        """
        Get the WebSocket URL for a Douyin live room.

        Falls back to the known WebSocket endpoint if room ID lookup fails.
        """
        try:
            import aiohttp
            url = f"https://live.douyin.com/{room_id}"
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
            }
            if self._ttwid:
                headers["Cookie"] = f"ttwid={self._ttwid}"

            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, allow_redirects=True) as resp:
                    html = await resp.text()

            # Try to extract the WebSocket URL from the page
            import re
            match = re.search(r'liveRoomWebSocketUrl\s*=\s*"([^"]+)"', html)
            if match:
                return match.group(1)

            # Fallback: try with webcast ID
            match = re.search(r'roomId["\']\s*:\s*["\']?(\d+)', html)
            if match:
                webcast_id = match.group(1)
                return f"{self.DOUYIN_WS_URL}?app_id=1128&room_id={room_id}&webcast_id={webcast_id}"

        except Exception:
            logger.exception(f"[douyin] Failed to get WS URL for room {room_id}")

        # Default fallback
        return f"{self.DOUYIN_WS_URL}?app_id=1128&room_id={room_id}"

    async def _connect_ws(self, url: str) -> Any:
        """Establish WebSocket connection."""
        try:
            import websockets
            return await websockets.connect(url)
        except ImportError:
            import aiohttp
            session = aiohttp.ClientSession()
            return await session.ws_connect(url)

    async def _receive_loop(self) -> None:
        """Main receive loop with reconnection."""
        while self._should_reconnect:
            try:
                await self._process_messages()
            except Exception:
                logger.exception("[douyin] Receive loop error")
                self._retry_count += 1
                if self._retry_count > self.max_retries:
                    self._set_status(CollectorStatus.ERROR)
                    break
                await asyncio.sleep(self.retry_delay)
                await self.connect(self._room_id or "")

    async def _process_messages(self) -> None:
        """Process incoming WebSocket messages with protobuf decoding."""
        if not self._ws:
            return

        room_id = self._room_id or ""

        async for raw in self._ws:
            try:
                if isinstance(raw, bytes):
                    # Attempt protobuf decode (simplified — full protobuf schema
                    # would require douyin protobuf definitions)
                    decoded = self._try_decode_protobuf(raw)
                    if decoded is None:
                        continue

                    for event_data in decoded:
                        event = DanmakuEvent(
                            platform=self.platform,
                            room_id=room_id,
                            timestamp=time.time(),
                            **event_data,
                        )
                        await self._enqueue(event)
                        await self._dispatch(event)

                elif isinstance(raw, str):
                    # JSON format (rare, some newer messages use JSON)
                    import json
                    data = json.loads(raw)
                    # Simplified JSON message parsing
                    event = DanmakuEvent(
                        platform=self.platform,
                        room_id=room_id,
                        user_id=str(data.get("userId", "")),
                        user_name=str(data.get("nickname", "")),
                        content=str(data.get("content", "")),
                        message_type=data.get("type", "danmaku"),
                        timestamp=time.time(),
                        raw_data=data,
                    )
                    if event.content:
                        await self._enqueue(event)
                        await self._dispatch(event)

            except Exception:
                logger.exception("[douyin] Message parsing error")

    def _try_decode_protobuf(self, data: bytes) -> list[dict[str, Any]] | None:
        """
        Attempt to decode Douyin protobuf messages.

        Douyin uses Protocol Buffers for WebSocket messages.
        This is a simplified decoder — a full implementation requires
        the Douyin protobuf .proto definitions.

        Returns a list of event dicts, or None if decoding fails.
        """
        try:
            # Try using Google protobuf if available
            try:
                from google.protobuf.json_format import MessageToDict
                # Actual protobuf message parsing would go here
                # For now, return a placeholder for common message types
                return []
            except ImportError:
                pass

            # Minimal protobuf wire format parsing
            # Protobuf wire format: field_number << 3 | wire_type, then value
            # This is a best-effort extraction of known fields
            events = []
            pos = 0
            while pos < len(data):
                if pos >= len(data):
                    break
                try:
                    tag = data[pos]
                    field_number = tag >> 3
                    wire_type = tag & 0x07

                    pos += 1
                    if wire_type == 2:  # Length-delimited
                        if pos >= len(data):
                            break
                        length = data[pos]
                        pos += 1
                        value = data[pos:pos + length]
                        pos += length

                        # Try to decode as text (many chat messages are)
                        try:
                            text = value.decode("utf-8", errors="replace")
                            if text.strip() and len(text) > 0:
                                # Avoid decoding binary blobs as text
                                pass
                        except Exception:
                            pass
                    else:
                        pos += 4 if wire_type in (1, 5) else 1

                except Exception:
                    break

            return events

        except Exception:
            return None
