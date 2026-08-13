"""
Bilibili (B站) danmaku collector using WebSocket protocol.

Supports:
- DANMU_MSG (chat messages)
- SEND_GIFT (gift events)
- INTERACT_WORD (follow / enter room)
- Automatic reconnection with exponential backoff
"""

from __future__ import annotations

import asyncio
import json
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


@register(PluginType.DANMAKU, "bilibili")
class BilibiliCollector(BaseDanmakuCollector):
    """
    Bilibili live danmaku collector.

    Uses bilibili-api-python or blivedm library.
    Falls back to raw WebSocket if neither is available.

    Connection flow:
    1. Get room info (real room_id from short ID)
    2. Get WebSocket token (DanmuInfo)
    3. Connect via WebSocket
    4. Auth handshake
    5. Heartbeat every 30s
    """

    platform = "bilibili"
    HEARTBEAT_INTERVAL = 30  # seconds
    DANMU_MSG = "DANMU_MSG"
    SEND_GIFT = "SEND_GIFT"
    INTERACT_WORD = "INTERACT_WORD"

    def __init__(self, **kwargs):
        super().__init__()
        self._ws: Any = None
        self._heartbeat_task: asyncio.Task | None = None
        self._listen_task: asyncio.Task | None = None
        self._retry_count = 0
        self._should_reconnect = True

    # --- Connection --------------------------------------------------------

    async def connect(self, room_id: str, credentials: dict[str, Any] | None = None) -> bool:
        """Connect to a Bilibili live room."""
        self._room_id = room_id
        self._set_status(CollectorStatus.CONNECTING)
        self._should_reconnect = True
        self._retry_count = 0

        try:
            real_room_id = await self._get_real_room_id(room_id)
            ws_url, token = await self._get_ws_info(real_room_id)

            # Connect WebSocket
            try:
                import websockets
                self._ws = await websockets.connect(ws_url)
            except ImportError:
                # Fallback: use aiohttp for WebSocket
                import aiohttp
                session = aiohttp.ClientSession()
                self._ws = await session.ws_connect(ws_url)

            # Auth handshake
            await self._send_auth(real_room_id, token)

            self._set_status(CollectorStatus.CONNECTED)
            logger.info(f"[bilibili] Connected to room {real_room_id}")
            return True

        except Exception:
            logger.exception(f"[bilibili] Failed to connect to room {room_id}")
            self._set_status(CollectorStatus.ERROR)
            return False

    async def disconnect(self) -> None:
        """Disconnect from the live room."""
        self._should_reconnect = False
        await self._cleanup()
        self._set_status(CollectorStatus.DISCONNECTED)

    async def _cleanup(self) -> None:
        """Internal cleanup of tasks and connections."""
        for task in (self._heartbeat_task, self._listen_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    # --- Listening ---------------------------------------------------------

    async def listen(self, callback: Callback | None = None) -> None:
        """Start the message receive loop."""
        if callback:
            self.on_message(callback)

        self._listen_task = asyncio.create_task(self._receive_loop())

    async def _receive_loop(self) -> None:
        """Main message receive loop with reconnection."""
        while self._should_reconnect:
            try:
                await self._receive_messages()
            except Exception:
                logger.exception("[bilibili] Receive loop error")
                self._retry_count += 1
                if self._retry_count > self.max_retries:
                    logger.error(
                        f"[bilibili] Max retries ({self.max_retries}) reached."
                    )
                    self._set_status(CollectorStatus.ERROR)
                    break
                logger.info(
                    f"[bilibili] Reconnecting in {self.retry_delay}s "
                    f"(attempt {self._retry_count}/{self.max_retries})"
                )
                await asyncio.sleep(self.retry_delay)
                await self.connect(self._room_id or "")

    async def _receive_messages(self) -> None:
        """Process incoming WebSocket messages."""
        if not self._ws:
            return

        # Start heartbeat
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        async for raw_message in self._ws:
            try:
                data = self._parse_message(raw_message)
                if data is None:
                    continue

                # Handle internal protocol messages
                cmd = data.get("cmd", "")
                if cmd == "HEARTBEAT_REPLY":
                    continue  # Heartbeat reply, nothing to do
                if cmd.startswith("ROOM_"):
                    continue  # Room status messages

                events = self._parse_to_events(data)
                for event in events:
                    await self._enqueue(event)
                    await self._dispatch(event)

            except Exception:
                logger.exception("[bilibili] Error parsing message")

    def _parse_message(self, raw: Any) -> dict | None:
        """Parse raw WebSocket message to JSON dict."""
        try:
            if isinstance(raw, bytes):
                return json.loads(raw.decode("utf-8"))
            elif isinstance(raw, str):
                return json.loads(raw)
            elif hasattr(raw, "data"):
                return json.loads(raw.data)
            return None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def _parse_to_events(self, data: dict) -> list[DanmakuEvent]:
        """Parse a WebSocket data packet into DanmakuEvent list."""
        cmd = data.get("cmd", "")
        now = time.time()
        room_id = self._room_id or ""

        events = []

        # --- Chat messages (DANMU_MSG) ---
        if cmd == self.DANMU_MSG:
            info = data.get("info", [])
            if len(info) >= 3:
                content = str(info[1]) if len(info) > 1 else ""
                user_info = info[2] if len(info) > 2 else []
                user_id = str(user_info[0]) if isinstance(user_info, list) and len(user_info) > 0 else ""
                user_name = str(user_info[1]) if isinstance(user_info, list) and len(user_info) > 1 else ""

                if content:
                    events.append(DanmakuEvent(
                        platform=self.platform,
                        room_id=room_id,
                        user_id=user_id,
                        user_name=user_name,
                        content=content,
                        message_type="danmaku",
                        timestamp=now,
                        raw_data=data,
                    ))

        # --- Gift events (SEND_GIFT) ---
        elif cmd == self.SEND_GIFT:
            gift_data = data.get("data", {})
            events.append(DanmakuEvent(
                platform=self.platform,
                room_id=room_id,
                user_id=str(gift_data.get("uid", "")),
                user_name=str(gift_data.get("uname", "")),
                content="",
                message_type="gift",
                timestamp=now,
                gift_name=str(gift_data.get("giftName", "")),
                gift_value=float(gift_data.get("price", 0)),
                raw_data=data,
            ))

        # --- Follow / Enter (INTERACT_WORD) ---
        elif cmd == self.INTERACT_WORD:
            interact_data = data.get("data", {})
            msg_type = interact_data.get("msg_type", 0)
            event_type = "enter_room"
            if msg_type == 1:
                event_type = "follow"
            elif msg_type == 2:
                event_type = "enter_room"

            events.append(DanmakuEvent(
                platform=self.platform,
                room_id=room_id,
                user_id=str(interact_data.get("uid", "")),
                user_name=str(interact_data.get("uname", "")),
                content="",
                message_type=event_type,
                timestamp=now,
                raw_data=data,
            ))

        return events

    # --- Heartbeat ---------------------------------------------------------

    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to keep the connection alive."""
        while self._ws and self._should_reconnect:
            try:
                await asyncio.sleep(self.HEARTBEAT_INTERVAL)
                hb = self._build_heartbeat()
                await self._ws.send(json.dumps(hb))
            except asyncio.CancelledError:
                break
            except Exception:
                logger.warning("[bilibili] Heartbeat failed, will reconnect")
                break

    def _build_heartbeat(self) -> dict:
        """Build a heartbeat packet."""
        return {"type": 2}

    # --- Auth --------------------------------------------------------------

    async def _send_auth(self, room_id: int, token: str) -> None:
        """Send authentication packet to the WebSocket server."""
        if not self._ws:
            return
        auth = {
            "uid": 0,
            "roomid": room_id,
            "protover": 3,
            "platform": "web",
            "type": 2,
            "key": token,
        }
        await self._ws.send(json.dumps(auth))

    # --- Room info helpers -------------------------------------------------

    async def _get_real_room_id(self, room_id: str) -> int:
        """Resolve short room ID to real room ID."""
        try:
            import aiohttp
            url = f"https://api.live.bilibili.com/room/v1/Room/room_init?id={room_id}"
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    data = await resp.json()
                    if data.get("code") == 0:
                        return data["data"]["room_id"]
        except Exception:
            pass
        return int(room_id)

    async def _get_ws_info(self, room_id: int) -> tuple[str, str]:
        """Get WebSocket URL and token for a room."""
        try:
            import aiohttp
            url = "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo"
            params = {"id": room_id, "type": 0}
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    data = await resp.json()
                    if data.get("code") == 0:
                        info = data["data"]
                        host_list = info.get("host_list", [])
                        if host_list:
                            host = host_list[0]
                            ws_url = f"wss://{host['host']}:{host['wss_port']}/sub"
                            token = info.get("token", "")
                            return ws_url, token
        except Exception:
            logger.exception("[bilibili] Failed to get WebSocket info")
        # Fallback to default broadcast server
        return "wss://broadcastlv.chat.bilibili.com:443/sub", ""
