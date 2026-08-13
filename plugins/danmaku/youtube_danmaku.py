"""
YouTube Live Chat collector.

Uses the YouTube Data API v3 for live chat messages.
Requires a Google Cloud API key with YouTube Data API enabled.

Alternative: Uses pytchat library which scrapes the live chat
without needing an API key (but may be less reliable).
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


@register(PluginType.DANMAKU, "youtube")
class YouTubeCollector(BaseDanmakuCollector):
    """
    YouTube Live Chat collector.

    Two modes (auto-selected):
    1. pytchat: No API key needed, scrapes chat via web (preferred)
    2. YouTube Data API v3: Requires API key, more reliable
    """

    platform = "youtube"
    POLL_INTERVAL = 1.0         # Poll interval for chat messages
    LIVECHAT_PAGE_SIZE = 200    # Max messages per API page

    def __init__(self, **kwargs):
        super().__init__()
        self._pytchat: Any = None
        self._api_key: str | None = None
        self._live_chat_id: str | None = None
        self._listen_task: asyncio.Task | None = None
        self._should_reconnect = True
        self._retry_count = 0
        self._seen_ids: set[str] = set()  # Dedup message IDs
        self._use_api = False

    async def connect(self, room_id: str, credentials: dict[str, Any] | None = None) -> bool:
        """
        Connect to a YouTube live stream.

        Args:
            room_id: YouTube video ID or live chat ID.
            credentials: {"api_key": "YOUR_GOOGLE_API_KEY"}
                         or {} to use pytchat (no key needed).
        """
        self._room_id = room_id
        self._set_status(CollectorStatus.CONNECTING)
        self._should_reconnect = True
        self._retry_count = 0

        try:
            if credentials and credentials.get("api_key"):
                self._api_key = credentials["api_key"]
                self._use_api = True
                self._live_chat_id = await self._get_live_chat_id(room_id)
                if not self._live_chat_id:
                    logger.warning(
                        "[youtube] Could not get live chat ID, falling back to pytchat"
                    )
                    self._use_api = False
            else:
                self._use_api = False

            if not self._use_api:
                # Use pytchat for scraping
                await self._init_pytchat(room_id)

            self._set_status(CollectorStatus.CONNECTED)
            logger.info(f"[youtube] Connected to video {room_id}")
            return True

        except Exception:
            logger.exception(f"[youtube] Connection failed for {room_id}")
            self._set_status(CollectorStatus.ERROR)
            return False

    async def disconnect(self) -> None:
        """Disconnect from YouTube chat."""
        self._should_reconnect = False
        if self._listen_task and not self._listen_task.done():
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
        self._pytchat = None
        self._set_status(CollectorStatus.DISCONNECTED)

    async def listen(self, callback: Callback | None = None) -> None:
        """Start listening for YouTube live chat messages."""
        if callback:
            self.on_message(callback)

        if self._use_api:
            self._listen_task = asyncio.create_task(self._api_poll_loop())
        else:
            self._listen_task = asyncio.create_task(self._pytchat_poll_loop())

    # --- pytchat mode ------------------------------------------------------

    async def _init_pytchat(self, video_id: str) -> None:
        """Initialize pytchat for scraping chat."""
        try:
            import pytchat
            self._pytchat = pytchat.create(video_id=video_id)
        except ImportError:
            logger.warning(
                "[youtube] pytchat not installed. "
                "Install with: pip install pytchat"
            )
            self._pytchat = None

    async def _pytchat_poll_loop(self) -> None:
        """Poll pytchat for new messages."""
        while self._should_reconnect:
            try:
                if not self._pytchat:
                    await asyncio.sleep(self.POLL_INTERVAL)
                    continue

                chat_data = self._pytchat.get()
                if chat_data and chat_data.items:
                    room_id = self._room_id or ""
                    for item in chat_data.items:
                        msg_id = item.id or ""
                        if msg_id in self._seen_ids:
                            continue
                        self._seen_ids.add(msg_id)

                        event = DanmakuEvent(
                            platform=self.platform,
                            room_id=room_id,
                            user_id=item.author.channelId or "",
                            user_name=item.author.name or "",
                            content=item.message or "",
                            message_type=self._classify_youtube_message(item),
                            timestamp=item.timestamp / 1_000_000
                            if item.timestamp else time.time(),
                            raw_data={"type": item.type, "id": msg_id},
                        )
                        await self._enqueue(event)
                        await self._dispatch(event)

                await asyncio.sleep(self.POLL_INTERVAL)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("[youtube] pytchat poll error")
                self._retry_count += 1
                if self._retry_count > self.max_retries:
                    break
                await asyncio.sleep(self.retry_delay)

    # --- API mode ----------------------------------------------------------

    async def _get_live_chat_id(self, video_id: str) -> str | None:
        """Get the liveChatId from a video ID via YouTube Data API."""
        if not self._api_key:
            return None

        try:
            import aiohttp
            url = "https://www.googleapis.com/youtube/v3/videos"
            params = {
                "part": "liveStreamingDetails",
                "id": video_id,
                "key": self._api_key,
            }
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    data = await resp.json()
                    items = data.get("items", [])
                    if items:
                        details = items[0].get("liveStreamingDetails", {})
                        return details.get("activeLiveChatId")
        except Exception:
            logger.exception("[youtube] API error getting live chat ID")
        return None

    async def _api_poll_loop(self) -> None:
        """Poll YouTube Data API for live chat messages."""
        next_page_token: str | None = None
        room_id = self._room_id or ""

        while self._should_reconnect:
            try:
                if not self._live_chat_id or not self._api_key:
                    await asyncio.sleep(self.POLL_INTERVAL)
                    continue

                import aiohttp
                url = "https://www.googleapis.com/youtube/v3/liveChat/messages"
                params = {
                    "liveChatId": self._live_chat_id,
                    "part": "snippet,authorDetails",
                    "maxResults": self.LIVECHAT_PAGE_SIZE,
                    "key": self._api_key,
                }
                if next_page_token:
                    params["pageToken"] = next_page_token

                async with aiohttp.ClientSession() as session:
                    async with session.get(url, params=params) as resp:
                        data = await resp.json()

                next_page_token = data.get("nextPageToken")
                polling_interval = data.get("pollingIntervalMillis", 1000) / 1000

                for item in data.get("items", []):
                    msg_id = item.get("id", "")
                    if msg_id in self._seen_ids:
                        continue
                    self._seen_ids.add(msg_id)

                    snippet = item.get("snippet", {})
                    author = item.get("authorDetails", {})

                    msg_type = snippet.get("type", "")
                    content = ""
                    if msg_type == "textMessageEvent":
                        content = snippet.get("textMessageDetails", {}).get(
                            "messageText", ""
                        )
                    elif msg_type == "superChatEvent":
                        sc = snippet.get("superChatDetails", {})
                        content = sc.get("userComment", "")

                    if content:
                        event = DanmakuEvent(
                            platform=self.platform,
                            room_id=room_id,
                            user_id=author.get("channelId", ""),
                            user_name=author.get("displayName", ""),
                            content=content,
                            message_type=self._classify_youtube_type(msg_type),
                            timestamp=time.time(),
                            raw_data={"type": msg_type, "id": msg_id},
                        )
                        await self._enqueue(event)
                        await self._dispatch(event)

                await asyncio.sleep(polling_interval or self.POLL_INTERVAL)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("[youtube] API poll error")
                self._retry_count += 1
                if self._retry_count > self.max_retries:
                    break
                await asyncio.sleep(self.retry_delay)

    # --- Helpers -----------------------------------------------------------

    @staticmethod
    def _classify_youtube_message(item: Any) -> str:
        """Classify a pytchat item into a message type."""
        item_type = getattr(item, "type", "")
        if item_type in ("superChat", "superSticker"):
            return "super_chat"
        elif item_type == "newSponsor":
            return "subscribe"
        return "danmaku"

    @staticmethod
    def _classify_youtube_type(msg_type: str) -> str:
        """Classify a YouTube API message type."""
        if msg_type == "superChatEvent":
            return "super_chat"
        elif msg_type == "superStickerEvent":
            return "super_chat"
        elif msg_type == "newSponsorEvent":
            return "subscribe"
        return "danmaku"
