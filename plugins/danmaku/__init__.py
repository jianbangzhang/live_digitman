"""Danmaku collector plugins — auto-import to register all implementations."""

from plugins.danmaku.base_danmaku import (
    BaseDanmakuCollector,
    Callback,
    CollectorStatus,
    DanmakuEvent,
)

# Auto-register all platform implementations
from plugins.danmaku import bilibili_danmaku   # noqa: F401
from plugins.danmaku import douyin_danmaku     # noqa: F401
from plugins.danmaku import youtube_danmaku    # noqa: F401

__all__ = [
    "BaseDanmakuCollector",
    "DanmakuEvent",
    "CollectorStatus",
    "Callback",
]
