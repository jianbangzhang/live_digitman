"""
Event bus — decouples danmaku/LLM/filter/TTS/render module communication.

All modules communicate exclusively through the event bus rather than
directly calling each other. This enables independent development,
testing, and replacement of any module without affecting others.
"""

from event_bus.events import DanmakuEvent, EventType, FilterResult, PipelineEvent
from event_bus.event_bus import EventBus
from event_bus.pipeline import PipelineOrchestrator

__all__ = [
    "DanmakuEvent",
    "EventType",
    "FilterResult",
    "PipelineEvent",
    "EventBus",
    "PipelineOrchestrator",
]
