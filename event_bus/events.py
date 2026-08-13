"""
Unified event type definitions.

All events flowing through the system use these data classes.
Every module produces and consumes events in these standard formats.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventType(str, Enum):
    """All event types in the system."""
    # Danmaku lifecycle
    DANMAKU_RECEIVED = "danmaku.received"
    DANMAKU_FILTERED = "danmaku.filtered"

    # LLM pipeline
    LLM_PROMPT_READY = "llm.prompt_ready"
    LLM_RESPONSE_CHUNK = "llm.response_chunk"
    LLM_SENTENCE_READY = "llm.sentence_ready"
    LLM_RESPONSE_FILTERED = "llm.response_filtered"

    # TTS
    TTS_SYNTHESIS_START = "tts.synthesis_start"
    TTS_AUDIO_READY = "tts.audio_ready"

    # Avatar / render
    AVATAR_START_SPEAK = "avatar.start_speak"
    AVATAR_SPEAK_DONE = "avatar.speak_done"
    AVATAR_IDLE = "avatar.idle"

    # System
    SYSTEM_ALERT = "system.alert"
    SYSTEM_HEARTBEAT = "system.heartbeat"


@dataclass
class DanmakuEvent:
    """Unified danmaku/chat event from any platform.

    All platform-specific collectors MUST normalize their output
    to this format before publishing to the event bus.
    """
    platform: str          # "bilibili" | "douyin" | "youtube" | "kuaishou" | "twitch"
    room_id: str           # Live room ID
    user_id: str           # Sender unique ID
    user_name: str         # Sender display name
    content: str           # Message text
    message_type: str      # "danmaku" | "gift" | "super_chat" | "subscribe" | "enter_room"
    timestamp: float       # Unix timestamp when received
    gift_name: str | None = None   # Gift name (if message_type == "gift")
    gift_value: float = 0.0        # Gift monetary value
    raw_data: dict[str, Any] = field(default_factory=dict)  # Platform-specific raw data

    @property
    def is_chat(self) -> bool:
        """Whether this event contains a chat message to respond to."""
        return self.message_type in ("danmaku", "super_chat")

    @property
    def is_gift(self) -> bool:
        """Whether this event is a gift."""
        return self.message_type == "gift"


@dataclass
class FilterResult:
    """Result of content filtering."""
    blocked: bool                    # Whether the text was blocked
    matched_rule: str | None = None  # Which rule was matched (if blocked)
    modified_text: str | None = None # Modified text (if action is "replace")
    action: str = "pass"             # "block" | "replace" | "pass"


@dataclass
class PipelineEvent:
    """Generic pipeline event carrying typed data."""
    event_type: EventType
    trace_id: str                    # UUID for end-to-end tracing
    timestamp: float                # Unix timestamp
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None        # Error message (if any)
