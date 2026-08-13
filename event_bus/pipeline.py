"""
Pipeline orchestrator — wires together all stages of the livestream pipeline.

The orchestrator subscribes to events on the event bus and coordinates
the flow of data between danmaku → filter → LLM → filter → TTS → render.

Supports two modes:
1. danmaku mode: Wait for viewer messages → LLM response
2. script mode: Loop through pre-configured scripts → intersperse danmaku replies
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from event_bus.event_bus import EventBus
from event_bus.events import DanmakuEvent, EventType, FilterResult, PipelineEvent

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Orchestrates the full livestream pipeline.

    The pipeline flow:
      DanmakuEvent → Input Filter → LLM Prompt → LLM Stream →
      Output Filter → TTS → Avatar Render

    Each stage publishes events on the bus so external modules
    (like the admin panel) can monitor progress.
    """

    def __init__(
        self,
        event_bus: EventBus,
        input_filter: Any = None,     # BaseContentFilter instance
        output_filter: Any = None,    # BaseContentFilter instance
        llm: Any = None,              # BaseLLM instance
        persona_manager: Any = None,  # PersonaManager instance
        context_memory: Any = None,   # ContextMemory instance
        avatar: Any = None,           # BaseReal / BaseAvatar instance
        gift_mode: str = "auto_thanks",
        max_concurrent: int = 3,
    ):
        self._bus = event_bus
        self._input_filter = input_filter
        self._output_filter = output_filter
        self._llm = llm
        self._persona_manager = persona_manager
        self._context_memory = context_memory
        self._avatar = avatar
        self._gift_mode = gift_mode
        self._max_concurrent = max_concurrent

        self._running = False
        self._worker_task: asyncio.Task | None = None
        self._semaphore = asyncio.Semaphore(max_concurrent)

        # Stats
        self._danmaku_count = 0
        self._reply_count = 0
        self._blocked_input_count = 0
        self._blocked_output_count = 0
        self._start_time: float | None = None

    # -- Lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        """Start the pipeline: subscribe to events and begin processing."""
        if self._running:
            return

        self._running = True
        self._start_time = time.time()

        # Subscribe to danmaku events
        self._bus.subscribe(EventType.DANMAKU_RECEIVED, self._on_danmaku)

        logger.info("Pipeline orchestrator started.")
        await self._bus.publish(EventType.SYSTEM_HEARTBEAT, {
            "message": "Pipeline started",
            "mode": "danmaku",
        })

    async def stop(self) -> None:
        """Stop the pipeline gracefully."""
        if not self._running:
            return

        self._running = False

        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

        self._bus.unsubscribe(EventType.DANMAKU_RECEIVED, self._on_danmaku)

        logger.info("Pipeline orchestrator stopped.")
        await self._bus.publish(EventType.SYSTEM_HEARTBEAT, {
            "message": "Pipeline stopped",
        })

    # -- Event handlers -----------------------------------------------------

    async def _on_danmaku(self, event: PipelineEvent) -> None:
        """Handle an incoming danmaku event from the bus."""
        if not self._running:
            return

        danmaku = DanmakuEvent(**event.data) if isinstance(event.data, dict) else event.data
        self._danmaku_count += 1

        # Route by message type
        if danmaku.is_chat:
            asyncio.create_task(self._process_chat(danmaku, event.trace_id))
        elif danmaku.is_gift:
            asyncio.create_task(self._process_gift(danmaku, event.trace_id))
        else:
            # follow / enter_room — log only
            logger.info(
                f"[{danmaku.platform}] {danmaku.message_type}: "
                f"{danmaku.user_name} in room {danmaku.room_id}"
            )

    async def _process_chat(self, danmaku: DanmakuEvent, trace_id: str) -> None:
        """Full pipeline for a chat danmaku."""
        async with self._semaphore:
            try:
                # --- Stage 1: Input Filter ---
                if self._input_filter:
                    result: FilterResult = self._input_filter.check(danmaku.content)
                    await self._bus.publish(EventType.DANMAKU_FILTERED, {
                        "trace_id": trace_id,
                        "user_id": danmaku.user_id,
                        "content": danmaku.content,
                        "blocked": result.blocked,
                        "matched_rule": result.matched_rule,
                    })
                    if result.blocked:
                        self._blocked_input_count += 1
                        logger.info(f"Input blocked: {danmaku.content[:50]}")
                        return

                # --- Stage 2: Build LLM context ---
                system_prompt = ""
                if self._persona_manager:
                    system_prompt = self._persona_manager.get_system_prompt()

                messages = []
                if self._context_memory:
                    history = self._context_memory.get_context(
                        danmaku.user_id, max_tokens=2000
                    )
                    messages.extend(history)

                user_msg = danmaku.content
                if danmaku.user_name:
                    user_msg = f"[{danmaku.user_name}]: {danmaku.content}"
                messages.append({"role": "user", "content": user_msg})

                await self._bus.publish(EventType.LLM_PROMPT_READY, {
                    "trace_id": trace_id,
                    "user_id": danmaku.user_id,
                    "message_count": len(messages),
                })

                # --- Stage 3: LLM Generation ---
                if not self._llm:
                    logger.warning("No LLM configured, skipping response.")
                    return

                full_response = ""
                async for chunk in self._llm.chat_stream(
                    messages, system_prompt=system_prompt
                ):
                    full_response += chunk
                    await self._bus.publish(EventType.LLM_RESPONSE_CHUNK, {
                        "trace_id": trace_id,
                        "chunk": chunk,
                    })

                if not full_response.strip():
                    logger.debug("Empty LLM response, skipping.")
                    return

                # --- Stage 4: Sentence splitting & Output Filter ---
                sentences = self._split_sentences(full_response)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    if self._output_filter:
                        result: FilterResult = self._output_filter.check(sentence)
                        await self._bus.publish(EventType.LLM_RESPONSE_FILTERED, {
                            "trace_id": trace_id,
                            "sentence": sentence,
                            "blocked": result.blocked,
                            "modified_text": result.modified_text,
                        })
                        if result.blocked:
                            self._blocked_output_count += 1
                            if result.modified_text:
                                sentence = result.modified_text
                            else:
                                continue  # Skip this sentence entirely

                    await self._bus.publish(EventType.LLM_SENTENCE_READY, {
                        "trace_id": trace_id,
                        "sentence": sentence,
                    })

                    # --- Stage 5: Send to Avatar (TTS → Render) ---
                    if self._avatar:
                        await self._bus.publish(EventType.TTS_SYNTHESIS_START, {
                            "trace_id": trace_id,
                            "text": sentence,
                        })
                        # The avatar handles TTS + rendering internally
                        self._avatar.put_msg_txt(sentence)
                        await self._bus.publish(EventType.AVATAR_START_SPEAK, {
                            "trace_id": trace_id,
                        })

                    self._reply_count += 1

                # Update context memory
                if self._context_memory:
                    self._context_memory.add(
                        danmaku.user_id, "user", danmaku.content
                    )
                    self._context_memory.add(
                        danmaku.user_id, "assistant", full_response
                    )

            except Exception:
                logger.exception(
                    f"Error processing danmaku (trace_id={trace_id}): "
                    f"{danmaku.content[:50]}"
                )

    async def _process_gift(self, danmaku: DanmakuEvent, trace_id: str) -> None:
        """Handle gift events."""
        if self._gift_mode == "ignore":
            return

        if self._gift_mode == "auto_thanks":
            gift_name = danmaku.gift_name or "礼物"
            thanks = f"感谢 {danmaku.user_name} 送的{gift_name}！"
            if self._avatar:
                self._avatar.put_msg_txt(thanks)
            logger.info(f"Auto thanks: {thanks}")
            self._reply_count += 1

    # -- Helpers ------------------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """
        Split text into sentences by Chinese/English punctuation.

        Punctuation characters: 。！？.!?；;
        Handles ellipsis and quotation marks gracefully.
        """
        PUNCTUATION = set(",.!;:，。！？：；.!?;")
        MIN_LENGTH = 10

        sentences = []
        buffer = ""
        for char in text:
            buffer += char
            if char in PUNCTUATION and len(buffer) >= MIN_LENGTH:
                sentences.append(buffer)
                buffer = ""
        if buffer.strip():
            sentences.append(buffer)
        return sentences

    # -- Stats --------------------------------------------------------------

    @property
    def stats(self) -> dict[str, Any]:
        """Pipeline runtime statistics."""
        uptime = time.time() - self._start_time if self._start_time else 0
        return {
            "running": self._running,
            "uptime_seconds": round(uptime, 1),
            "danmaku_total": self._danmaku_count,
            "reply_total": self._reply_count,
            "blocked_input": self._blocked_input_count,
            "blocked_output": self._blocked_output_count,
            "danmaku_per_minute": round(
                self._danmaku_count / max(uptime, 1) * 60, 1
            ),
        }
