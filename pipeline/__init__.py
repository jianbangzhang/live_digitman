"""Pipeline orchestrator — wires danmaku → filter → LLM → filter → TTS → render."""

from event_bus.pipeline import PipelineOrchestrator

__all__ = [
    "PipelineOrchestrator",
]
