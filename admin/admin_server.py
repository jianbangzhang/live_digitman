"""
Admin web panel — FastAPI-based management backend.

Provides REST API for:
- System status & health monitoring
- Persona CRUD management
- Sensitive word list management
- Livestream start/stop control
- LLM provider configuration
- Render backend switching
- Real-time danmaku stream (SSE)

Routes:
    GET  /admin/api/status           System status
    GET  /admin/api/health           Health check with GPU info
    GET  /admin/api/llm/config       LLM configuration
    POST /admin/api/llm/config       Update LLM config
    GET  /admin/api/personas         List personas
    POST /admin/api/personas         Create/update persona
    PUT  /admin/api/personas/{id}    Update persona
    DELETE /admin/api/personas/{id}  Delete persona
    POST /admin/api/personas/{id}/activate  Activate persona
    GET  /admin/api/wordlist         Get wordlist content
    POST /admin/api/wordlist         Update wordlist
    POST /admin/api/livestream/start  Start livestream
    POST /admin/api/livestream/stop   Stop livestream
    GET  /admin/api/livestream/status Livestream status
    GET  /admin/api/monitor           System monitoring
    GET  /admin/api/danmaku/stream    SSE danmaku stream
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

# API response helper
def ok(data: Any = None) -> dict:
    return {"code": 0, "data": data}

def err(msg: str, code: int = -1) -> dict:
    return {"code": code, "msg": msg}


class AdminServer:
    """
    Admin panel server.

    Attaches to the main aiohttp app (LiveTalking) or runs standalone
    via FastAPI for the management UI.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8010,
        static_dir: str | Path = "admin/static",
    ):
        self._host = host
        self._port = port
        self._static_dir = Path(static_dir)

        # References to system components (injected after creation)
        self._pipeline: Any = None
        self._persona_manager: Any = None
        self._content_filter: Any = None
        self._llm: Any = None
        self._danmaku_collector: Any = None
        self._avatar: Any = None
        self._event_bus: Any = None
        self._llm_config: dict[str, Any] = {}

    def wire(
        self,
        pipeline: Any = None,
        persona_manager: Any = None,
        content_filter: Any = None,
        llm: Any = None,
        danmaku_collector: Any = None,
        avatar: Any = None,
        event_bus: Any = None,
        llm_config: dict[str, Any] | None = None,
    ) -> None:
        """Inject system components for the API handlers to use."""
        self._pipeline = pipeline
        self._persona_manager = persona_manager
        self._content_filter = content_filter
        self._llm = llm
        self._danmaku_collector = danmaku_collector
        self._avatar = avatar
        self._event_bus = event_bus
        self._llm_config = llm_config or {}

    # --- Status / Health ---------------------------------------------------

    async def get_status(self) -> dict:
        """System status overview."""
        pipeline_stats = self._pipeline.stats if self._pipeline else {}
        danmaku_status = "disconnected"
        if self._danmaku_collector:
            danmaku_status = self._danmaku_collector.status.value

        return ok({
            "pipeline": pipeline_stats,
            "danmaku": {
                "status": danmaku_status,
                "room_id": getattr(self._danmaku_collector, "room_id", ""),
                "queue_size": getattr(self._danmaku_collector, "queue_size", 0),
            },
            "persona": {
                "active": self._persona_manager.active.name if self._persona_manager else "",
                "count": len(self._persona_manager.list_all()) if self._persona_manager else 0,
            },
            "filter": self._content_filter.stats if self._content_filter else {},
            "uptime": pipeline_stats.get("uptime_seconds", 0),
        })

    async def get_health(self) -> dict:
        """Health check with GPU info."""
        health = {
            "status": "ok",
            "timestamp": time.time(),
            "gpu": {},
        }
        try:
            import torch
            if torch.cuda.is_available():
                health["gpu"] = {
                    "available": True,
                    "count": torch.cuda.device_count(),
                    "name": torch.cuda.get_device_name(0),
                    "memory_used": round(torch.cuda.memory_allocated(0) / 1024**3, 1),
                    "memory_total": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1),
                }
            else:
                health["gpu"]["available"] = False
        except ImportError:
            health["gpu"]["available"] = False

        # LLM health
        if self._llm:
            try:
                health["llm"] = await self._llm.health_check()
            except Exception:
                health["llm"] = False

        return ok(health)

    # --- LLM Config --------------------------------------------------------

    async def get_llm_config(self) -> dict:
        """Get current LLM configuration."""
        config = {}
        if self._llm and hasattr(self._llm, "info"):
            config = self._llm.info
        config.update(self._llm_config)
        return ok(config)

    async def update_llm_config(self, body: dict) -> dict:
        """Update LLM configuration (runtime, not persisted)."""
        self._llm_config.update(body)
        return ok(self._llm_config)

    # --- Persona -----------------------------------------------------------

    async def list_personas(self) -> dict:
        if not self._persona_manager:
            raise HTTPException(503, "Persona manager not available")
        return ok(self._persona_manager.list_all())

    async def get_persona(self) -> dict:
        if not self._persona_manager:
            raise HTTPException(503, "Persona manager not available")
        active = self._persona_manager.active
        return ok(active.to_dict() if active else None)

    async def create_persona(self, body: dict) -> dict:
        if not self._persona_manager:
            raise HTTPException(503, "Persona manager not available")
        name = body.get("name", "").strip()
        if not name:
            raise HTTPException(400, "Name is required")
        success = self._persona_manager.save_persona(body)
        if not success:
            raise HTTPException(500, "Failed to save persona")
        return ok({"message": "Persona saved"})

    async def update_persona(self, persona_id: str, body: dict) -> dict:
        if not self._persona_manager:
            raise HTTPException(503, "Persona manager not available")
        body["id"] = persona_id
        success = self._persona_manager.save_persona(body)
        if not success:
            raise HTTPException(500, "Failed to update persona")
        return ok({"message": f"Persona '{persona_id}' updated"})

    async def delete_persona(self, persona_id: str) -> dict:
        if not self._persona_manager:
            raise HTTPException(503, "Persona manager not available")
        success = self._persona_manager.delete_persona(persona_id)
        if not success:
            raise HTTPException(500, "Failed to delete persona")
        return ok({"message": f"Persona '{persona_id}' deleted"})

    async def activate_persona(self, persona_id: str) -> dict:
        if not self._persona_manager:
            raise HTTPException(503, "Persona manager not available")
        success = self._persona_manager.activate(persona_id)
        if not success:
            raise HTTPException(400, f"Persona '{persona_id}' not found")
        # Reload LLM persona
        if self._llm and hasattr(self._llm, "reload_persona"):
            self._llm.reload_persona()
        return ok({"message": f"Persona '{persona_id}' activated"})

    # --- Wordlist ----------------------------------------------------------

    async def get_wordlist(self) -> dict:
        if not self._content_filter:
            raise HTTPException(503, "Content filter not available")
        wordlist_path = getattr(self._content_filter, "_wordlist_path", None)
        content = ""
        if wordlist_path and Path(wordlist_path).exists():
            content = Path(wordlist_path).read_text(encoding="utf-8")
        return ok({
            "content": content,
            "path": str(wordlist_path) if wordlist_path else "",
            "stats": self._content_filter.stats,
        })

    async def update_wordlist(self, body: dict) -> dict:
        if not self._content_filter:
            raise HTTPException(503, "Content filter not available")
        content = body.get("content", "")
        wordlist_path = getattr(self._content_filter, "_wordlist_path", None)
        if wordlist_path:
            Path(wordlist_path).write_text(content, encoding="utf-8")
            self._content_filter.reload()
            return ok({"message": "Wordlist updated and reloaded"})
        raise HTTPException(500, "Wordlist path not configured")

    # --- Livestream --------------------------------------------------------

    async def start_livestream(self, body: dict) -> dict:
        if not self._pipeline:
            raise HTTPException(503, "Pipeline not available")
        room_id = body.get("room_id", "")
        if not room_id:
            raise HTTPException(400, "room_id is required")

        # Connect danmaku
        if self._danmaku_collector:
            await self._danmaku_collector.connect(room_id)
            await self._danmaku_collector.listen()

        # Start pipeline
        await self._pipeline.start()

        return ok({"message": f"Livestream started for room {room_id}"})

    async def stop_livestream(self) -> dict:
        if not self._pipeline:
            raise HTTPException(503, "Pipeline not available")
        await self._pipeline.stop()
        if self._danmaku_collector:
            await self._danmaku_collector.disconnect()
        return ok({"message": "Livestream stopped"})

    # --- Monitoring --------------------------------------------------------

    async def get_monitor(self) -> dict:
        """System monitoring data."""
        import psutil
        return ok({
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "memory_percent": psutil.virtual_memory().percent,
            "pipeline": self._pipeline.stats if self._pipeline else {},
            "event_bus": self._event_bus.stats if self._event_bus else {},
        })


def create_admin_app(admin: AdminServer) -> FastAPI:
    """Create FastAPI app with all admin routes wired up."""

    app = FastAPI(title="Digital Human Livestream Admin", version="1.0.0")

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Routes ---

    @app.get("/admin/api/status")
    async def api_status():
        return await admin.get_status()

    @app.get("/admin/api/health")
    async def api_health():
        return await admin.get_health()

    @app.get("/admin/api/llm/config")
    async def api_llm_config():
        return await admin.get_llm_config()

    @app.post("/admin/api/llm/config")
    async def api_llm_update(request: Request):
        body = await request.json()
        return await admin.update_llm_config(body)

    # Persona CRUD
    @app.get("/admin/api/personas")
    async def api_list_personas():
        return await admin.list_personas()

    @app.get("/admin/api/persona")
    async def api_get_persona():
        return await admin.get_persona()

    @app.post("/admin/api/persona")
    async def api_create_persona(request: Request):
        body = await request.json()
        return await admin.create_persona(body)

    @app.put("/admin/api/personas/{persona_id}")
    async def api_update_persona(persona_id: str, request: Request):
        body = await request.json()
        return await admin.update_persona(persona_id, body)

    @app.delete("/admin/api/personas/{persona_id}")
    async def api_delete_persona(persona_id: str):
        return await admin.delete_persona(persona_id)

    @app.post("/admin/api/personas/{persona_id}/activate")
    async def api_activate_persona(persona_id: str):
        return await admin.activate_persona(persona_id)

    # Wordlist
    @app.get("/admin/api/wordlist")
    async def api_get_wordlist():
        return await admin.get_wordlist()

    @app.post("/admin/api/wordlist")
    async def api_update_wordlist(request: Request):
        body = await request.json()
        return await admin.update_wordlist(body)

    # Livestream control
    @app.post("/admin/api/livestream/start")
    async def api_start_livestream(request: Request):
        body = await request.json()
        return await admin.start_livestream(body)

    @app.post("/admin/api/livestream/stop")
    async def api_stop_livestream():
        return await admin.stop_livestream()

    @app.get("/admin/api/livestream/status")
    async def api_livestream_status():
        return await admin.get_status()

    # Monitor
    @app.get("/admin/api/monitor")
    async def api_monitor():
        return await admin.get_monitor()

    # Serve static files
    static_dir = str(admin._static_dir)
    if Path(static_dir).exists():
        app.mount("/admin", StaticFiles(directory=static_dir, html=True), name="admin_static")

    return app
