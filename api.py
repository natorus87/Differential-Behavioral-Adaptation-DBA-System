"""
DBA System – FastAPI Backend

REST endpoints + WebSocket streaming chat.
All endpoints are async. Config supports hot-reload via POST /config.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

import os

from dba.config import DBAConfig
from dba.dba_agent import DBAAgent

# ─── App lifecycle ────────────────────────────────────────────────────────────

_config = DBAConfig(
    db_path=os.environ.get("DBA_DB_PATH", "./dba_metadata.db"),
    chroma_host=os.environ.get("CHROMA_HOST", "localhost"),
    chroma_port=int(os.environ.get("CHROMA_PORT", "8000")),
    llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
    llm_model=os.environ.get("LLM_MODEL", "qwen2.5:3b"),
    distiller_model=os.environ.get("DISTILLER_MODEL", "qwen2.5:7b"),
    embedding_model=os.environ.get("EMBEDDING_MODEL", "nomic-embed-text"),
)
_agent: DBAAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    _agent = DBAAgent(_config)
    await _agent.initialize()
    yield
    if _agent:
        await _agent.shutdown()


app = FastAPI(title="DBA System API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_agent() -> DBAAgent:
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    return _agent


# ─── Pydantic schemas ─────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    conversation_id: str
    user_id: str = "anonymous"


class ChatResponse(BaseModel):
    response: str
    episode_id: str
    tool_calls_made: list[dict]
    tokens_used: int
    prompt_version_id: str


class FeedbackRequest(BaseModel):
    episode_id: str
    feedback: str
    type: str  # "positive" | "negative" | "correction"
    user_id: str = "anonymous"


class FeedbackResponse(BaseModel):
    rule_created: bool
    rule_id: str | None = None
    conflicts_detected: int = 0
    safety_rejected: bool = False
    validation_rejected: bool = False
    reason: str = "OK"


class ConflictResolveRequest(BaseModel):
    resolution_rule_id: str


class UserMemoryUpsertRequest(BaseModel):
    key: str
    value: str


class ConfigUpdateRequest(BaseModel):
    config: dict


# ─── Chat endpoints ───────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    logger.debug(f"[POST /chat] user_id={req.user_id!r} conv={req.conversation_id!r} msg={req.message[:60]!r}")
    agent = get_agent()
    result = await agent.chat(req.message, req.conversation_id, req.user_id)
    return ChatResponse(**result)


class NewConversationRequest(BaseModel):
    user_id: str = "anonymous"


@app.post("/conversations/new")
async def new_conversation(req: NewConversationRequest = NewConversationRequest()):
    agent = get_agent()
    conv_id = await agent.new_conversation(req.user_id)
    return {"conversation_id": conv_id}


@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest):
    agent = get_agent()
    result = await agent.submit_feedback(
        episode_id=req.episode_id,
        feedback=req.feedback,
        feedback_type=req.type,
        user_id=req.user_id,
    )
    return FeedbackResponse(**result)


# ─── WebSocket streaming chat ─────────────────────────────────────────────────

@app.websocket("/ws/chat/{conversation_id}")
async def ws_chat(websocket: WebSocket, conversation_id: str):
    """
    Streaming chat via WebSocket.
    Client sends: {"message": "...", "user_id": "..."}
    Server streams: {"type": "thinking"|"tool_call"|"token"|"done"|"error", "data": ...}
    """
    await websocket.accept()
    agent = get_agent()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "data": "Invalid JSON"})
                continue

            user_input = msg.get("message", "")
            user_id = msg.get("user_id", "anonymous")

            if not user_input:
                continue

            try:
                async for event in agent.chat_stream(user_input, conversation_id, user_id):
                    await websocket.send_json(event)
            except Exception as exc:
                logger.error(f"WS chat stream error: {exc}")
                await websocket.send_json({"type": "error", "data": str(exc)})

    except WebSocketDisconnect:
        logger.debug(f"WebSocket disconnected: {conversation_id}")


# ─── Rules endpoints ──────────────────────────────────────────────────────────

@app.get("/rules")
async def list_rules(
    tier: str | None = None,
    scope: str | None = None,
    tags: str | None = None,  # comma-separated
    min_confidence: float | None = None,
):
    agent = get_agent()
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
    rules = await agent._rule_store.get_rules_filtered(
        tier=tier,
        scope=scope,
        tags=tag_list,
        min_confidence=min_confidence,
    )
    return [_rule_to_dict(r) for r in rules]


@app.get("/rules/conflicts")
async def list_conflicts():
    agent = get_agent()
    conflicts = await agent._rule_store.get_pending_conflicts()
    return [_conflict_to_dict(c) for c in conflicts]


@app.get("/rules/{rule_id}")
async def get_rule(rule_id: str):
    agent = get_agent()
    rule = await agent._rule_store.get_rule(rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail="Rule not found")
    return _rule_to_dict(rule)


@app.delete("/rules/{rule_id}")
async def archive_rule(rule_id: str):
    agent = get_agent()
    rule = await agent._rule_store.get_rule(rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail="Rule not found")
    await agent._rule_store.archive_rule(rule_id)
    return {"archived": True, "rule_id": rule_id}


@app.post("/rules/conflicts/{conflict_id}/resolve")
async def resolve_conflict(conflict_id: str, req: ConflictResolveRequest):
    agent = get_agent()
    await agent._rule_store.resolve_conflict(conflict_id, req.resolution_rule_id)
    return {"resolved": True, "conflict_id": conflict_id}


@app.post("/rules/conflicts/{conflict_id}/ignore")
async def ignore_conflict(conflict_id: str):
    agent = get_agent()
    await agent._rule_store.ignore_conflict(conflict_id)
    return {"ignored": True, "conflict_id": conflict_id}


# ─── Compiled Prompt endpoints ────────────────────────────────────────────────

@app.get("/compiled-prompt")
async def get_compiled_prompt():
    agent = get_agent()
    version = await agent._compiler.get_current_version()
    if version is None:
        return {"version_id": None, "content": "", "token_count": 0}
    return {
        "version_id": version.version_id,
        "created_at": version.created_at.isoformat(),
        "content": version.content,
        "token_count": version.token_count,
        "source_rule_count": len(version.source_rule_ids),
    }


@app.get("/compiled-prompt/history")
async def get_compiled_prompt_history():
    agent = get_agent()
    versions = await agent._rule_store.get_all_compiled_versions()
    return [
        {
            "version_id": v.version_id,
            "created_at": v.created_at.isoformat(),
            "token_count": v.token_count,
            "source_rule_count": len(v.source_rule_ids),
            "superseded_by": v.superseded_by,
        }
        for v in versions
    ]


@app.post("/compiled-prompt/rollback/{version_id}")
async def rollback_compiled_prompt(version_id: str):
    agent = get_agent()
    try:
        await agent._compiler.rollback_to(version_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"rolled_back_to": version_id}


@app.post("/compile")
async def manual_compile():
    agent = get_agent()
    version = await agent._compiler.compile()
    return {
        "version_id": version.version_id,
        "token_count": version.token_count,
        "source_rule_count": len(version.source_rule_ids),
    }


# ─── System endpoints ─────────────────────────────────────────────────────────

@app.get("/stats")
async def get_stats():
    agent = get_agent()
    return await agent.get_stats()


@app.get("/config")
async def get_config():
    return _config.to_dict()


@app.post("/config")
async def update_config(req: ConfigUpdateRequest):
    global _config
    old_config = _config
    try:
        new_config = DBAConfig.from_dict(req.config)
        _config = new_config
        agent = get_agent()
        agent.update_config(new_config)
        return {"updated": True}
    except Exception as exc:
        _config = old_config  # revert on failure
        raise HTTPException(status_code=400, detail=f"Config update failed: {exc}")


@app.post("/admin/repair")
async def admin_repair():
    agent = get_agent()
    repaired = await agent._rule_store.repair_pending_writes()
    return {"repaired_count": repaired}


# ─── User Memory endpoints ────────────────────────────────────────────────────

@app.get("/users/{user_id}/memory")
async def get_user_memory(user_id: str):
    agent = get_agent()
    profile = await agent._user_memory.get_profile(user_id)
    return profile


@app.post("/users/{user_id}/memory")
async def upsert_user_memory(user_id: str, req: UserMemoryUpsertRequest):
    agent = get_agent()
    await agent._user_memory.upsert(user_id, req.key, req.value, source="explicit", confidence=1.0)
    return {"upserted": True, "key": req.key}


@app.delete("/users/{user_id}/memory/{key}")
async def delete_user_memory(user_id: str, key: str):
    agent = get_agent()
    await agent._user_memory.delete(user_id, key)
    return {"deleted": True, "key": key}


@app.delete("/users/{user_id}/memory")
async def delete_all_user_memory(user_id: str):
    agent = get_agent()
    await agent._user_memory.delete_all(user_id)
    return {"deleted_all": True, "user_id": user_id}


@app.get("/users/{user_id}/memory/history")
async def get_user_memory_history(user_id: str):
    agent = get_agent()
    entries = await agent._user_memory.get_all_entries(user_id)
    return [
        {
            "id": e.id,
            "key": e.key,
            "value": e.value,
            "source": e.source,
            "confidence": e.confidence,
            "created_at": e.created_at.isoformat(),
            "updated_at": e.updated_at.isoformat(),
            "last_used": e.last_used.isoformat(),
        }
        for e in entries
    ]


# ─── Serialization helpers ────────────────────────────────────────────────────

def _rule_to_dict(rule) -> dict:
    return {
        "id": rule.id,
        "created_at": rule.created_at.isoformat(),
        "last_accessed": rule.last_accessed.isoformat(),
        "trigger_pattern": rule.trigger_pattern,
        "rule_text": rule.rule_text,
        "source_episode_id": rule.source_episode_id,
        "pos_count": rule.pos_count,
        "neg_count": rule.neg_count,
        "confidence": rule.confidence,
        "tier": rule.tier,
        "hot_score": rule.hot_score,
        "access_count": rule.access_count,
        "contradicts": rule.contradicts,
        "scope": rule.scope,
        "tags": rule.tags,
    }


def _conflict_to_dict(conflict) -> dict:
    return {
        "id": conflict.id,
        "detected_at": conflict.detected_at.isoformat(),
        "rule_a_id": conflict.rule_a_id,
        "rule_b_id": conflict.rule_b_id,
        "overlap_score": conflict.overlap_score,
        "status": conflict.status,
        "resolution_rule_id": conflict.resolution_rule_id,
        "detection_stage": conflict.detection_stage,
        "reason": conflict.reason,
    }
