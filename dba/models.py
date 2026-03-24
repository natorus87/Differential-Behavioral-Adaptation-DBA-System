"""
DBA System – Data Models
All dataclasses used across the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Episode:
    """A single conversation turn with LLM response and user feedback."""

    id: str
    timestamp: datetime
    conversation_id: str
    user_input: str
    llm_response: str
    feedback: str
    feedback_type: str  # "negative" | "positive" | "correction"
    context_fingerprint: str
    tool_calls: list[dict]  # [{name, args, result, latency_ms, success}]
    applied_rule_ids: list[str]  # Which rules were injected during this turn
    compiled_prompt_version: str  # Which compiled prompt version was active
    model: str  # e.g. "qwen2.5:3b"
    temperature: float
    max_tokens: int


@dataclass
class BehavioralRule:
    """A learned behavioral rule with Beta-Binomial confidence tracking."""

    id: str
    created_at: datetime
    last_accessed: datetime
    trigger_pattern: str
    rule_text: str
    source_episode_id: str
    pos_count: int  # Positive feedback/access events
    neg_count: int  # Negative feedback events
    confidence: float  # Derived: (alpha + pos) / (alpha + beta + pos + neg)
    tier: str  # "hot" | "warm" | "cold" – always auto-derived
    hot_score: float  # Composite: confidence × recency_factor × access_factor
    access_count: int
    contradicts: list[str]  # IDs of conflicting rules
    embedding: list[float]  # Stored in ChromaDB
    scope: str  # "global" | "user:{user_id}" | "conversation:{conv_id}"
    tags: list[str]  # ["tone", "formatting", "tool-use", "safety", ...]


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""

    id: str
    conversation_id: str
    timestamp: datetime
    role: str  # "user" | "assistant" | "tool"
    content: str
    token_count: int
    archived: bool = False


@dataclass
class ConflictAlert:
    """Detected conflict between two behavioral rules."""

    id: str
    detected_at: datetime
    rule_a_id: str
    rule_b_id: str
    overlap_score: float
    status: str  # "pending" | "resolved" | "ignored"
    resolution_rule_id: str | None
    detection_stage: str = "stage1"  # "stage1" | "stage2"
    reason: str = ""


@dataclass
class CompiledPromptVersion:
    """A versioned compiled system prompt from behavioral rules."""

    version_id: str  # UUID
    created_at: datetime
    source_rule_ids: list[str]  # Which rules were used
    content: str  # The compiled bullet-list prompt
    token_count: int
    superseded_by: str | None  # Next version ID, if replaced


@dataclass
class UserMemoryEntry:
    """A persistent fact about a user."""

    id: str
    user_id: str
    key: str  # e.g. "name", "stack", "language", "role"
    value: str  # e.g. "Sebastian", '["kubernetes", "docker"]', "German"
    source: str  # "explicit" | "inferred"
    confidence: float  # 1.0 for explicit, 0.5–0.9 for inferred
    created_at: datetime
    updated_at: datetime
    last_used: datetime
