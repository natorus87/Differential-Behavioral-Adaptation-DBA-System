"""
DBA System – Long-Term Conversation Memory

STRICT RULE: build_history_injection() NEVER makes a live LLM call.
Background summarization is enqueued by save_turn() and executed only
by APScheduler, never in the chat critical path.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

import aiosqlite
from loguru import logger

from .config import DBAConfig
from .models import ConversationTurn


class ConversationMemory:
    def __init__(self, config: DBAConfig, db_path: str | None = None) -> None:
        self._config = config
        self._db_path = db_path or config.db_path
        self._max_inject_tokens = config.max_history_tokens
        self._summarize_threshold = config.summarize_threshold_tokens
        # Background summarization queue (conversation_ids awaiting summarization)
        self._summarize_queue: asyncio.Queue[str] = asyncio.Queue()
        # Weak reference to LLM client – injected at runtime by DBAAgent
        self._llm_client = None

    def set_llm_client(self, client) -> None:
        """Inject the shared LLM client (called by DBAAgent at startup)."""
        self._llm_client = client

    # ── Public API ────────────────────────────────────────────────────────────

    async def new_conversation(self, user_id: str = "anonymous") -> str:
        """Create and persist a new conversation, return its ID."""
        conv_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "INSERT INTO conversations (id, created_at, user_id) VALUES (?, ?, ?)",
                (conv_id, now, user_id),
            )
            await db.commit()
        return conv_id

    async def save_turn(self, turn: ConversationTurn) -> None:
        """
        Persist a conversation turn. If total non-archived token count exceeds
        summarize_threshold, enqueue background summarization (non-blocking).
        """
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO conversation_turns
                    (id, conversation_id, timestamp, role, content, token_count, archived)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(id) DO NOTHING
                """,
                (
                    turn.id,
                    turn.conversation_id,
                    turn.timestamp.isoformat(),
                    turn.role,
                    turn.content,
                    turn.token_count,
                ),
            )
            await db.commit()

            # Check total tokens for this conversation
            db.row_factory = aiosqlite.Row
            row = (await db.execute_fetchall(
                """
                SELECT SUM(token_count) as total FROM conversation_turns
                WHERE conversation_id=? AND archived=0
                """,
                (turn.conversation_id,),
            ))[0]
            total_tokens = row["total"] or 0

        if total_tokens > self._summarize_threshold:
            # Enqueue background summarization (non-blocking)
            try:
                self._summarize_queue.put_nowait(turn.conversation_id)
            except asyncio.QueueFull:
                pass  # Already queued

    async def get_recent_turns(
        self, conversation_id: str, n: int = 10
    ) -> list[ConversationTurn]:
        """Return the n most recent non-archived turns for a conversation."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id=? AND archived=0
                ORDER BY timestamp DESC LIMIT ?
                """,
                (conversation_id, n),
            )
        # Return in chronological order (oldest first)
        turns = [
            ConversationTurn(
                id=r["id"],
                conversation_id=r["conversation_id"],
                timestamp=datetime.fromisoformat(r["timestamp"]),
                role=r["role"],
                content=r["content"],
                token_count=r["token_count"],
                archived=bool(r["archived"]),
            )
            for r in rows
        ]
        turns.reverse()
        return turns

    async def build_history_injection(self, conversation_id: str) -> str:
        """
        Build conversation history string for system prompt injection.
        NEVER makes a live LLM call – reads only cached data.

        Priority:
        1. Load cached summary (if exists)
        2. Load recent non-archived turns that fit within max_inject_tokens
        3. If no summary and turns exceed budget → truncate oldest, log warning
        """
        summary = await self._load_cached_summary(conversation_id)

        # Load recent turns with token budget awareness
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id=? AND archived=0
                ORDER BY timestamp DESC
                """,
                (conversation_id,),
            )

        # Build turns list (chronological order, newest first for budget trimming)
        all_turns: list[ConversationTurn] = [
            ConversationTurn(
                id=r["id"],
                conversation_id=r["conversation_id"],
                timestamp=datetime.fromisoformat(r["timestamp"]),
                role=r["role"],
                content=r["content"],
                token_count=r["token_count"],
                archived=False,
            )
            for r in rows
        ]

        # Reserve tokens for summary if present
        summary_tokens = len(summary.split()) * 2 if summary else 0
        remaining_budget = self._max_inject_tokens - summary_tokens

        # Greedily include turns from most recent, until budget exhausted
        selected: list[ConversationTurn] = []
        used_tokens = 0
        truncated = False
        for turn in all_turns:  # newest first
            if used_tokens + turn.token_count > remaining_budget:
                truncated = True
                break
            selected.append(turn)
            used_tokens += turn.token_count

        if truncated:
            logger.warning(
                "Conversation history truncated to fit token budget",
                extra={
                    "conversation_id": conversation_id,
                    "event": "history_truncated",
                },
            )

        # Reverse to chronological order for prompt display
        selected.reverse()

        parts: list[str] = []

        if summary:
            parts.append(f"Summary of earlier conversation:\n{summary}")

        if selected:
            turn_lines = []
            for t in selected:
                role_label = t.role.capitalize()
                turn_lines.append(f"{role_label}: {t.content}")
            parts.append("Recent turns:\n" + "\n".join(turn_lines))

        return "\n\n".join(parts)

    async def run_background_summarization(self, conversation_id: str) -> None:
        """
        Generate and cache a conversation summary via LLM.
        Called ONLY by APScheduler background job, NEVER in the chat path.
        """
        if self._llm_client is None:
            logger.warning("No LLM client set; skipping summarization")
            return

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id=? AND archived=0
                ORDER BY timestamp ASC
                """,
                (conversation_id,),
            )

        if not rows:
            return

        turns_text = "\n".join(
            f"{r['role'].capitalize()}: {r['content']}" for r in rows
        )

        try:
            response = await self._llm_client.chat.completions.create(
                model=self._config.distiller_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Summarize the following conversation in at most 300 tokens. "
                            "Focus on key topics, decisions, and user preferences."
                        ),
                    },
                    {"role": "user", "content": turns_text},
                ],
                max_tokens=300,
                temperature=0.3,
            )
            summary = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.error(
                f"Background summarization LLM call failed: {exc}",
                extra={"conversation_id": conversation_id, "event": "summarization_failed"},
            )
            # Re-enqueue for retry on next scheduler cycle (transient LLM errors)
            try:
                self._summarize_queue.put_nowait(conversation_id)
            except asyncio.QueueFull:
                logger.warning(
                    "Summarization retry queue full, conversation will not be retried",
                    extra={"conversation_id": conversation_id},
                )
            return

        now = datetime.now(timezone.utc).isoformat()
        turn_ids = [r["id"] for r in rows]

        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO conversation_summaries (conversation_id, summary, created_at, turn_count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    summary=excluded.summary,
                    created_at=excluded.created_at,
                    turn_count=excluded.turn_count
                """,
                (conversation_id, summary, now, len(turn_ids)),
            )
            # Mark summarized turns as archived
            if turn_ids:
                placeholders = ",".join("?" * len(turn_ids))
                await db.execute(
                    f"UPDATE conversation_turns SET archived=1 WHERE id IN ({placeholders})",
                    turn_ids,
                )
            await db.commit()

        logger.info(
            "Background summarization complete",
            extra={
                "conversation_id": conversation_id,
                "turns_archived": len(turn_ids),
                "event": "summarization_complete",
            },
        )

    async def process_summarize_queue(self) -> None:
        """
        Drain the summarization queue. Called by APScheduler background job.
        Deduplicates by conversation_id (processes each at most once per cycle).
        """
        seen: set[str] = set()
        while not self._summarize_queue.empty():
            try:
                conv_id = self._summarize_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if conv_id not in seen:
                seen.add(conv_id)
                await self.run_background_summarization(conv_id)

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _load_cached_summary(self, conversation_id: str) -> str:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT summary FROM conversation_summaries WHERE conversation_id=?",
                (conversation_id,),
            )
        if rows:
            return rows[0]["summary"]
        return ""
