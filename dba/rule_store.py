"""
DBA System – Hybrid Rule Store (ChromaDB + SQLite)

ChromaDB is the primary vector store for semantic retrieval.
SQLite stores metadata, confidence evidence counts, tier, write_state,
conflict alerts, and an FTS5 copy of rule text for fallback.
"""

from __future__ import annotations

import asyncio
import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any

import aiosqlite
import chromadb
from chromadb.config import Settings
from loguru import logger

from .config import DBAConfig
from .models import BehavioralRule, ConflictAlert

# ─── SQL DDL ──────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS rules (
    id TEXT PRIMARY KEY,
    trigger_pattern TEXT NOT NULL,
    rule_text TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global',
    tags TEXT,                       -- JSON array
    confidence REAL NOT NULL,
    hot_score REAL NOT NULL DEFAULT 0,
    pos_count INTEGER NOT NULL DEFAULT 0,
    neg_count INTEGER NOT NULL DEFAULT 0,
    tier TEXT NOT NULL DEFAULT 'warm',
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_accessed TEXT NOT NULL,
    source_episode_id TEXT,
    contradicts TEXT,                -- JSON array of IDs
    write_state TEXT NOT NULL DEFAULT 'pending',
    archived INTEGER NOT NULL DEFAULT 0
);

-- Standalone FTS5 index (not content-backed so rule_id UNINDEXED is safe).
-- Schema version 2: replaced broken content='rules' table.
CREATE VIRTUAL TABLE IF NOT EXISTS rules_fts USING fts5(
    rule_id UNINDEXED,
    trigger_pattern,
    rule_text
);

CREATE TRIGGER IF NOT EXISTS rules_ai AFTER INSERT ON rules BEGIN
    INSERT INTO rules_fts(rule_id, trigger_pattern, rule_text)
    VALUES (new.id, new.trigger_pattern, new.rule_text);
END;

-- Standalone FTS5 supports DELETE with WHERE on stored (UNINDEXED) columns.
CREATE TRIGGER IF NOT EXISTS rules_ad AFTER DELETE ON rules BEGIN
    DELETE FROM rules_fts WHERE rule_id = old.id;
END;

CREATE TRIGGER IF NOT EXISTS rules_au AFTER UPDATE ON rules BEGIN
    DELETE FROM rules_fts WHERE rule_id = old.id;
    INSERT INTO rules_fts(rule_id, trigger_pattern, rule_text)
    VALUES (new.id, new.trigger_pattern, new.rule_text);
END;

-- Schema version tracking for future migrations.
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS conflict_alerts (
    id TEXT PRIMARY KEY,
    detected_at TEXT NOT NULL,
    rule_a_id TEXT NOT NULL,
    rule_b_id TEXT NOT NULL,
    overlap_score REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    resolution_rule_id TEXT,
    detection_stage TEXT NOT NULL DEFAULT 'stage1',
    reason TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS compiled_prompt_versions (
    version_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    source_rule_ids TEXT NOT NULL,   -- JSON array
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    superseded_by TEXT
);

CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    user_input TEXT NOT NULL,
    llm_response TEXT NOT NULL,
    feedback TEXT NOT NULL DEFAULT '',
    feedback_type TEXT NOT NULL DEFAULT '',
    context_fingerprint TEXT NOT NULL DEFAULT '',
    tool_calls TEXT NOT NULL DEFAULT '[]',
    applied_rule_ids TEXT NOT NULL DEFAULT '[]',
    compiled_prompt_version TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    temperature REAL NOT NULL DEFAULT 0.7,
    max_tokens INTEGER NOT NULL DEFAULT 2048
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT 'anonymous'
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS conversation_summaries (
    conversation_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS user_memory (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'explicit',
    confidence REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used TEXT NOT NULL,
    UNIQUE(user_id, key)
);
CREATE INDEX IF NOT EXISTS idx_user_memory_user_id ON user_memory(user_id);
"""


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _row_to_rule(row: dict) -> BehavioralRule:
    return BehavioralRule(
        id=row["id"],
        created_at=_parse_dt(row["created_at"]),
        last_accessed=_parse_dt(row["last_accessed"]),
        trigger_pattern=row["trigger_pattern"],
        rule_text=row["rule_text"],
        source_episode_id=row.get("source_episode_id") or "",
        pos_count=row["pos_count"],
        neg_count=row["neg_count"],
        confidence=row["confidence"],
        tier=row["tier"],
        hot_score=row["hot_score"],
        access_count=row["access_count"],
        contradicts=json.loads(row["contradicts"] or "[]"),
        embedding=[],  # Not stored in SQLite; fetched from ChromaDB if needed
        scope=row.get("scope") or "global",
        tags=json.loads(row.get("tags") or "[]"),
    )


def _compute_confidence(pos: int, neg: int, alpha: float, beta: float) -> float:
    return (alpha + pos) / (alpha + beta + pos + neg)


def _compute_hot_score(confidence: float, last_accessed: datetime,
                        access_count: int, halflife_days: float) -> float:
    now = datetime.now(timezone.utc)
    # Ensure both datetimes are timezone-aware
    if last_accessed.tzinfo is None:
        last_accessed = last_accessed.replace(tzinfo=timezone.utc)
    days = (now - last_accessed).total_seconds() / 86400.0
    recency = math.exp(-days / halflife_days)
    return confidence * recency * math.log1p(access_count)


def _derive_tier(hot_score: float, hot_threshold: float,
                 cold_threshold: float) -> str:
    if hot_score > hot_threshold:
        return "hot"
    if hot_score > cold_threshold:
        return "warm"
    return "cold"


# ─── RuleStore ────────────────────────────────────────────────────────────────

class RuleStore:
    """Hybrid rule store: ChromaDB for semantic search, SQLite for metadata."""

    def __init__(self, config: DBAConfig) -> None:
        self._config = config
        self._db_path = config.db_path
        self._chroma_client: chromadb.AsyncHttpClient | None = None
        self._collection: Any = None

    # ── Initialisation ────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Create DB tables and connect to ChromaDB. Must be called once at startup."""
        await self._init_sqlite()
        await self._init_chroma()
        logger.info("RuleStore initialized")

    async def _init_sqlite(self) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            await db.executescript(_SCHEMA_SQL)

            # Migration v2: drop old content-backed FTS5 table (content='rules')
            # which caused "no such column: T.rule_id" errors and replace with
            # a standalone FTS5 table.
            rows = await db.execute_fetchall(
                "SELECT version FROM schema_version LIMIT 1"
            )
            current_version = rows[0]["version"] if rows else 0

            if current_version < 2:
                await db.executescript("""
                    DROP TABLE IF EXISTS rules_fts;
                    DROP TRIGGER IF EXISTS rules_ai;
                    DROP TRIGGER IF EXISTS rules_ad;
                    DROP TRIGGER IF EXISTS rules_au;
                """)
                # Recreate with new standalone schema
                await db.executescript("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS rules_fts USING fts5(
                        rule_id UNINDEXED,
                        trigger_pattern,
                        rule_text
                    );
                    CREATE TRIGGER IF NOT EXISTS rules_ai AFTER INSERT ON rules BEGIN
                        INSERT INTO rules_fts(rule_id, trigger_pattern, rule_text)
                        VALUES (new.id, new.trigger_pattern, new.rule_text);
                    END;
                    CREATE TRIGGER IF NOT EXISTS rules_ad AFTER DELETE ON rules BEGIN
                        DELETE FROM rules_fts WHERE rule_id = old.id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS rules_au AFTER UPDATE ON rules BEGIN
                        DELETE FROM rules_fts WHERE rule_id = old.id;
                        INSERT INTO rules_fts(rule_id, trigger_pattern, rule_text)
                        VALUES (new.id, new.trigger_pattern, new.rule_text);
                    END;
                """)
                # Repopulate FTS5 from existing rules
                await db.execute(
                    """
                    INSERT INTO rules_fts(rule_id, trigger_pattern, rule_text)
                    SELECT id, trigger_pattern, rule_text FROM rules WHERE archived=0
                    """
                )
                await db.execute(
                    "INSERT OR REPLACE INTO schema_version(version) VALUES(2)"
                )
                logger.info("DB migration v2: FTS5 standalone table created")

            await db.commit()

    async def _init_chroma(self) -> None:
        try:
            client = await asyncio.to_thread(
                chromadb.HttpClient,
                host=self._config.chroma_host,
                port=self._config.chroma_port,
                settings=Settings(anonymized_telemetry=False),
            )
            self._chroma_client = client
            self._collection = await asyncio.to_thread(
                client.get_or_create_collection,
                name=self._config.chroma_collection,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                f"ChromaDB connected: {self._config.chroma_host}:{self._config.chroma_port}"
            )
        except Exception as exc:
            logger.error(f"ChromaDB connection failed (FTS5 fallback active): {exc}")
            self._chroma_client = None
            self._collection = None

    # ── Embedding helper ──────────────────────────────────────────────────────

    async def _embed(self, text: str) -> list[float]:
        """Obtain embedding via Ollama embedding endpoint."""
        try:
            import httpx

            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{self._config.llm_base_url.rstrip('/v1').rstrip('/')}/api/embeddings",
                    json={"model": self._config.embedding_model, "prompt": text},
                )
                resp.raise_for_status()
                return resp.json()["embedding"]
        except Exception as exc:
            logger.warning(f"Embedding failed, using empty vector: {exc}")
            return []

    # ── ChromaDB upsert / query ───────────────────────────────────────────────

    async def _chroma_upsert(self, rule: BehavioralRule) -> None:
        if self._collection is None:
            return
        embedding = rule.embedding if rule.embedding else await self._embed(
            f"{rule.trigger_pattern} {rule.rule_text}"
        )
        if not embedding:
            return
        await asyncio.to_thread(
            self._collection.upsert,
            ids=[rule.id],
            embeddings=[embedding],
            documents=[f"{rule.trigger_pattern} {rule.rule_text}"],
            metadatas=[{"scope": rule.scope, "tier": rule.tier, "tags": json.dumps(rule.tags)}],
        )

    async def _chroma_delete(self, rule_id: str) -> None:
        if self._collection is None:
            return
        for attempt in range(2):
            try:
                await asyncio.to_thread(self._collection.delete, ids=[rule_id])
                return
            except Exception as exc:
                if attempt == 0:
                    logger.warning(f"ChromaDB delete failed for {rule_id}, retrying: {exc}")
                else:
                    logger.error(
                        f"ChromaDB delete permanently failed for {rule_id}: {exc}. "
                        "Rule is archived in SQLite but may remain in ChromaDB index.",
                        extra={"rule_id": rule_id, "event": "chroma_delete_failed"},
                    )

    async def _chroma_query(
        self, query_text: str, top_k: int, where: dict | None = None
    ) -> list[str]:
        """Return list of rule IDs ordered by cosine similarity."""
        if self._collection is None:
            return []
        try:
            embedding = await self._embed(query_text)
            if not embedding:
                return []
            kwargs: dict[str, Any] = {
                "query_embeddings": [embedding],
                "n_results": top_k,
            }
            if where:
                kwargs["where"] = where
            result = await asyncio.to_thread(self._collection.query, **kwargs)
            return result["ids"][0] if result["ids"] else []
        except Exception as exc:
            logger.warning(f"ChromaDB query failed: {exc}")
            return []

    # ── Public API ────────────────────────────────────────────────────────────

    async def add_rule(self, rule: BehavioralRule) -> None:
        """
        IDEMPOTENT add/update.
        Write protocol with write_state for eventual consistency:
          1. Insert SQLite row with write_state='pending'
          2. Upsert into ChromaDB
          3. Update SQLite write_state='committed'
        On failure at step 2 or 3: write_state='failed', log error.
        """
        now = _now_iso()
        tags_json = json.dumps(rule.tags)
        contradicts_json = json.dumps(rule.contradicts)

        async with aiosqlite.connect(self._db_path) as db:
            # Step 1: SQLite upsert with write_state='pending'
            await db.execute(
                """
                INSERT INTO rules
                    (id, trigger_pattern, rule_text, scope, tags, confidence, hot_score,
                     pos_count, neg_count, tier, access_count, created_at, last_accessed,
                     source_episode_id, contradicts, write_state, archived)
                VALUES
                    (:id, :trigger_pattern, :rule_text, :scope, :tags, :confidence,
                     :hot_score, :pos_count, :neg_count, :tier, :access_count,
                     :created_at, :last_accessed, :source_episode_id, :contradicts,
                     'pending', 0)
                ON CONFLICT(id) DO UPDATE SET
                    trigger_pattern=excluded.trigger_pattern,
                    rule_text=excluded.rule_text,
                    scope=excluded.scope,
                    tags=excluded.tags,
                    confidence=excluded.confidence,
                    hot_score=excluded.hot_score,
                    pos_count=excluded.pos_count,
                    neg_count=excluded.neg_count,
                    tier=excluded.tier,
                    access_count=excluded.access_count,
                    last_accessed=excluded.last_accessed,
                    source_episode_id=excluded.source_episode_id,
                    contradicts=excluded.contradicts,
                    write_state='pending'
                """,
                {
                    "id": rule.id,
                    "trigger_pattern": rule.trigger_pattern,
                    "rule_text": rule.rule_text,
                    "scope": rule.scope,
                    "tags": tags_json,
                    "confidence": rule.confidence,
                    "hot_score": rule.hot_score,
                    "pos_count": rule.pos_count,
                    "neg_count": rule.neg_count,
                    "tier": rule.tier,
                    "access_count": rule.access_count,
                    "created_at": rule.created_at.isoformat(),
                    "last_accessed": rule.last_accessed.isoformat(),
                    "source_episode_id": rule.source_episode_id,
                    "contradicts": contradicts_json,
                },
            )
            await db.commit()

        # Step 2: ChromaDB upsert
        try:
            await self._chroma_upsert(rule)
        except Exception as exc:
            logger.error(
                f"ChromaDB upsert failed for rule {rule.id}: {exc}",
                extra={"rule_id": rule.id, "event": "chroma_upsert_failed"},
            )
            async with aiosqlite.connect(self._db_path) as db:
                await db.execute(
                    "UPDATE rules SET write_state='failed' WHERE id=?", (rule.id,)
                )
                await db.commit()
            return

        # Step 3: Mark committed
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE rules SET write_state='committed' WHERE id=?", (rule.id,)
            )
            await db.commit()

        logger.info(
            "Rule committed",
            extra={"rule_id": rule.id, "scope": rule.scope, "event": "rule_committed"},
        )

    async def semantic_search(
        self, query: str, top_k: int = 5, scope: str | None = "global"
    ) -> list[BehavioralRule]:
        """Semantic search via ChromaDB; falls back to FTS5 if unavailable.

        scope="global"  → global rules only
        scope="user:X"  → global + user:X rules
        scope=None      → all scopes (used for promotion counting)
        """
        if self._collection is not None:
            where: dict | None = None
            if scope is not None and scope != "global":
                where = {"scope": {"$in": ["global", scope]}}
            # scope=None means no filter → search all scopes
            ids = await self._chroma_query(query, top_k, where)
            if ids:
                return await self._load_rules_by_ids(ids, exclude_archived=True)

        # FTS5 fallback
        logger.debug("ChromaDB unavailable, falling back to FTS5")
        return await self.fts_search(query, top_k)

    async def get_similar_rules(
        self, rule: BehavioralRule, threshold: float = 0.85
    ) -> list[tuple[BehavioralRule, float]]:
        """Return (rule, cosine_similarity) pairs with similarity above threshold."""
        if self._collection is None:
            return []
        try:
            embedding = rule.embedding if rule.embedding else await self._embed(
                f"{rule.trigger_pattern} {rule.rule_text}"
            )
            if not embedding:
                return []
            result = await asyncio.to_thread(
                self._collection.query,
                query_embeddings=[embedding],
                n_results=self._config.max_conflict_checks_per_rule + 1,
            )
            ids = result["ids"][0] if result["ids"] else []
            distances = result["distances"][0] if result["distances"] else []
            # Cosine distance → similarity: sim = 1 - distance
            similar_pairs = [
                (rid, 1.0 - dist)
                for rid, dist in zip(ids, distances)
                if (1.0 - dist) >= threshold and rid != rule.id
            ]
            if not similar_pairs:
                return []
            similar_ids = [rid for rid, _ in similar_pairs]
            score_map = {rid: score for rid, score in similar_pairs}
            rules = await self._load_rules_by_ids(similar_ids, exclude_archived=True)
            return [(r, score_map.get(r.id, threshold)) for r in rules]
        except Exception as exc:
            logger.warning(f"get_similar_rules failed: {exc}")
            return []

    async def get_hot_rules(
        self, limit: int = 10, scope: str = "global"
    ) -> list[BehavioralRule]:
        """Return highest hot_score active rules for a given scope."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            if scope == "global":
                rows = await db.execute_fetchall(
                    """
                    SELECT * FROM rules
                    WHERE archived=0 AND scope='global'
                    ORDER BY hot_score DESC LIMIT ?
                    """,
                    (limit,),
                )
            else:
                rows = await db.execute_fetchall(
                    """
                    SELECT * FROM rules
                    WHERE archived=0 AND (scope='global' OR scope=?)
                    ORDER BY hot_score DESC LIMIT ?
                    """,
                    (scope, limit),
                )
        return [_row_to_rule(dict(r)) for r in rows]

    async def update_confidence(self, rule_id: str, event: str) -> None:
        """
        Update pos_count or neg_count, recompute confidence, hot_score, and tier.
        event: "positive" | "negative" | "access"
        """
        cfg = self._config
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            row = await db.execute_fetchall(
                "SELECT * FROM rules WHERE id=?", (rule_id,)
            )
            if not row:
                logger.warning(f"update_confidence: rule {rule_id} not found")
                return
            r = dict(row[0])

        pos = r["pos_count"]
        neg = r["neg_count"]
        access = r["access_count"]
        last_accessed = _parse_dt(r["last_accessed"])

        if event == "positive":
            pos += 1
            last_accessed = datetime.now(timezone.utc)
        elif event == "negative":
            neg += 1
        elif event == "access":
            access += 1
            last_accessed = datetime.now(timezone.utc)

        confidence = _compute_confidence(pos, neg, cfg.bb_alpha, cfg.bb_beta)
        hot_score = _compute_hot_score(
            confidence, last_accessed, access, cfg.recency_halflife_days
        )
        tier = _derive_tier(hot_score, cfg.hot_threshold, cfg.cold_threshold)
        now_iso = _now_iso()

        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                UPDATE rules SET
                    pos_count=?, neg_count=?, access_count=?,
                    confidence=?, hot_score=?, tier=?, last_accessed=?
                WHERE id=?
                """,
                (pos, neg, access, confidence, hot_score, tier,
                 last_accessed.isoformat(), rule_id),
            )
            await db.commit()

        logger.debug(
            f"Confidence updated",
            extra={
                "rule_id": rule_id, "event": event,
                "confidence": confidence, "hot_score": hot_score, "tier": tier,
            },
        )

    async def archive_rule(self, rule_id: str) -> None:
        """Soft-delete a rule (archived=1) and remove from ChromaDB."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE rules SET archived=1, write_state='committed' WHERE id=?",
                (rule_id,),
            )
            await db.commit()
        await self._chroma_delete(rule_id)
        logger.info(
            "Rule archived",
            extra={"rule_id": rule_id, "event": "rule_archived"},
        )

    async def get_all_active_rules(self, scope: str = "global") -> list[BehavioralRule]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            if scope == "global":
                rows = await db.execute_fetchall(
                    "SELECT * FROM rules WHERE archived=0 AND scope='global'"
                )
            else:
                rows = await db.execute_fetchall(
                    "SELECT * FROM rules WHERE archived=0 AND (scope='global' OR scope=?)",
                    (scope,),
                )
        return [_row_to_rule(dict(r)) for r in rows]

    async def get_rule(self, rule_id: str) -> BehavioralRule | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM rules WHERE id=?", (rule_id,)
            )
        if not rows:
            return None
        return _row_to_rule(dict(rows[0]))

    async def get_rules_filtered(
        self,
        tier: str | None = None,
        scope: str | None = None,
        tags: list[str] | None = None,
        min_confidence: float | None = None,
        include_archived: bool = False,
    ) -> list[BehavioralRule]:
        conditions = []
        params: list[Any] = []
        if not include_archived:
            conditions.append("archived=0")
        if tier:
            conditions.append("tier=?")
            params.append(tier)
        if scope:
            conditions.append("scope=?")
            params.append(scope)
        if min_confidence is not None:
            conditions.append("confidence>=?")
            params.append(min_confidence)
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        sql = f"SELECT * FROM rules {where} ORDER BY hot_score DESC"

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(sql, params)

        rules = [_row_to_rule(dict(r)) for r in rows]

        if tags:
            tag_set = set(tags)
            rules = [r for r in rules if tag_set.intersection(r.tags)]

        return rules

    # ── Conflict management ───────────────────────────────────────────────────

    async def save_conflict_alert(self, alert: ConflictAlert) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO conflict_alerts
                    (id, detected_at, rule_a_id, rule_b_id, overlap_score,
                     status, resolution_rule_id, detection_stage, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                (
                    alert.id,
                    alert.detected_at.isoformat(),
                    alert.rule_a_id,
                    alert.rule_b_id,
                    alert.overlap_score,
                    alert.status,
                    alert.resolution_rule_id,
                    alert.detection_stage,
                    alert.reason,
                ),
            )
            await db.commit()
        logger.info(
            "Conflict alert saved",
            extra={
                "conflict_id": alert.id,
                "rule_a": alert.rule_a_id,
                "rule_b": alert.rule_b_id,
                "stage": alert.detection_stage,
                "event": "conflict_detected",
            },
        )

    async def get_pending_conflicts(self) -> list[ConflictAlert]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM conflict_alerts WHERE status='pending' ORDER BY detected_at DESC"
            )
        return [
            ConflictAlert(
                id=r["id"],
                detected_at=_parse_dt(r["detected_at"]),
                rule_a_id=r["rule_a_id"],
                rule_b_id=r["rule_b_id"],
                overlap_score=r["overlap_score"],
                status=r["status"],
                resolution_rule_id=r["resolution_rule_id"],
                detection_stage=r["detection_stage"],
                reason=r["reason"],
            )
            for r in rows
        ]

    async def resolve_conflict(
        self, conflict_id: str, resolution_rule_id: str
    ) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                UPDATE conflict_alerts
                SET status='resolved', resolution_rule_id=?
                WHERE id=?
                """,
                (resolution_rule_id, conflict_id),
            )
            await db.commit()

    async def ignore_conflict(self, conflict_id: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE conflict_alerts SET status='ignored' WHERE id=?",
                (conflict_id,),
            )
            await db.commit()

    # ── FTS5 fallback ─────────────────────────────────────────────────────────

    async def fts_search(self, query: str, top_k: int = 5) -> list[BehavioralRule]:
        """Full-text search via SQLite FTS5 (fallback when ChromaDB is unavailable)."""
        # Escape FTS5 special characters
        safe_query = query.replace('"', '""')
        fts_query = f'"{safe_query}"'
        try:
            async with aiosqlite.connect(self._db_path) as db:
                db.row_factory = aiosqlite.Row
                rows = await db.execute_fetchall(
                    """
                    SELECT r.* FROM rules r
                    WHERE r.id IN (
                        SELECT rule_id FROM rules_fts WHERE rules_fts MATCH ?
                    ) AND r.archived=0
                    LIMIT ?
                    """,
                    (fts_query, top_k),
                )
            return [_row_to_rule(dict(r)) for r in rows]
        except Exception as exc:
            logger.warning(f"FTS5 search failed: {exc}")
            return []

    # ── Repair job ────────────────────────────────────────────────────────────

    async def repair_pending_writes(self) -> int:
        """
        Repair writes with write_state in ('pending', 'failed').
        Returns count of repaired rows.
        """
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM rules WHERE write_state IN ('pending', 'failed') AND archived=0"
            )

        repaired = 0
        for row in rows:
            rule = _row_to_rule(dict(row))
            try:
                await self._chroma_upsert(rule)
                async with aiosqlite.connect(self._db_path) as db:
                    await db.execute(
                        "UPDATE rules SET write_state='committed' WHERE id=?", (rule.id,)
                    )
                    await db.commit()
                repaired += 1
                logger.info(
                    f"Repaired write for rule {rule.id}",
                    extra={"rule_id": rule.id, "event": "write_repaired"},
                )
            except Exception as exc:
                logger.error(f"Repair failed for rule {rule.id}: {exc}")

        if repaired:
            logger.info(
                f"Write repair complete",
                extra={"repaired_count": repaired, "event": "repair_complete"},
            )
        return repaired

    # ── Episode storage ───────────────────────────────────────────────────────

    async def save_episode(self, episode) -> None:
        """Save an Episode to SQLite."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO episodes
                    (id, timestamp, conversation_id, user_input, llm_response,
                     feedback, feedback_type, context_fingerprint, tool_calls,
                     applied_rule_ids, compiled_prompt_version, model, temperature, max_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    feedback=excluded.feedback,
                    feedback_type=excluded.feedback_type
                """,
                (
                    episode.id,
                    episode.timestamp.isoformat(),
                    episode.conversation_id,
                    episode.user_input,
                    episode.llm_response,
                    episode.feedback,
                    episode.feedback_type,
                    episode.context_fingerprint,
                    json.dumps(episode.tool_calls),
                    json.dumps(episode.applied_rule_ids),
                    episode.compiled_prompt_version,
                    episode.model,
                    episode.temperature,
                    episode.max_tokens,
                ),
            )
            await db.commit()

    async def get_episode(self, episode_id: str):
        """Load an Episode from SQLite."""
        from .models import Episode
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM episodes WHERE id=?", (episode_id,)
            )
        if not rows:
            return None
        r = dict(rows[0])
        return Episode(
            id=r["id"],
            timestamp=_parse_dt(r["timestamp"]),
            conversation_id=r["conversation_id"],
            user_input=r["user_input"],
            llm_response=r["llm_response"],
            feedback=r["feedback"],
            feedback_type=r["feedback_type"],
            context_fingerprint=r["context_fingerprint"],
            tool_calls=json.loads(r["tool_calls"]),
            applied_rule_ids=json.loads(r["applied_rule_ids"]),
            compiled_prompt_version=r["compiled_prompt_version"],
            model=r["model"],
            temperature=r["temperature"],
            max_tokens=r["max_tokens"],
        )

    # ── Compiled prompt storage ────────────────────────────────────────────────

    async def save_compiled_version(self, version) -> None:
        from .models import CompiledPromptVersion
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO compiled_prompt_versions
                    (version_id, created_at, source_rule_ids, content, token_count, superseded_by)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(version_id) DO UPDATE SET superseded_by=excluded.superseded_by
                """,
                (
                    version.version_id,
                    version.created_at.isoformat(),
                    json.dumps(version.source_rule_ids),
                    version.content,
                    version.token_count,
                    version.superseded_by,
                ),
            )
            await db.commit()

    async def get_current_compiled_version(self):
        """Return the latest non-superseded compiled prompt version."""
        from .models import CompiledPromptVersion
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                """
                SELECT * FROM compiled_prompt_versions
                WHERE superseded_by IS NULL
                ORDER BY created_at DESC LIMIT 1
                """
            )
        if not rows:
            return None
        r = dict(rows[0])
        return CompiledPromptVersion(
            version_id=r["version_id"],
            created_at=_parse_dt(r["created_at"]),
            source_rule_ids=json.loads(r["source_rule_ids"]),
            content=r["content"],
            token_count=r["token_count"],
            superseded_by=r["superseded_by"],
        )

    async def get_all_compiled_versions(self) -> list:
        from .models import CompiledPromptVersion
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM compiled_prompt_versions ORDER BY created_at DESC"
            )
        return [
            CompiledPromptVersion(
                version_id=r["version_id"],
                created_at=_parse_dt(r["created_at"]),
                source_rule_ids=json.loads(r["source_rule_ids"]),
                content=r["content"],
                token_count=r["token_count"],
                superseded_by=r["superseded_by"],
            )
            for r in rows
        ]

    async def get_compiled_version(self, version_id: str):
        from .models import CompiledPromptVersion
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM compiled_prompt_versions WHERE version_id=?", (version_id,)
            )
        if not rows:
            return None
        r = dict(rows[0])
        return CompiledPromptVersion(
            version_id=r["version_id"],
            created_at=_parse_dt(r["created_at"]),
            source_rule_ids=json.loads(r["source_rule_ids"]),
            content=r["content"],
            token_count=r["token_count"],
            superseded_by=r["superseded_by"],
        )

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def get_stats(self) -> dict:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            total = (await db.execute_fetchall(
                "SELECT COUNT(*) as c FROM rules WHERE archived=0"
            ))[0]["c"]
            by_tier = await db.execute_fetchall(
                "SELECT tier, COUNT(*) as c FROM rules WHERE archived=0 GROUP BY tier"
            )
            episodes = (await db.execute_fetchall(
                "SELECT COUNT(*) as c FROM episodes"
            ))[0]["c"]
            conflicts_pending = (await db.execute_fetchall(
                "SELECT COUNT(*) as c FROM conflict_alerts WHERE status='pending'"
            ))[0]["c"]

        return {
            "total_rules": total,
            "rules_by_tier": {r["tier"]: r["c"] for r in by_tier},
            "total_episodes": episodes,
            "pending_conflicts": conflicts_pending,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _load_rules_by_ids(
        self, ids: list[str], exclude_archived: bool = True
    ) -> list[BehavioralRule]:
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        archived_clause = "AND archived=0" if exclude_archived else ""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                f"SELECT * FROM rules WHERE id IN ({placeholders}) {archived_clause}",
                ids,
            )
        # Preserve ChromaDB ordering
        row_map = {dict(r)["id"]: _row_to_rule(dict(r)) for r in rows}
        return [row_map[rid] for rid in ids if rid in row_map]
