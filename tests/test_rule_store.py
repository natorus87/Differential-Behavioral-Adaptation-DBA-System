"""
Tests for RuleStore – idempotent writes, FTS5 trigger sync, write_state transitions.
ChromaDB is mocked throughout.
"""

import pytest
import uuid
import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from dba.config import DBAConfig
from dba.models import BehavioralRule
from dba.rule_store import RuleStore


def _make_config(tmp_path) -> DBAConfig:
    config = DBAConfig()
    config.db_path = str(tmp_path / "test.db")
    config.chroma_host = "localhost"
    config.chroma_port = 8000
    return config


def _make_rule(**kwargs) -> BehavioralRule:
    defaults = dict(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        last_accessed=datetime.now(timezone.utc),
        trigger_pattern="when user asks about refactoring",
        rule_text="Suggest smaller functions when code is too complex.",
        source_episode_id="ep-1",
        pos_count=2,
        neg_count=0,
        confidence=0.75,
        tier="warm",
        hot_score=0.5,
        access_count=1,
        contradicts=[],
        embedding=[0.1] * 10,
        scope="global",
        tags=["reasoning"],
    )
    defaults.update(kwargs)
    return BehavioralRule(**defaults)


@pytest.fixture
async def store(tmp_path):
    config = _make_config(tmp_path)
    s = RuleStore(config)
    # Patch ChromaDB to avoid network calls
    with patch("chromadb.HttpClient") as mock_client:
        mock_client.return_value.get_or_create_collection.return_value = MagicMock(
            upsert=MagicMock(),
            query=MagicMock(return_value={"ids": [[]], "distances": [[]]}),
            delete=MagicMock(),
        )
        await s.initialize()
    yield s


@pytest.mark.asyncio
async def test_add_rule_idempotent(tmp_path):
    """Adding the same rule twice should not create duplicates."""
    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(
        upsert=MagicMock(),
        query=MagicMock(return_value={"ids": [[]], "distances": [[]]}),
    )
    await s._init_sqlite()

    rule = _make_rule()
    await s.add_rule(rule)
    await s.add_rule(rule)  # Second call = idempotent upsert

    rules = await s.get_all_active_rules()
    assert len(rules) == 1


@pytest.mark.asyncio
async def test_write_state_committed_on_success(tmp_path):
    """write_state must be 'committed' after successful add."""
    import aiosqlite

    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock())
    await s._init_sqlite()

    rule = _make_rule()
    await s.add_rule(rule)

    async with aiosqlite.connect(config.db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT write_state FROM rules WHERE id=?", (rule.id,)
        )
    assert rows[0]["write_state"] == "committed"


@pytest.mark.asyncio
async def test_write_state_failed_on_chroma_error(tmp_path):
    """write_state must be 'failed' when ChromaDB upsert raises."""
    import aiosqlite

    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock(side_effect=Exception("Chroma down")))
    await s._init_sqlite()

    rule = _make_rule()
    await s.add_rule(rule)

    async with aiosqlite.connect(config.db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT write_state FROM rules WHERE id=?", (rule.id,)
        )
    assert rows[0]["write_state"] == "failed"


@pytest.mark.asyncio
async def test_fts5_sync_on_insert(tmp_path):
    """FTS5 trigger should index rule text on insert."""
    import aiosqlite

    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock())
    await s._init_sqlite()

    rule = _make_rule(rule_text="Use bullet points when listing multiple items.")
    await s.add_rule(rule)

    async with aiosqlite.connect(config.db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            'SELECT * FROM rules_fts WHERE rules_fts MATCH "bullet"'
        )
    assert len(rows) >= 1


@pytest.mark.asyncio
async def test_fts5_sync_on_update(tmp_path):
    """FTS5 trigger should re-index on update (via update_confidence path)."""
    import aiosqlite

    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock())
    await s._init_sqlite()

    rule = _make_rule(rule_text="Summarize long responses concisely.")
    await s.add_rule(rule)
    await s.update_confidence(rule.id, "positive")

    async with aiosqlite.connect(config.db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            'SELECT * FROM rules_fts WHERE rules_fts MATCH "Summarize"'
        )
    assert len(rows) >= 1


@pytest.mark.asyncio
async def test_archive_removes_from_active(tmp_path):
    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock(), delete=MagicMock())
    await s._init_sqlite()

    rule = _make_rule()
    await s.add_rule(rule)
    await s.archive_rule(rule.id)

    rules = await s.get_all_active_rules()
    assert all(r.id != rule.id for r in rules)


@pytest.mark.asyncio
async def test_repair_pending_writes(tmp_path):
    """Repair job should mark 'committed' for rules stuck in 'pending'."""
    import aiosqlite

    config = _make_config(tmp_path)
    s = RuleStore(config)
    # First upsert fails (Chroma down)
    s._collection = MagicMock(upsert=MagicMock(side_effect=Exception("Chroma down")))
    await s._init_sqlite()

    rule = _make_rule()
    await s.add_rule(rule)

    # Now Chroma is back up
    s._collection.upsert.side_effect = None
    repaired = await s.repair_pending_writes()
    assert repaired == 1

    async with aiosqlite.connect(config.db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT write_state FROM rules WHERE id=?", (rule.id,)
        )
    assert rows[0]["write_state"] == "committed"


@pytest.mark.asyncio
async def test_fts_search_fallback(tmp_path):
    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock())
    await s._init_sqlite()

    rule = _make_rule(rule_text="Avoid using technical jargon unnecessarily.")
    await s.add_rule(rule)

    results = await s.fts_search("jargon")
    assert any(r.id == rule.id for r in results)


@pytest.mark.asyncio
async def test_update_confidence_recalculates_tier(tmp_path):
    config = _make_config(tmp_path)
    s = RuleStore(config)
    s._collection = MagicMock(upsert=MagicMock())
    await s._init_sqlite()

    rule = _make_rule(pos_count=0, neg_count=0, hot_score=0.0, tier="cold")
    await s.add_rule(rule)

    # Many positive events should push tier upward
    for _ in range(20):
        await s.update_confidence(rule.id, "positive")
    for _ in range(20):
        await s.update_confidence(rule.id, "access")

    updated = await s.get_rule(rule.id)
    assert updated is not None
    assert updated.confidence > 0.5
