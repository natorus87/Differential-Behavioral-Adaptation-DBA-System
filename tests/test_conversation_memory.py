"""
Tests for ConversationMemory – token budget, background summarization trigger.
"""

import pytest
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

from dba.config import DBAConfig
from dba.conversation_memory import ConversationMemory
from dba.models import ConversationTurn


def _make_config(tmp_path) -> DBAConfig:
    config = DBAConfig()
    config.db_path = str(tmp_path / "test.db")
    config.max_history_tokens = 500
    config.summarize_threshold_tokens = 300
    return config


async def _init_store(config):
    """Initialize SQLite schema via RuleStore (which creates all tables)."""
    from dba.rule_store import RuleStore
    from unittest.mock import patch
    store = RuleStore(config)
    with patch("chromadb.HttpClient"):
        await store.initialize()
    return store


def _make_turn(conv_id: str, role: str = "user", content: str = "Hello", tokens: int = 10) -> ConversationTurn:
    return ConversationTurn(
        id=str(uuid.uuid4()),
        conversation_id=conv_id,
        timestamp=datetime.now(timezone.utc),
        role=role,
        content=content,
        token_count=tokens,
    )


@pytest.mark.asyncio
async def test_save_and_retrieve_turns(tmp_path):
    config = _make_config(tmp_path)
    await _init_store(config)
    memory = ConversationMemory(config)

    conv_id = await memory.new_conversation()
    turn = _make_turn(conv_id, "user", "Hi there", 5)
    await memory.save_turn(turn)

    turns = await memory.get_recent_turns(conv_id)
    assert len(turns) == 1
    assert turns[0].content == "Hi there"


@pytest.mark.asyncio
async def test_build_history_no_llm_call(tmp_path):
    """build_history_injection must NEVER call the LLM."""
    config = _make_config(tmp_path)
    await _init_store(config)
    memory = ConversationMemory(config)

    # Set a fake LLM that should never be called
    llm = MagicMock()
    llm.chat = MagicMock()
    llm.chat.completions = MagicMock()
    llm.chat.completions.create = AsyncMock(side_effect=Exception("Should not be called"))
    memory.set_llm_client(llm)

    conv_id = await memory.new_conversation()
    for i in range(5):
        await memory.save_turn(_make_turn(conv_id, "user", f"Message {i}", 20))
        await memory.save_turn(_make_turn(conv_id, "assistant", f"Response {i}", 20))

    # Should not raise even though LLM raises
    injection = await memory.build_history_injection(conv_id)
    assert isinstance(injection, str)


@pytest.mark.asyncio
async def test_token_budget_truncation(tmp_path):
    """History injection must respect max_inject_tokens."""
    config = _make_config(tmp_path)
    config.max_history_tokens = 100  # Very small budget
    await _init_store(config)
    memory = ConversationMemory(config)

    conv_id = await memory.new_conversation()
    # Add turns that exceed the budget
    for i in range(20):
        await memory.save_turn(_make_turn(conv_id, "user", "word " * 30, 60))

    injection = await memory.build_history_injection(conv_id)
    # The injection should exist but be smaller than all turns concatenated
    assert len(injection) < 20 * 30 * 5  # Sanity bound


@pytest.mark.asyncio
async def test_summarization_enqueued_when_threshold_exceeded(tmp_path):
    """Background summarization should be enqueued when token count exceeds threshold."""
    config = _make_config(tmp_path)
    config.summarize_threshold_tokens = 50
    await _init_store(config)
    memory = ConversationMemory(config)

    conv_id = await memory.new_conversation()
    # Each turn = 30 tokens; two turns = 60 > threshold of 50
    await memory.save_turn(_make_turn(conv_id, "user", "Hello world test", 30))
    await memory.save_turn(_make_turn(conv_id, "assistant", "OK sure thing", 30))

    # Queue should have at least one entry
    assert not memory._summarize_queue.empty()


@pytest.mark.asyncio
async def test_background_summarization_archives_turns(tmp_path):
    """Background summarization should mark turns as archived."""
    import aiosqlite

    config = _make_config(tmp_path)
    await _init_store(config)
    memory = ConversationMemory(config)

    # Mock LLM for summarization
    mock = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock()]
    completion.choices[0].message.content = "Summary of the conversation."
    mock.chat = MagicMock()
    mock.chat.completions = MagicMock()
    mock.chat.completions.create = AsyncMock(return_value=completion)
    memory.set_llm_client(mock)

    conv_id = await memory.new_conversation()
    for i in range(3):
        await memory.save_turn(_make_turn(conv_id, "user", f"Message {i}", 20))

    await memory.run_background_summarization(conv_id)

    async with aiosqlite.connect(config.db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT archived FROM conversation_turns WHERE conversation_id=?",
            (conv_id,),
        )

    assert all(r["archived"] == 1 for r in rows)


@pytest.mark.asyncio
async def test_cached_summary_injected_in_history(tmp_path):
    """build_history_injection should include the cached summary."""
    import aiosqlite
    from datetime import datetime, timezone

    config = _make_config(tmp_path)
    await _init_store(config)
    memory = ConversationMemory(config)

    conv_id = await memory.new_conversation()

    # Manually insert a summary
    async with aiosqlite.connect(config.db_path) as db:
        await db.execute(
            "INSERT INTO conversation_summaries (conversation_id, summary, created_at, turn_count) VALUES (?, ?, ?, ?)",
            (conv_id, "This is a cached summary.", datetime.now(timezone.utc).isoformat(), 0),
        )
        await db.commit()

    injection = await memory.build_history_injection(conv_id)
    assert "cached summary" in injection


@pytest.mark.asyncio
async def test_get_recent_turns_returns_chronological_order(tmp_path):
    config = _make_config(tmp_path)
    await _init_store(config)
    memory = ConversationMemory(config)

    conv_id = await memory.new_conversation()
    for i in range(5):
        await memory.save_turn(_make_turn(conv_id, "user", f"Turn {i}", 10))

    turns = await memory.get_recent_turns(conv_id, n=5)
    contents = [t.content for t in turns]
    assert contents == [f"Turn {i}" for i in range(5)]
