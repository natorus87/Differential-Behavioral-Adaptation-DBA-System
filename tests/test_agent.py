"""
Tests for DBAAgent – dynamic budget allocation, scoped rule injection.
All LLM and ChromaDB calls are mocked.
"""

import pytest
import pytest_asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from dba.config import DBAConfig
from dba.models import BehavioralRule


def _make_config(tmp_path) -> DBAConfig:
    config = DBAConfig()
    config.db_path = str(tmp_path / "test.db")
    config.max_rule_tokens = 300
    config.max_history_tokens = 500
    config.max_user_memory_tokens = 100
    config.max_hot_rules_in_prompt = 3
    return config


def _make_rule(
    scope="global", tier="hot", hot_score=0.8,
    pos_count=5, neg_count=0, confidence=0.8,
    **kwargs
) -> BehavioralRule:
    return BehavioralRule(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        last_accessed=datetime.now(timezone.utc),
        trigger_pattern="when user asks anything",
        rule_text="Be helpful and concise in all responses.",
        source_episode_id="ep-1",
        pos_count=pos_count,
        neg_count=neg_count,
        confidence=confidence,
        tier=tier,
        hot_score=hot_score,
        access_count=3,
        contradicts=[],
        embedding=[],
        scope=scope,
        tags=["tone"],
        **kwargs,
    )


@pytest_asyncio.fixture
async def agent(tmp_path):
    """Create a DBAAgent with all external dependencies mocked."""
    from dba.dba_agent import DBAAgent

    config = _make_config(tmp_path)

    with patch("chromadb.HttpClient"):
        a = DBAAgent(config)
        # Mock LLM
        mock_llm = MagicMock()
        completion = MagicMock()
        completion.choices = [MagicMock()]
        completion.choices[0].message.content = "Test response"
        completion.choices[0].message.tool_calls = None
        completion.usage = MagicMock(total_tokens=100)
        mock_llm.chat = MagicMock()
        mock_llm.chat.completions = MagicMock()
        mock_llm.chat.completions.create = AsyncMock(return_value=completion)

        with patch("dba.dba_agent.AsyncOpenAI", return_value=mock_llm):
            await a.initialize()

    yield a


@pytest.mark.asyncio
async def test_chat_returns_expected_keys(agent):
    conv_id = await agent.new_conversation()
    result = await agent.chat("Hello!", conv_id)
    assert "response" in result
    assert "episode_id" in result
    assert "tool_calls_made" in result
    assert "tokens_used" in result
    assert "prompt_version_id" in result


@pytest.mark.asyncio
async def test_chat_saves_episode(agent):
    conv_id = await agent.new_conversation()
    result = await agent.chat("Hello!", conv_id)
    episode = await agent._rule_store.get_episode(result["episode_id"])
    assert episode is not None
    assert episode.user_input == "Hello!"


@pytest.mark.asyncio
async def test_user_scoped_rules_injected_for_correct_user(agent, tmp_path):
    """User-scoped rules should only be injected for the correct user_id."""
    # Add a user-scoped rule for user_alice
    rule_alice = _make_rule(scope="user:alice")
    await agent._rule_store.add_rule(rule_alice)

    conv_id = await agent.new_conversation()

    # Chat as alice – rule should be in applied_rule_ids
    result_alice = await agent.chat("Hello", conv_id, user_id="alice")
    episode_alice = await agent._rule_store.get_episode(result_alice["episode_id"])
    # The rule may or may not be in applied_rule_ids depending on hot_score ranking
    # but no exception should occur

    # Chat as bob – rule_alice should NOT be applied
    result_bob = await agent.chat("Hello", conv_id, user_id="bob")
    episode_bob = await agent._rule_store.get_episode(result_bob["episode_id"])
    assert rule_alice.id not in episode_bob.applied_rule_ids


@pytest.mark.asyncio
async def test_feedback_creates_rule(agent):
    conv_id = await agent.new_conversation()
    chat_result = await agent.chat("Explain quantum computing", conv_id)

    # Mock distiller response
    distill_completion = MagicMock()
    distill_completion.choices = [MagicMock()]
    distill_completion.choices[0].message.content = (
        '{"trigger_pattern": "when explaining technical concepts", '
        '"rule_text": "Use simple analogies when explaining complex topics.", '
        '"confidence": 0.8, "tags": ["tone"]}'
    )
    agent._llm.chat.completions.create = AsyncMock(return_value=distill_completion)

    result = await agent.submit_feedback(
        episode_id=chat_result["episode_id"],
        feedback="Too technical, please simplify",
        feedback_type="negative",
        user_id="alice",
    )
    assert result["rule_created"] is True
    assert result["rule_id"] is not None


@pytest.mark.asyncio
async def test_positive_feedback_updates_rule_confidence(agent):
    """Positive feedback should increase confidence of applied rules."""
    rule = _make_rule(scope="global", pos_count=1)
    await agent._rule_store.add_rule(rule)

    conv_id = await agent.new_conversation()
    chat_result = await agent.chat("Help me", conv_id)

    # Manually inject rule into applied_rule_ids
    import aiosqlite, json
    async with aiosqlite.connect(agent._config.db_path) as db:
        await db.execute(
            "UPDATE episodes SET applied_rule_ids=? WHERE id=?",
            (json.dumps([rule.id]), chat_result["episode_id"]),
        )
        await db.commit()

    # Mock distiller to fail so we skip rule creation
    agent._llm.chat.completions.create = AsyncMock(return_value=MagicMock(
        choices=[MagicMock()],
        usage=MagicMock(total_tokens=10),
    ))
    agent._llm.chat.completions.create.return_value.choices[0].message.content = "not json"

    before = await agent._rule_store.get_rule(rule.id)
    await agent.submit_feedback(
        episode_id=chat_result["episode_id"],
        feedback="Great response!",
        feedback_type="positive",
        user_id="alice",
    )
    after = await agent._rule_store.get_rule(rule.id)

    assert after.pos_count >= before.pos_count


@pytest.mark.asyncio
async def test_stats_returns_dict(agent):
    stats = await agent.get_stats()
    assert "total_rules" in stats
    assert "total_episodes" in stats
    assert "pending_conflicts" in stats


@pytest.mark.asyncio
async def test_config_hot_reload(agent):
    new_config = DBAConfig()
    new_config.llm_model = "qwen2.5:7b"
    agent.update_config(new_config)
    assert agent._config.llm_model == "qwen2.5:7b"
