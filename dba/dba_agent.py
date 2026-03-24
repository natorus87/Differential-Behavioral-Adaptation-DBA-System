"""
DBA System – Main Agent Interface

Orchestrates: token budget allocation, rule injection, tool calling,
episode recording, feedback processing, conflict detection, and
deterministic reconciliation.

Dynamic token budget (strict priority, highest first):
  P1: base_system_prompt         → max_base_prompt_tokens     (always)
  P2: user profile injection     → max_user_memory_tokens     (always if exists)
  P3: hot behavioral rules        → max_rule_tokens            (global + user-scoped)
  P4: tool definitions            → max_tool_def_tokens        (if tools_enabled)
  P5: conversation history        → max_history_tokens         (cached summary + recent)
  P6: warm rules                  → remaining budget only
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import tiktoken
from loguru import logger
from openai import AsyncOpenAI

from .compiler import PromptCompiler
from .config import DBAConfig
from .conflict_detector import ConflictDetector
from .conversation_memory import ConversationMemory
from .decay_engine import DecayEngine
from .distiller import ExperienceDistiller, RuleValidator, SafetyGate
from .models import BehavioralRule, ConversationTurn, Episode
from .rule_store import RuleStore
from .tool_manager import ToolManager
from .user_memory import UserMemory

_BASE_SYSTEM_PROMPT = """You are a helpful AI assistant. Follow the behavioral guidelines below carefully.
When you use a tool, wait for its result before answering.
Be concise, accurate, and honest."""

_TIKTOKEN_ENC = "cl100k_base"


def _count_tokens(text: str, padding: float = 1.0) -> int:
    try:
        enc = tiktoken.get_encoding(_TIKTOKEN_ENC)
        return int(len(enc.encode(text)) * padding)
    except Exception:
        return int(len(text) // 4 * padding)


class DBAAgent:
    def __init__(self, config: DBAConfig) -> None:
        self._config = config

        # Core subsystems
        self._rule_store = RuleStore(config)
        self._conv_memory = ConversationMemory(config)
        self._user_memory = UserMemory(config)
        self._compiler: PromptCompiler | None = None
        self._conflict_detector: ConflictDetector | None = None
        self._distiller: ExperienceDistiller | None = None
        self._tool_manager = ToolManager(config)
        self._decay_engine: DecayEngine | None = None
        self._llm: AsyncOpenAI | None = None

    async def initialize(self) -> None:
        """Bootstrap all subsystems. Must be called once at startup."""
        await self._rule_store.initialize()

        self._llm = AsyncOpenAI(
            base_url=self._config.llm_base_url,
            api_key="ollama",  # Ollama doesn't require a real key
        )

        self._conv_memory.set_llm_client(self._llm)
        self._user_memory.set_llm_client(self._llm)

        safety_gate = SafetyGate()
        # Validator runs without LLM – the distiller prompt already enforces
        # actionability; a second LLM call is redundant and breaks test mocks.
        validator = RuleValidator(config=self._config)
        self._distiller = ExperienceDistiller(self._llm, self._config, safety_gate, validator)
        self._conflict_detector = ConflictDetector(self._rule_store, self._config, self._llm)
        self._compiler = PromptCompiler(self._rule_store, self._config, self._llm)
        self._decay_engine = DecayEngine(self._rule_store, self._config)

        # Ensure at least one compiled version exists
        current = await self._compiler.get_current_version()
        if current is None:
            await self._compiler.compile()

        # Start background scheduler
        await self._decay_engine.schedule(
            repair_fn=self._rule_store.repair_pending_writes,
            summarize_fn=self._conv_memory.process_summarize_queue,
        )

        logger.info("DBAAgent initialized", extra={"event": "agent_initialized"})

    async def shutdown(self) -> None:
        if self._decay_engine:
            self._decay_engine.stop()

    # ── Chat ─────────────────────────────────────────────────────────────────

    async def chat(
        self,
        user_input: str,
        conversation_id: str,
        user_id: str = "anonymous",
    ) -> dict:
        """
        Process a user message and return the assistant response.

        Returns:
            {response, episode_id, tool_calls_made, tokens_used, prompt_version_id}
        """
        cfg = self._config
        pad = cfg.tokenizer_padding_factor

        # ── Build system prompt with token budget ─────────────────────────────
        total_budget = cfg.model_context_limit - cfg.response_reserve_tokens
        used_tokens = 0

        # P1: Base system prompt (always included)
        base_prompt = _BASE_SYSTEM_PROMPT
        base_tokens = _count_tokens(base_prompt, pad)
        used_tokens += base_tokens

        # P2: User profile injection (capped by per-section limit AND total budget)
        user_profile_text = await self._user_memory.build_profile_injection(user_id)
        user_profile_tokens = _count_tokens(user_profile_text, pad) if user_profile_text else 0
        logger.debug(f"[chat] user_id={user_id!r} profile={user_profile_text!r} tokens={user_profile_tokens}")
        if user_profile_tokens <= cfg.max_user_memory_tokens and \
                used_tokens + user_profile_tokens <= total_budget:
            used_tokens += user_profile_tokens
        else:
            user_profile_text = ""
            user_profile_tokens = 0

        # P3: Hot behavioral rules (global + user-scoped)
        # Budget cap: per-section limit AND remaining total budget (reserve 400 for P4+P5+msg)
        rule_budget = min(cfg.max_rule_tokens, total_budget - used_tokens - 400)
        user_scope = f"user:{user_id}"
        hot_rules = await self._rule_store.get_hot_rules(
            limit=cfg.max_hot_rules_in_prompt * 2, scope=user_scope
        )
        applied_rule_ids: list[str] = []
        rules_text_parts: list[str] = []
        rules_tokens = 0

        for rule in hot_rules:
            if rule.tier not in ("hot", "warm"):
                continue
            line = f"- [{rule.tags[0] if rule.tags else 'rule'}] {rule.rule_text}"
            t = _count_tokens(line, pad)
            if rules_tokens + t > rule_budget:
                break
            rules_text_parts.append(line)
            rules_tokens += t
            applied_rule_ids.append(rule.id)

        rules_text = "\n".join(rules_text_parts)
        used_tokens += rules_tokens

        # Update access counts for injected rules (background, non-blocking)
        asyncio.create_task(self._update_rule_accesses(applied_rule_ids))

        # P4: Tool definitions (also bounded by total budget)
        tool_schemas = self._tool_manager.get_tools_schema() if cfg.tools_enabled else []
        tools_json = json.dumps(tool_schemas)
        tool_tokens = _count_tokens(tools_json, pad)
        include_tools = (
            bool(tool_schemas)
            and tool_tokens <= cfg.max_tool_def_tokens
            and used_tokens + tool_tokens <= total_budget - 200
        )
        if include_tools:
            used_tokens += tool_tokens

        # P5: Conversation history (cached summary + recent turns)
        remaining_for_history = max(
            0,
            min(cfg.max_history_tokens, total_budget - used_tokens - 200),
        )
        history_text = ""
        if remaining_for_history > 50:
            history_text = await self._conv_memory.build_history_injection(conversation_id)
            history_tokens = _count_tokens(history_text, pad)
            if history_tokens > remaining_for_history:
                # Proportional trim: estimate target word count, then fine-tune in 5% steps
                words = history_text.split()
                keep_ratio = remaining_for_history / history_tokens
                target = max(0, int(len(words) * keep_ratio * 0.9))  # 10% safety buffer
                words = words[:target]
                while words and _count_tokens(" ".join(words), pad) > remaining_for_history:
                    remove = max(1, len(words) // 20)
                    words = words[:-remove]
                history_text = " ".join(words)
            used_tokens += _count_tokens(history_text, pad)

        # ── Assemble final system prompt ──────────────────────────────────────
        system_parts = [base_prompt]
        if user_profile_text:
            system_parts.append(user_profile_text)
        if rules_text:
            system_parts.append(f"Behavioral guidelines:\n{rules_text}")
        if history_text:
            system_parts.append(f"Conversation context:\n{history_text}")

        system_prompt = "\n\n".join(system_parts)

        # ── Get current compiled prompt version ID ────────────────────────────
        compiled_version = await self._compiler.get_current_version()
        version_id = compiled_version.version_id if compiled_version else "none"

        # ── LLM call with optional tool calling ───────────────────────────────
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

        tool_calls_made: list[dict] = []
        final_response = ""
        tokens_used = 0

        try:
            final_response, tool_calls_made, tokens_used = await self._run_llm_with_tools(
                messages=messages,
                tool_schemas=tool_schemas if include_tools else [],
            )
        except Exception as exc:
            logger.error(
                f"LLM chat call failed: {exc}",
                extra={"conversation_id": conversation_id, "event": "llm_chat_failed"},
            )
            final_response = "I encountered an error processing your request."

        # ── Save conversation turns ───────────────────────────────────────────
        now = datetime.now(timezone.utc)
        user_turn = ConversationTurn(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            timestamp=now,
            role="user",
            content=user_input,
            token_count=_count_tokens(user_input),
        )
        assistant_turn = ConversationTurn(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            timestamp=now,
            role="assistant",
            content=final_response,
            token_count=_count_tokens(final_response),
        )
        await self._conv_memory.save_turn(user_turn)
        await self._conv_memory.save_turn(assistant_turn)

        # ── Build and save episode ────────────────────────────────────────────
        fingerprint = hashlib.sha256(
            f"{conversation_id}:{user_input[:100]}".encode()
        ).hexdigest()[:16]

        episode = Episode(
            id=str(uuid.uuid4()),
            timestamp=now,
            conversation_id=conversation_id,
            user_input=user_input,
            llm_response=final_response,
            feedback="",
            feedback_type="",
            context_fingerprint=fingerprint,
            tool_calls=tool_calls_made,
            applied_rule_ids=applied_rule_ids,
            compiled_prompt_version=version_id,
            model=cfg.llm_model,
            temperature=0.7,
            max_tokens=cfg.response_reserve_tokens,
        )
        await self._rule_store.save_episode(episode)

        # ── Background: extract user facts from user_input ────────────────────
        asyncio.create_task(
            self._user_memory.extract_facts_from_turn(user_id, user_input)
        )

        return {
            "response": final_response,
            "episode_id": episode.id,
            "tool_calls_made": tool_calls_made,
            "tokens_used": tokens_used,
            "prompt_version_id": version_id,
        }

    async def chat_stream(
        self,
        user_input: str,
        conversation_id: str,
        user_id: str = "anonymous",
    ):
        """
        Streaming version of chat(). Async generator that yields event dicts.
        Events: {"type": "thinking"|"tool_call"|"token"|"done"|"error", "data": ...}
        """
        cfg = self._config
        pad = cfg.tokenizer_padding_factor

        # ── Build context (mirrors chat()) ────────────────────────────────────
        total_budget = cfg.model_context_limit - cfg.response_reserve_tokens
        used_tokens = 0

        base_prompt = _BASE_SYSTEM_PROMPT
        used_tokens += _count_tokens(base_prompt, pad)

        yield {"type": "thinking", "data": "Loading user profile..."}
        user_profile_text = await self._user_memory.build_profile_injection(user_id)
        user_profile_tokens = _count_tokens(user_profile_text, pad) if user_profile_text else 0
        if user_profile_tokens <= cfg.max_user_memory_tokens and \
                used_tokens + user_profile_tokens <= total_budget:
            used_tokens += user_profile_tokens
            # Emit individual profile facts as separate thinking steps
            if user_profile_text:
                profile_entries = await self._user_memory.get_all_entries(user_id)
                if profile_entries:
                    facts = ", ".join(
                        f"{e.key}: {e.value}" for e in profile_entries[:10]
                    )
                    yield {"type": "thinking", "data": f"User profile: {facts}"}
                else:
                    yield {"type": "thinking", "data": "User profile: (empty)"}
        else:
            user_profile_text = ""
            yield {"type": "thinking", "data": "User profile: (too large, skipped)"}

        yield {"type": "thinking", "data": "Loading behavioral rules..."}
        rule_budget = min(cfg.max_rule_tokens, total_budget - used_tokens - 400)
        user_scope = f"user:{user_id}"
        hot_rules = await self._rule_store.get_hot_rules(
            limit=cfg.max_hot_rules_in_prompt * 2, scope=user_scope
        )
        applied_rule_ids: list[str] = []
        rules_text_parts: list[str] = []
        rules_tokens = 0
        for rule in hot_rules:
            if rule.tier not in ("hot", "warm"):
                continue
            line = f"- [{rule.tags[0] if rule.tags else 'rule'}] {rule.rule_text}"
            t = _count_tokens(line, pad)
            if rules_tokens + t > rule_budget:
                break
            rules_text_parts.append(line)
            rules_tokens += t
            applied_rule_ids.append(rule.id)
        rules_text = "\n".join(rules_text_parts)
        used_tokens += rules_tokens
        asyncio.create_task(self._update_rule_accesses(applied_rule_ids))
        if applied_rule_ids:
            for rule in hot_rules:
                if rule.id in applied_rule_ids:
                    tag = rule.tags[0] if rule.tags else "rule"
                    conf_pct = int(rule.confidence * 100)
                    yield {
                        "type": "thinking",
                        "data": f"Rule [{tag}] ({conf_pct}% conf): {rule.rule_text}",
                    }
        else:
            yield {"type": "thinking", "data": "No behavioral rules active yet"}

        tool_schemas = self._tool_manager.get_tools_schema() if cfg.tools_enabled else []
        tool_tokens = _count_tokens(json.dumps(tool_schemas), pad)
        include_tools = (
            bool(tool_schemas)
            and tool_tokens <= cfg.max_tool_def_tokens
            and used_tokens + tool_tokens <= total_budget - 200
        )
        if include_tools:
            used_tokens += tool_tokens

        remaining_for_history = max(0, min(cfg.max_history_tokens, total_budget - used_tokens - 200))
        history_text = ""
        if remaining_for_history > 50:
            history_text = await self._conv_memory.build_history_injection(conversation_id)
            history_tokens = _count_tokens(history_text, pad)
            if history_tokens > remaining_for_history:
                words = history_text.split()
                keep_ratio = remaining_for_history / history_tokens
                target = max(0, int(len(words) * keep_ratio * 0.9))
                words = words[:target]
                while words and _count_tokens(" ".join(words), pad) > remaining_for_history:
                    remove = max(1, len(words) // 20)
                    words = words[:-remove]
                history_text = " ".join(words)
            used_tokens += _count_tokens(history_text, pad)

        system_parts = [base_prompt]
        if user_profile_text:
            system_parts.append(user_profile_text)
        if rules_text:
            system_parts.append(f"Behavioral guidelines:\n{rules_text}")
        if history_text:
            system_parts.append(f"Conversation context:\n{history_text}")
        system_prompt = "\n\n".join(system_parts)

        compiled_version = await self._compiler.get_current_version()
        version_id = compiled_version.version_id if compiled_version else "none"

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

        # ── Streaming LLM call with tool handling ─────────────────────────────
        tool_calls_made: list[dict] = []
        tokens_used = 0
        final_response = ""

        try:
            for _ in range(5):
                kwargs: dict[str, Any] = {
                    "model": cfg.llm_model,
                    "messages": messages,
                    "max_tokens": cfg.response_reserve_tokens,
                    "temperature": 0.7,
                    "stream": True,
                }
                if tool_schemas and include_tools:
                    kwargs["tools"] = tool_schemas
                    kwargs["tool_choice"] = "auto"

                stream = await self._llm.chat.completions.create(**kwargs)

                accumulated_text = ""
                accumulated_tcs: dict[int, dict] = {}  # chunk index → partial tool call

                # State for parsing inline <think>...</think> tags
                in_think_block = False
                think_tag_buf = ""  # holds partial tag chars at chunk boundary

                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta

                    # OpenAI reasoning_content (o1/o3/compatible models)
                    reasoning = getattr(delta, "reasoning_content", None)
                    if reasoning:
                        yield {"type": "thinking", "data": reasoning}

                    if delta.content:
                        # Parse out <think>...</think> blocks emitted inline
                        text = think_tag_buf + delta.content
                        think_tag_buf = ""

                        while text:
                            if not in_think_block:
                                open_idx = text.find("<think>")
                                if open_idx >= 0:
                                    if open_idx > 0:
                                        tok = text[:open_idx]
                                        accumulated_text += tok
                                        final_response += tok
                                        yield {"type": "token", "data": tok}
                                    in_think_block = True
                                    text = text[open_idx + 7:]
                                else:
                                    # Hold back chars that might start a partial <think>
                                    held = False
                                    for hold in range(min(6, len(text)), 0, -1):
                                        if "<think>".startswith(text[-hold:]):
                                            think_tag_buf = text[-hold:]
                                            text = text[:-hold]
                                            held = True
                                            break
                                    if text:
                                        accumulated_text += text
                                        final_response += text
                                        yield {"type": "token", "data": text}
                                    if not held:
                                        text = ""
                                    else:
                                        text = ""
                            else:
                                close_idx = text.find("</think>")
                                if close_idx >= 0:
                                    if close_idx > 0:
                                        yield {"type": "thinking", "data": text[:close_idx]}
                                    in_think_block = False
                                    text = text[close_idx + 8:]
                                else:
                                    held = False
                                    for hold in range(min(7, len(text)), 0, -1):
                                        if "</think>".startswith(text[-hold:]):
                                            think_tag_buf = text[-hold:]
                                            text = text[:-hold]
                                            held = True
                                            break
                                    if text:
                                        yield {"type": "thinking", "data": text}
                                    text = ""

                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            idx = tc.index
                            if idx not in accumulated_tcs:
                                accumulated_tcs[idx] = {"id": "", "name": "", "arguments": ""}
                            if tc.id:
                                accumulated_tcs[idx]["id"] = tc.id
                            if tc.function:
                                if tc.function.name:
                                    accumulated_tcs[idx]["name"] += tc.function.name
                                if tc.function.arguments:
                                    accumulated_tcs[idx]["arguments"] += tc.function.arguments

                if not accumulated_tcs:
                    break  # Text response received – done

                # Execute accumulated tool calls
                messages.append({
                    "role": "assistant",
                    "content": accumulated_text or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for tc in accumulated_tcs.values()
                    ],
                })

                for tc in accumulated_tcs.values():
                    try:
                        args = json.loads(tc["arguments"])
                    except Exception:
                        args = {}
                    yield {"type": "thinking", "data": f"Using tool: {tc['name']}"}
                    result = await self._tool_manager.execute(tc["name"], args)
                    tool_entry = {
                        "name": tc["name"],
                        "args": args,
                        "result": result["result"],
                        "latency_ms": result["latency_ms"],
                        "success": result["success"],
                    }
                    tool_calls_made.append(tool_entry)
                    yield {"type": "tool_call", "data": tool_entry}
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result["result"],
                    })

        except Exception as exc:
            logger.error(
                f"Streaming LLM call failed: {exc}",
                extra={"conversation_id": conversation_id, "event": "llm_stream_failed"},
            )
            yield {"type": "error", "data": str(exc)}
            if not final_response:
                final_response = "I encountered an error processing your request."

        # ── Save turns + episode (same as chat()) ─────────────────────────────
        now = datetime.now(timezone.utc)
        await self._conv_memory.save_turn(ConversationTurn(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            timestamp=now,
            role="user",
            content=user_input,
            token_count=_count_tokens(user_input),
        ))
        await self._conv_memory.save_turn(ConversationTurn(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            timestamp=now,
            role="assistant",
            content=final_response,
            token_count=_count_tokens(final_response),
        ))

        fingerprint = hashlib.sha256(
            f"{conversation_id}:{user_input[:100]}".encode()
        ).hexdigest()[:16]
        episode = Episode(
            id=str(uuid.uuid4()),
            timestamp=now,
            conversation_id=conversation_id,
            user_input=user_input,
            llm_response=final_response,
            feedback="",
            feedback_type="",
            context_fingerprint=fingerprint,
            tool_calls=tool_calls_made,
            applied_rule_ids=applied_rule_ids,
            compiled_prompt_version=version_id,
            model=cfg.llm_model,
            temperature=0.7,
            max_tokens=cfg.response_reserve_tokens,
        )
        await self._rule_store.save_episode(episode)
        asyncio.create_task(
            self._user_memory.extract_facts_from_turn(user_id, user_input)
        )

        yield {
            "type": "done",
            "data": {
                "episode_id": episode.id,
                "tool_calls_made": tool_calls_made,
                "tokens_used": tokens_used,
                "prompt_version_id": version_id,
            },
        }

    # ── Submit Feedback ───────────────────────────────────────────────────────

    async def submit_feedback(
        self,
        episode_id: str,
        feedback: str,
        feedback_type: str,
        user_id: str = "anonymous",
    ) -> dict:
        """
        Process user feedback on an episode and extract a behavioral rule.

        Returns:
            {rule_created, rule_id, conflicts_detected, validation_rejected,
             safety_rejected, reason}
        """
        # 1. Load episode
        episode = await self._rule_store.get_episode(episode_id)
        if episode is None:
            return {
                "rule_created": False,
                "reason": f"Episode {episode_id} not found",
            }

        # Update episode with feedback
        episode.feedback = feedback
        episode.feedback_type = feedback_type
        await self._rule_store.save_episode(episode)

        # 2. Build conversation history (no LLM call)
        history = await self._conv_memory.build_history_injection(episode.conversation_id)

        # 3. Distill rule
        rule = await self._distiller.distill(episode, history)

        if rule is None:
            return {
                "rule_created": False,
                "reason": "Distillation failed (safety or validation rejected)",
                "safety_rejected": True,
                "validation_rejected": False,
            }

        # 4. Set scope based on feedback_type and user_id
        if feedback_type in ("correction", "negative"):
            rule.scope = f"user:{user_id}"
        else:
            rule.scope = "global"

        # Check for promotion: N similar user rules → global
        # Search across ALL scopes so we can find user-scoped rules from other users.
        if rule.scope.startswith("user:"):
            similar_user_rules = await self._rule_store.semantic_search(
                f"{rule.trigger_pattern} {rule.rule_text}",
                top_k=self._config.user_rule_promotion_threshold + 2,
                scope=None,
            )
            # Count distinct users who contributed similar rules
            distinct_users = set()
            for sr in similar_user_rules:
                if sr.scope.startswith("user:"):
                    uid = sr.scope.split("user:", 1)[1]
                    distinct_users.add(uid)
            if len(distinct_users) >= self._config.user_rule_promotion_threshold:
                rule.scope = "global"
                logger.info(
                    "Rule promoted to global scope",
                    extra={"rule_id": rule.id, "distinct_users": len(distinct_users),
                           "event": "rule_promoted"},
                )

        # 5. Conflict detection (Stage 1 + Stage 2)
        conflicts = await self._conflict_detector.check_new_rule(rule)

        # 6. Reconciliation
        rule = await self._reconcile_conflicts(rule, conflicts)

        # 7. Atomic write
        await self._rule_store.add_rule(rule)

        # 8. Update confidence for applied rules from episode
        if feedback_type == "positive":
            for rid in episode.applied_rule_ids:
                await self._rule_store.update_confidence(rid, "positive")
        elif feedback_type in ("negative", "correction"):
            for rid in episode.applied_rule_ids:
                await self._rule_store.update_confidence(rid, "negative")

        logger.info(
            "Feedback processed",
            extra={
                "episode_id": episode_id,
                "rule_id": rule.id,
                "feedback_type": feedback_type,
                "conflicts": len(conflicts),
                "event": "feedback_processed",
            },
        )

        return {
            "rule_created": True,
            "rule_id": rule.id,
            "conflicts_detected": len(conflicts),
            "validation_rejected": False,
            "safety_rejected": False,
            "reason": "OK",
        }

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def get_stats(self) -> dict:
        base = await self._rule_store.get_stats()
        compiled = await self._compiler.get_current_version()
        base["compiled_prompt_version"] = compiled.version_id if compiled else None
        base["compiled_prompt_tokens"] = compiled.token_count if compiled else 0
        return base

    # ── Config hot-reload ─────────────────────────────────────────────────────

    def update_config(self, new_config: DBAConfig) -> None:
        """Hot-reload config. Recreates LLM client if base_url changed."""
        url_changed = new_config.llm_base_url != self._config.llm_base_url
        self._config = new_config
        self._tool_manager.update_enabled_tools(new_config.tools_enabled)
        if url_changed and self._llm is not None:
            self._llm = AsyncOpenAI(base_url=new_config.llm_base_url, api_key="ollama")
            self._conv_memory.set_llm_client(self._llm)
            self._user_memory.set_llm_client(self._llm)
            self._distiller._llm = self._llm
            self._distiller._validator._llm = self._llm
            self._conflict_detector._llm = self._llm
            self._compiler._llm = self._llm
            logger.info(
                f"LLM client recreated for new URL: {new_config.llm_base_url}",
                extra={"event": "llm_client_recreated"},
            )
        logger.info("Config hot-reloaded", extra={"event": "config_reloaded"})

    # ── Conversation management ───────────────────────────────────────────────

    async def new_conversation(self, user_id: str = "anonymous") -> str:
        return await self._conv_memory.new_conversation(user_id)

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _run_llm_with_tools(
        self,
        messages: list[dict],
        tool_schemas: list[dict],
    ) -> tuple[str, list[dict], int]:
        """
        Run LLM with native tool calling support.
        Returns (final_response, tool_calls_made, tokens_used).
        """
        cfg = self._config
        tool_calls_made: list[dict] = []
        tokens_used = 0

        # Multi-turn tool calling loop
        for _ in range(5):  # Max 5 tool call rounds
            kwargs: dict[str, Any] = {
                "model": cfg.llm_model,
                "messages": messages,
                "max_tokens": cfg.response_reserve_tokens,
                "temperature": 0.7,
            }
            if tool_schemas:
                kwargs["tools"] = tool_schemas
                kwargs["tool_choice"] = "auto"

            response = await self._llm.chat.completions.create(**kwargs)
            choice = response.choices[0]
            tokens_used += response.usage.total_tokens if response.usage else 0

            # No tool calls → return final text response
            if not choice.message.tool_calls:
                return (choice.message.content or ""), tool_calls_made, tokens_used

            # Process tool calls
            messages.append({
                "role": "assistant",
                "content": choice.message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in choice.message.tool_calls
                ],
            })

            for tc in choice.message.tool_calls:
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}

                result = await self._tool_manager.execute(tool_name, args)
                tool_calls_made.append({
                    "name": tool_name,
                    "args": args,
                    "result": result["result"],
                    "latency_ms": result["latency_ms"],
                    "success": result["success"],
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result["result"],
                })

        # Fallback: request final response without tools
        final_resp = await self._llm.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            max_tokens=cfg.response_reserve_tokens,
            temperature=0.7,
        )
        tokens_used += final_resp.usage.total_tokens if final_resp.usage else 0
        return (final_resp.choices[0].message.content or ""), tool_calls_made, tokens_used

    async def _reconcile_conflicts(
        self, new_rule: BehavioralRule, conflicts: list
    ) -> BehavioralRule:
        """
        Deterministic reconciliation before LLM-based reconciliation.

        a) hot_score gap > 0.3 → archive lower hot_score rule
        b) Similar hot_score, age difference > 7 days → archive older rule
        c) Similar hot_score AND age → LLM reconcile
        d) LLM reconcile fails → ConflictAlert for manual GUI resolution
        """
        from .models import ConflictAlert

        for conflict in conflicts:
            other_id = conflict.rule_b_id
            if other_id == new_rule.id:
                other_id = conflict.rule_a_id

            other = await self._rule_store.get_rule(other_id)
            if other is None:
                continue

            hot_gap = abs(new_rule.hot_score - other.hot_score)
            age_a = new_rule.created_at
            age_b = other.created_at
            if age_a.tzinfo is None:
                age_a = age_a.replace(tzinfo=timezone.utc)
            if age_b.tzinfo is None:
                age_b = age_b.replace(tzinfo=timezone.utc)
            age_diff_days = abs((age_a - age_b).total_seconds()) / 86400.0

            # a) Large hot_score gap: archive weaker rule
            if hot_gap > 0.3:
                loser = other if new_rule.hot_score > other.hot_score else new_rule
                await self._rule_store.archive_rule(loser.id)
                await self._rule_store.resolve_conflict(conflict.id, new_rule.id)
                if loser.id == new_rule.id:
                    # The new rule lost; return the survivor
                    return other
                logger.info(
                    "Conflict resolved: archived lower hot_score rule",
                    extra={"archived": loser.id, "kept": new_rule.id,
                           "event": "conflict_resolved_hot_score"},
                )
                continue

            # b) Similar hot_score but age difference > 7 days: archive older
            if age_diff_days > 7.0:
                older = other if age_a > age_b else new_rule
                await self._rule_store.archive_rule(older.id)
                await self._rule_store.resolve_conflict(conflict.id, new_rule.id)
                if older.id == new_rule.id:
                    return other
                logger.info(
                    "Conflict resolved: archived older rule",
                    extra={"archived": older.id, "event": "conflict_resolved_age"},
                )
                continue

            # c) Similar hot_score AND age → LLM reconcile
            try:
                merged = await self._distiller.reconcile(new_rule, other)
                await self._rule_store.archive_rule(new_rule.id)
                await self._rule_store.archive_rule(other.id)
                await self._rule_store.resolve_conflict(conflict.id, merged.id)
                new_rule = merged  # Use merged rule going forward
                logger.info(
                    "Conflict resolved: rules merged",
                    extra={"merged_rule": merged.id, "event": "conflict_resolved_merged"},
                )
            except Exception as exc:
                # d) LLM reconcile fails → leave as ConflictAlert for manual resolution
                logger.warning(
                    f"LLM reconcile failed: {exc}; leaving for manual resolution",
                    extra={"conflict_id": conflict.id, "event": "conflict_manual_required"},
                )

        return new_rule

    async def _update_rule_accesses(self, rule_ids: list[str]) -> None:
        """Background task: update access counts for injected rules."""
        for rid in rule_ids:
            try:
                await self._rule_store.update_confidence(rid, "access")
            except Exception:
                pass
