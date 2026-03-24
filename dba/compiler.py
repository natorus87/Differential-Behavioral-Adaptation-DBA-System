"""
DBA System – Versioned System Prompt Compiler

Compiles active behavioral rules into a bullet-list system prompt.
Every compile creates a CompiledPromptVersion saved to SQLite.
Supports rollback to any previous version.
Output format is strictly bullet-list (NOT narrative) to prevent meaning drift.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import tiktoken
from loguru import logger

from .config import DBAConfig
from .models import BehavioralRule, CompiledPromptVersion
from .rule_store import RuleStore

# Fallback tokeniser when tiktoken model mapping fails for Qwen
_TIKTOKEN_MODEL = "cl100k_base"

_COMPILE_PROMPT = """
You are given behavioral rules an AI agent has learned from experience.
Compress them into a concise bullet-point guideline list (max {max_bullets} bullets, max 500 tokens total).

Rules:
{rules_formatted}

Output format (strict):
- [tag] Short actionable guideline (max 1 sentence)
- [tag] ...

Remove redundancies. Keep the most specific rules. Never invent rules not present in the input.
Preserve the tag prefix for each bullet.
"""


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base (closest to Qwen tokenizer)."""
    try:
        enc = tiktoken.get_encoding(_TIKTOKEN_MODEL)
        return len(enc.encode(text))
    except Exception:
        # Fallback: max of char-based and word-based estimates to avoid underestimation.
        # char/4 works for ASCII; word*1.3 handles punctuation-heavy or code content.
        return max(len(text) // 4, int(len(text.split()) * 1.3))


def _format_rule(rule: BehavioralRule) -> str:
    tag = rule.tags[0] if rule.tags else "general"
    return f"[{tag}] trigger: {rule.trigger_pattern} → {rule.rule_text}"


class PromptCompiler:
    def __init__(self, rule_store: RuleStore, config: DBAConfig, llm_client=None) -> None:
        self._store = rule_store
        self._config = config
        self._llm = llm_client

    async def compile(
        self, rules: list[BehavioralRule] | None = None
    ) -> CompiledPromptVersion:
        """
        Compile rules into a versioned bullet-list prompt.
        If rules is None, loads all active global rules ordered by hot_score.
        Supersedes the current active version.
        """
        if rules is None:
            rules = await self._store.get_all_active_rules(scope="global")
            # Sort by hot_score descending, take top N
            rules = sorted(rules, key=lambda r: r.hot_score, reverse=True)
            rules = rules[: self._config.max_compiled_bullets * 3]  # Oversample for LLM compression

        if not rules:
            # No rules: emit empty version
            return await self._save_empty_version()

        rules_formatted = "\n".join(_format_rule(r) for r in rules)
        prompt = _COMPILE_PROMPT.format(
            max_bullets=self._config.max_compiled_bullets,
            rules_formatted=rules_formatted,
        )

        compiled_text = ""
        if self._llm is not None:
            try:
                response = await self._llm.chat.completions.create(
                    model=self._config.distiller_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600,
                    temperature=0.2,
                )
                compiled_text = response.choices[0].message.content.strip()
            except Exception as exc:
                logger.error(
                    f"Compiler LLM call failed, using raw rules: {exc}",
                    extra={"event": "compiler_llm_failed"},
                )
                compiled_text = ""

        if not compiled_text:
            # Fallback: build bullet list directly from rules (no LLM)
            lines = []
            for rule in rules[: self._config.max_compiled_bullets]:
                tag = rule.tags[0] if rule.tags else "general"
                lines.append(f"- [{tag}] {rule.rule_text}")
            compiled_text = "\n".join(lines)

        # Enforce bullet-list format: strip any narrative that crept in
        compiled_text = self._enforce_bullet_format(compiled_text)

        token_count = int(_count_tokens(compiled_text) * self._config.tokenizer_padding_factor)
        source_rule_ids = [r.id for r in rules]
        now = datetime.now(timezone.utc)
        version_id = str(uuid.uuid4())

        new_version = CompiledPromptVersion(
            version_id=version_id,
            created_at=now,
            source_rule_ids=source_rule_ids,
            content=compiled_text,
            token_count=token_count,
            superseded_by=None,
        )

        # Supersede current active version
        current = await self._store.get_current_compiled_version()
        if current is not None:
            current.superseded_by = version_id
            await self._store.save_compiled_version(current)

        await self._store.save_compiled_version(new_version)

        logger.info(
            "Prompt compiled",
            extra={
                "version_id": version_id,
                "rules_count": len(rules),
                "token_count": token_count,
                "event": "prompt_compiled",
            },
        )
        return new_version

    async def get_current_version(self) -> CompiledPromptVersion | None:
        """Return the currently active compiled prompt version."""
        return await self._store.get_current_compiled_version()

    async def get_version(self, version_id: str) -> CompiledPromptVersion | None:
        return await self._store.get_compiled_version(version_id)

    async def rollback_to(self, version_id: str) -> None:
        """
        Restore a previous compiled version as the active one.
        Creates a new version entry that is a copy of the target, unsuperseded.
        """
        target = await self._store.get_compiled_version(version_id)
        if target is None:
            raise ValueError(f"Compiled version {version_id!r} not found")

        # Supersede current active
        current = await self._store.get_current_compiled_version()
        rollback_id = str(uuid.uuid4())
        if current is not None:
            current.superseded_by = rollback_id
            await self._store.save_compiled_version(current)

        # Create a fresh version from the target's content
        rollback_version = CompiledPromptVersion(
            version_id=rollback_id,
            created_at=datetime.now(timezone.utc),
            source_rule_ids=target.source_rule_ids,
            content=target.content,
            token_count=target.token_count,
            superseded_by=None,
        )
        await self._store.save_compiled_version(rollback_version)

        logger.info(
            "Prompt rolled back",
            extra={
                "rollback_to": version_id,
                "new_version_id": rollback_id,
                "event": "prompt_rollback",
            },
        )

    async def schedule_recompile(self, interval_hours: int | None = None) -> None:
        """
        Called by APScheduler. Recompiles from current active rules.
        interval_hours is informational only (scheduling managed by DecayEngine).
        """
        logger.info("Scheduled recompile triggered", extra={"event": "scheduled_recompile"})
        await self.compile()

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _save_empty_version(self) -> CompiledPromptVersion:
        now = datetime.now(timezone.utc)
        version_id = str(uuid.uuid4())
        version = CompiledPromptVersion(
            version_id=version_id,
            created_at=now,
            source_rule_ids=[],
            content="",
            token_count=0,
            superseded_by=None,
        )
        current = await self._store.get_current_compiled_version()
        if current is not None:
            current.superseded_by = version_id
            await self._store.save_compiled_version(current)
        await self._store.save_compiled_version(version)
        return version

    @staticmethod
    def _enforce_bullet_format(text: str) -> str:
        """
        Ensure output is bullet-list format.
        Strip lines that don't start with '-' (narrative paragraphs).
        If LLM produced no bullets at all, convert each non-empty line to a bullet.
        """
        lines = text.splitlines()
        has_bullets = any(line.strip().startswith("-") for line in lines)
        if not has_bullets:
            # Convert narrative lines to bullets so format is always consistent
            return "\n".join(
                f"- {line.strip()}" if line.strip() else ""
                for line in lines
            ).strip()
        bullet_lines = [
            line for line in lines
            if line.strip().startswith("-") or not line.strip()
        ]
        return "\n".join(bullet_lines).strip()
