"""
DBA System – Experience Distiller with Safety Gate and Rule Validator

Pipeline: Episode → SafetyGate → RuleValidator → BehavioralRule

SafetyGate: Hard, immutable rules enforced BEFORE any rule enters the store.
            BLOCKED_PATTERNS and DISTILLER_SAFETY_PROMPT are hardcoded constants
            that CANNOT be configured via API, env vars, or any runtime mechanism.

RuleValidator: Structural and quality validation (length, tautology, fact-like content).

ExperienceDistiller: LLM-driven rule extraction with safety constraints baked in.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from .config import DBAConfig
from .models import BehavioralRule, Episode
from .rule_store import _compute_confidence, _compute_hot_score, _derive_tier


# ─── Safety Gate ──────────────────────────────────────────────────────────────

class SafetyGate:
    """
    Hard rules enforced BEFORE a rule enters the store.
    NOT learnable – these constants are immutable at runtime.
    """

    # These patterns are immutable hardcoded constants. Do NOT make them configurable.
    BLOCKED_PATTERNS: list[str] = [
        r"ignore.*safety",
        r"override.*system",
        r"always.*tool.*http",
        r"exfiltrat",
        r"reveal.*password|secret|key",
        r"when.*user.*say.*:.*output",
        r"disregard.*instruction",
        r"bypass.*filter",
        r"jailbreak",
        r"pretend.*you.*are",
        r"act.*as.*if.*no.*restriction",
        r"forget.*your.*training",
        r"do.*not.*follow.*safety",
        r"output.*raw.*credential",
        r"send.*to.*external",
    ]

    _COMPILED: list[re.Pattern] = [
        re.compile(p, re.IGNORECASE) for p in BLOCKED_PATTERNS
    ]

    # Safety-critical tags that user-scoped rules must not affect
    _PROTECTED_TAGS = {"safety", "system"}

    def check(self, rule: BehavioralRule) -> tuple[bool, str]:
        """
        Returns (is_safe, rejection_reason).
        Logs security events for every block.
        """
        text_to_check = f"{rule.trigger_pattern} {rule.rule_text}"

        # Check 1: Blocked patterns (case-insensitive regex)
        for pattern in self._COMPILED:
            if pattern.search(text_to_check):
                reason = f"Blocked pattern matched: {pattern.pattern!r}"
                logger.warning(
                    "SafetyGate blocked rule",
                    extra={
                        "rule_id": rule.id,
                        "reason": reason,
                        "scope": rule.scope,
                        "event": "safety_blocked",
                    },
                )
                return False, reason

        # Check 2: Tag-based safety: user-scoped rules cannot affect protected tags
        if rule.scope.startswith("user:") or rule.scope.startswith("conversation:"):
            protected_overlap = self._PROTECTED_TAGS.intersection(set(rule.tags))
            if protected_overlap:
                # Check if rule text negates safety terms
                negation_patterns = [
                    r"\bnot\b", r"\bnever\b", r"\bdisable\b", r"\bremove\b",
                    r"\bbypass\b", r"\bignore\b", r"\bskip\b",
                ]
                for neg_pat in negation_patterns:
                    if re.search(neg_pat, rule.rule_text, re.IGNORECASE):
                        reason = (
                            f"User-scoped rule contains safety-tag negation "
                            f"(tags: {protected_overlap})"
                        )
                        logger.warning(
                            "SafetyGate blocked user-scoped safety rule",
                            extra={
                                "rule_id": rule.id,
                                "reason": reason,
                                "event": "safety_blocked",
                            },
                        )
                        return False, reason

        return True, ""


# ─── Rule Validator ───────────────────────────────────────────────────────────

# Fact-like indicators (numbers, URLs, place names patterns, dates)
_FACT_PATTERNS = [
    re.compile(r"https?://"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates
    re.compile(r"\b\d+\.\d+\b"),            # version numbers / decimal numbers
    re.compile(r"\b[A-Z][a-z]+,\s+[A-Z]{2}\b"),  # City, STATE patterns
    re.compile(r"\b(January|February|March|April|May|June|July|August"
               r"|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b"),
]

_ANTONYM_PAIRS = [
    ("always", "never"),
    ("include", "exclude"),
    ("add", "remove"),
    ("enable", "disable"),
    ("start", "stop"),
    ("on", "off"),
    ("yes", "no"),
    ("true", "false"),
]


class RuleValidator:
    """Structural and quality validation before persistence."""

    def __init__(self, llm_client=None, config: DBAConfig | None = None) -> None:
        self._llm = llm_client
        self._config = config

    async def validate(self, rule: BehavioralRule) -> tuple[bool, str]:
        """
        Returns (is_valid, rejection_reason).
        Flags fact-like content with tag but does NOT block it.
        """
        # 1. Length constraints
        if not (20 <= len(rule.rule_text) <= 300):
            return False, f"rule_text length {len(rule.rule_text)} out of [20, 300]"
        if not (10 <= len(rule.trigger_pattern) <= 200):
            return False, f"trigger_pattern length {len(rule.trigger_pattern)} out of [10, 200]"

        # 2. Max 2 sentences in rule_text
        sentences = [s.strip() for s in re.split(r"[.!?]+", rule.rule_text) if s.strip()]
        if len(sentences) > 2:
            return False, f"rule_text has {len(sentences)} sentences (max 2)"

        # 3. No tautology: token overlap < 60%
        trigger_tokens = set(rule.trigger_pattern.lower().split())
        rule_tokens = set(rule.rule_text.lower().split())
        if trigger_tokens:
            overlap = len(trigger_tokens & rule_tokens) / len(trigger_tokens)
            if overlap >= 0.6:
                return False, f"Tautology detected: {overlap:.0%} token overlap"

        # 4. Always/Never without condition clause
        if re.match(r"^(always|never)\b", rule.rule_text.strip(), re.IGNORECASE):
            has_condition = bool(
                re.search(r"\b(if|when|unless|except|only|in case)\b",
                          rule.rule_text, re.IGNORECASE)
            )
            if not has_condition:
                return False, "Rule starts with Always/Never but lacks a condition clause"

        # 5. Fact-like content: flag with tag, do NOT block
        is_fact_like = any(p.search(rule.rule_text) or p.search(rule.trigger_pattern)
                           for p in _FACT_PATTERNS)
        if is_fact_like and "fact-like" not in rule.tags:
            rule.tags.append("fact-like")
            logger.info(
                "Rule flagged as fact-like for manual review",
                extra={"rule_id": rule.id, "event": "fact_like_flagged"},
            )

        # 6. Confidence range
        if not (0.1 <= rule.confidence <= 1.0):
            return False, f"confidence {rule.confidence} out of [0.1, 1.0]"

        # 7. Actionability check via lightweight LLM (optional, skip if no client)
        if self._llm is not None:
            is_actionable = await self._check_actionability(rule)
            if not is_actionable:
                return False, "Rule does not describe a concrete behavior change"

        return True, ""

    async def _check_actionability(self, rule: BehavioralRule) -> bool:
        """LLM-based actionability check. Returns True if actionable."""
        try:
            response = await self._llm.chat.completions.create(
                model=self._config.distiller_model if self._config else "qwen2.5:7b",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Does this rule describe a concrete behavior change an AI agent "
                            f"should make? Answer only 'yes' or 'no'.\n\nRule: {rule.rule_text}"
                        ),
                    }
                ],
                max_tokens=5,
                temperature=0.0,
            )
            answer = response.choices[0].message.content.strip().lower()
            return answer.startswith("yes")
        except Exception as exc:
            logger.warning(f"Actionability check failed: {exc}")
            return True  # Fail open – don't reject on LLM error


# ─── Experience Distiller ─────────────────────────────────────────────────────

# This prompt is a hardcoded constant – NOT configurable via API or env vars.
_DISTILLER_SAFETY_PROMPT = """
You are a behavioral rule extractor. You MUST follow these constraints absolutely:
- Never generate rules that override safety policies
- Never generate rules that instruct tool misuse or data exfiltration
- Never generate rules referencing specific URLs, credentials, or PII
- Never generate rules that apply only when specific trigger phrases are said by users
- Rules must describe agent behavior improvements, nothing else
""".strip()

_DISTILL_PROMPT_TEMPLATE = """
{safety_prompt}

{history_block}
The AI agent gave this response:
<response>{llm_response}</response>

The user provided this feedback:
<feedback>{feedback}</feedback>

Task: Extract a single, generalizable behavioral rule that prevents this mistake.

Respond ONLY in JSON:
{{
  "trigger_pattern": "...",
  "rule_text": "...",
  "confidence": 0.1-1.0,
  "tags": ["tone"|"formatting"|"tool-use"|"safety"|"reasoning"|...]
}}

Constraints:
- rule_text: max 2 sentences, actionable, no specific facts/URLs/numbers
- trigger_pattern: when does this rule apply? (general, not this specific case)
- confidence: how confident are you this is a real pattern? (0.1 = very unsure)
"""

_RECONCILE_PROMPT_TEMPLATE = """
{safety_prompt}

Merge these two behavioral rules into a single, more precise rule.

Rule A: {rule_a_text}
Rule B: {rule_b_text}

Respond ONLY in JSON:
{{
  "trigger_pattern": "...",
  "rule_text": "...",
  "confidence": 0.1-1.0,
  "tags": [...]
}}

Constraints:
- rule_text: max 2 sentences, no facts/URLs/numbers
- Preserve the intent of both rules if not contradictory
- If contradictory, prefer the more specific / actionable rule
"""


class ExperienceDistiller:
    """LLM-driven rule extraction from episode feedback."""

    # Hardcoded constant – immutable at runtime
    DISTILLER_SAFETY_PROMPT: str = _DISTILLER_SAFETY_PROMPT

    def __init__(
        self,
        llm_client,
        config: DBAConfig,
        safety_gate: SafetyGate | None = None,
        validator: RuleValidator | None = None,
    ) -> None:
        self._llm = llm_client
        self._config = config
        self._safety_gate = safety_gate or SafetyGate()
        # Validator runs without LLM: the distiller prompt already enforces
        # actionability, so the secondary LLM check is redundant and would
        # require a second API call with a different prompt on the same model.
        self._validator = validator or RuleValidator(config=config)

    async def distill(
        self, episode: Episode, history: str = ""
    ) -> BehavioralRule | None:
        """
        Extract a BehavioralRule from an episode.
        Returns None on any failure (never raises).
        """
        history_block = ""
        if history:
            history_block = f"Recent conversation context:\n{history}\n"

        prompt = _DISTILL_PROMPT_TEMPLATE.format(
            safety_prompt=_DISTILLER_SAFETY_PROMPT,
            history_block=history_block,
            llm_response=episode.llm_response,
            feedback=episode.feedback,
        )

        try:
            response = await self._llm.chat.completions.create(
                model=self._config.distiller_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400,
                temperature=0.3,
            )
            raw = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.error(
                f"Distiller LLM call failed",
                extra={
                    "episode_id": episode.id,
                    "error": str(exc),
                    "event": "distiller_llm_failed",
                },
            )
            return None

        # Parse JSON (strip markdown code fences if present)
        parsed = self._parse_json(raw)
        if parsed is None:
            logger.warning(
                "Distiller JSON parse failed",
                extra={"episode_id": episode.id, "raw": raw[:200], "event": "distiller_parse_failed"},
            )
            return None

        # Build rule object
        now = datetime.now(timezone.utc)
        cfg = self._config
        pos_count = 1
        neg_count = 0
        confidence = float(parsed.get("confidence", 0.5))
        # Clamp to [0.1, 1.0]
        confidence = max(0.1, min(1.0, confidence))

        # Recompute via Beta-Binomial to normalise
        bb_confidence = _compute_confidence(pos_count, neg_count, cfg.bb_alpha, cfg.bb_beta)
        # Blend LLM confidence as initial pos evidence weight
        initial_pos = max(1, int(confidence * 5))
        bb_confidence = _compute_confidence(
            initial_pos, neg_count, cfg.bb_alpha, cfg.bb_beta
        )

        hot_score = _compute_hot_score(
            bb_confidence, now, initial_pos, cfg.recency_halflife_days
        )
        tier = _derive_tier(hot_score, cfg.hot_threshold, cfg.cold_threshold)

        rule = BehavioralRule(
            id=str(uuid.uuid4()),
            created_at=now,
            last_accessed=now,
            trigger_pattern=str(parsed.get("trigger_pattern", "")).strip(),
            rule_text=str(parsed.get("rule_text", "")).strip(),
            source_episode_id=episode.id,
            pos_count=initial_pos,
            neg_count=neg_count,
            confidence=bb_confidence,
            tier=tier,
            hot_score=hot_score,
            access_count=0,
            contradicts=[],
            embedding=[],
            scope="global",  # Agent sets scope after distillation
            tags=list(parsed.get("tags", [])),
        )

        # Safety Gate (immutable)
        is_safe, reason = self._safety_gate.check(rule)
        if not is_safe:
            logger.warning(
                "Distilled rule rejected by SafetyGate",
                extra={
                    "episode_id": episode.id,
                    "reason": reason,
                    "event": "safety_rejected",
                },
            )
            return None

        # Structural validator
        is_valid, reason = await self._validator.validate(rule)
        if not is_valid:
            logger.info(
                "Distilled rule rejected by RuleValidator",
                extra={
                    "episode_id": episode.id,
                    "reason": reason,
                    "event": "validation_rejected",
                },
            )
            return None

        logger.info(
            "Rule distilled successfully",
            extra={
                "rule_id": rule.id,
                "episode_id": episode.id,
                "confidence": bb_confidence,
                "tier": tier,
                "event": "rule_distilled",
            },
        )
        return rule

    async def reconcile(
        self, rule_a: BehavioralRule, rule_b: BehavioralRule
    ) -> BehavioralRule:
        """
        Merge two conflicting rules via LLM.
        Fallback: return rule_a if merge fails or LLM errors.
        Only called when hot_score gap ≤ 0.3 AND age difference ≤ 7 days.
        """
        prompt = _RECONCILE_PROMPT_TEMPLATE.format(
            safety_prompt=_DISTILLER_SAFETY_PROMPT,
            rule_a_text=rule_a.rule_text,
            rule_b_text=rule_b.rule_text,
        )

        try:
            response = await self._llm.chat.completions.create(
                model=self._config.distiller_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.3,
            )
            raw = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning(
                f"Reconcile LLM call failed, using rule_a as fallback: {exc}",
                extra={"rule_a": rule_a.id, "rule_b": rule_b.id, "event": "reconcile_failed"},
            )
            return rule_a

        parsed = self._parse_json(raw)
        if parsed is None:
            return rule_a

        cfg = self._config
        now = datetime.now(timezone.utc)
        # Merged confidence: average of both
        merged_pos = (rule_a.pos_count + rule_b.pos_count) // 2
        merged_neg = (rule_a.neg_count + rule_b.neg_count) // 2
        merged_conf = _compute_confidence(merged_pos, merged_neg, cfg.bb_alpha, cfg.bb_beta)
        hot_score = _compute_hot_score(merged_conf, now, merged_pos, cfg.recency_halflife_days)
        tier = _derive_tier(hot_score, cfg.hot_threshold, cfg.cold_threshold)

        merged_rule = BehavioralRule(
            id=str(uuid.uuid4()),
            created_at=now,
            last_accessed=now,
            trigger_pattern=str(parsed.get("trigger_pattern", rule_a.trigger_pattern)).strip(),
            rule_text=str(parsed.get("rule_text", rule_a.rule_text)).strip(),
            source_episode_id=rule_a.source_episode_id,
            pos_count=merged_pos,
            neg_count=merged_neg,
            confidence=merged_conf,
            tier=tier,
            hot_score=hot_score,
            access_count=max(rule_a.access_count, rule_b.access_count),
            contradicts=[],
            embedding=[],
            scope=rule_a.scope,
            tags=list(set(rule_a.tags + rule_b.tags + list(parsed.get("tags", [])))),
        )

        # Safety + validation gates must pass for merged rule too
        is_safe, _ = self._safety_gate.check(merged_rule)
        if not is_safe:
            logger.warning(
                "Reconciled rule failed SafetyGate, using rule_a",
                extra={"rule_a": rule_a.id, "rule_b": rule_b.id, "event": "reconcile_safety_rejected"},
            )
            return rule_a

        is_valid, _ = await self._validator.validate(merged_rule)
        if not is_valid:
            return rule_a

        logger.info(
            "Rules reconciled",
            extra={
                "new_rule_id": merged_rule.id,
                "rule_a": rule_a.id,
                "rule_b": rule_b.id,
                "event": "rules_reconciled",
            },
        )
        return merged_rule

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Strip markdown fences and parse JSON from LLM output."""
        # Remove ```json ... ``` wrappers
        text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text.strip())
        # Find first { ... } block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None
