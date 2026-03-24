"""
DBA System – Two-Stage Conflict Detector

Stage 1 – Deterministic (cheap, no LLM):
  a) ChromaDB semantic search for similar rules
  b) Filter candidates above overlap_threshold
  c) Cap at max_checks_per_rule candidates
  d) _fast_contradiction_check(): keyword negation + antonym pairs + sentiment

Stage 2 – LLM (only for Stage 1 candidates):
  _llm_contradiction_check(): structured JSON prompt
  Returns ConflictAlert if contradiction confirmed.

Per-rule cap prevents quadratic scaling.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from .config import DBAConfig
from .models import BehavioralRule, ConflictAlert
from .rule_store import RuleStore

# ─── Antonym pairs used in Stage 1 ────────────────────────────────────────────

_ANTONYM_PAIRS: list[tuple[str, str]] = [
    ("always", "never"),
    ("must", "must not"),
    ("should", "should not"),
    ("include", "exclude"),
    ("add", "remove"),
    ("enable", "disable"),
    ("start", "stop"),
    ("on", "off"),
    ("yes", "no"),
    ("true", "false"),
    ("allow", "deny"),
    ("allow", "forbid"),
    ("show", "hide"),
    ("expand", "collapse"),
    ("verbose", "brief"),
    ("long", "short"),
    ("formal", "informal"),
    ("active", "passive"),
]

# Positive/negative sentiment word lists for opposing sentiment check
_POSITIVE_WORDS = {
    "use", "include", "add", "enable", "always", "must", "should",
    "prefer", "emphasize", "provide", "give", "show", "explain",
}
_NEGATIVE_WORDS = {
    "avoid", "exclude", "remove", "disable", "never", "must not",
    "should not", "omit", "skip", "hide", "ignore", "prevent",
}


def _sentiment_polarity(text: str) -> float:
    """
    Rough sentiment polarity for contradiction detection.
    Returns value in [-1.0, +1.0]. Positive = directive, negative = prohibitive.
    """
    lower = text.lower()
    pos = sum(1 for w in _POSITIVE_WORDS if re.search(rf"\b{re.escape(w)}\b", lower))
    neg = sum(1 for w in _NEGATIVE_WORDS if re.search(rf"\b{re.escape(w)}\b", lower))
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


# LLM prompt – immutable (not used in fast check)
_LLM_CONTRADICTION_PROMPT = """
Do these two behavioral rules contradict each other?

Rule A: {rule_a}
Rule B: {rule_b}

Answer only in JSON: {{"contradicts": true/false, "score": 0.0-1.0, "reason": "..."}}
"""


class ConflictDetector:
    def __init__(
        self,
        rule_store: RuleStore,
        config: DBAConfig,
        llm_client=None,
    ) -> None:
        self._store = rule_store
        self._config = config
        self._llm = llm_client
        self._overlap_threshold = config.conflict_overlap_threshold
        self._max_checks = config.max_conflict_checks_per_rule

    async def check_new_rule(
        self, new_rule: BehavioralRule
    ) -> list[ConflictAlert]:
        """
        Run two-stage conflict detection for a newly added rule.
        Returns list of ConflictAlerts (one per confirmed conflict).
        """
        # Stage 1a: ChromaDB semantic search for similar rules (returns actual scores)
        similar_with_scores = await self._store.get_similar_rules(
            new_rule, threshold=self._overlap_threshold
        )

        # Stage 1b+c: Cap candidates
        candidates_with_scores = similar_with_scores[: self._max_checks]

        stage1_positives: list[tuple[BehavioralRule, float]] = []
        for candidate, similarity_score in candidates_with_scores:
            is_candidate = self._fast_contradiction_check(new_rule, candidate)
            if is_candidate:
                stage1_positives.append((candidate, similarity_score))

        logger.debug(
            "Stage 1 conflict detection complete",
            extra={
                "rule_id": new_rule.id,
                "candidates": len(candidates_with_scores),
                "stage1_positives": len(stage1_positives),
                "event": "conflict_stage1",
            },
        )

        alerts: list[ConflictAlert] = []

        # Stage 2: LLM check for Stage 1 positives
        for candidate, overlap_score in stage1_positives:
            if self._llm is not None:
                confirmed, score, reason = await self._llm_contradiction_check(
                    new_rule, candidate
                )
                stage = "stage2"
            else:
                # No LLM client: accept Stage 1 result as confirmation
                confirmed, score, reason = True, overlap_score, "Stage 1 only (no LLM)"
                stage = "stage1"

            if confirmed:
                alert = ConflictAlert(
                    id=str(uuid.uuid4()),
                    detected_at=datetime.now(timezone.utc),
                    rule_a_id=new_rule.id,
                    rule_b_id=candidate.id,
                    overlap_score=score,
                    status="pending",
                    resolution_rule_id=None,
                    detection_stage=stage,
                    reason=reason,
                )
                await self._store.save_conflict_alert(alert)
                alerts.append(alert)

                logger.info(
                    "Conflict detected",
                    extra={
                        "conflict_id": alert.id,
                        "rule_a": new_rule.id,
                        "rule_b": candidate.id,
                        "stage": stage,
                        "score": score,
                        "event": "conflict_confirmed",
                    },
                )

        return alerts

    def _fast_contradiction_check(
        self, rule_a: BehavioralRule, rule_b: BehavioralRule
    ) -> bool:
        """
        Stage 1 deterministic check – no LLM.

        Returns True if rule_a and rule_b are candidates for contradiction.
        Checks:
          1. Keyword negation: "must" vs "must not"
          2. Antonym pairs in text
          3. Shared trigger + opposing sentiment polarity
        """
        text_a = f"{rule_a.trigger_pattern} {rule_a.rule_text}".lower()
        text_b = f"{rule_b.trigger_pattern} {rule_b.rule_text}".lower()

        # Check 1: "must not" negation pattern
        has_must_a = bool(re.search(r"\bmust\b", text_a))
        has_must_not_a = bool(re.search(r"\bmust\s+not\b", text_a))
        has_must_b = bool(re.search(r"\bmust\b", text_b))
        has_must_not_b = bool(re.search(r"\bmust\s+not\b", text_b))

        if (has_must_a and not has_must_not_a) and (has_must_not_b or
                                                      (has_must_b and has_must_not_b)):
            return True
        if (has_must_b and not has_must_not_b) and (has_must_not_a):
            return True

        # Check 2: Antonym pairs – both terms appear across the two texts
        for word_a, word_b in _ANTONYM_PAIRS:
            pattern_a = rf"\b{re.escape(word_a)}\b"
            pattern_b = rf"\b{re.escape(word_b)}\b"
            cross1 = (
                bool(re.search(pattern_a, text_a)) and
                bool(re.search(pattern_b, text_b))
            )
            cross2 = (
                bool(re.search(pattern_b, text_a)) and
                bool(re.search(pattern_a, text_b))
            )
            if cross1 or cross2:
                return True

        # Check 3: Shared trigger tokens + opposing sentiment
        trigger_a = set(rule_a.trigger_pattern.lower().split())
        trigger_b = set(rule_b.trigger_pattern.lower().split())
        # Ignore purely grammatical stop words; keep semantic words like "when"/"if"
        # which convey conditionality in trigger patterns.
        stop_words = {"the", "a", "an", "is", "in", "on", "at", "to", "for", "of", "by", "with"}
        trigger_a -= stop_words
        trigger_b -= stop_words
        if trigger_a and trigger_b:
            overlap = len(trigger_a & trigger_b) / min(len(trigger_a), len(trigger_b))
            if overlap >= 0.4:  # Shared trigger context
                polarity_a = _sentiment_polarity(rule_a.rule_text)
                polarity_b = _sentiment_polarity(rule_b.rule_text)
                # Opposing sentiment: one strongly positive, other strongly negative
                if polarity_a > 0.3 and polarity_b < -0.3:
                    return True
                if polarity_a < -0.3 and polarity_b > 0.3:
                    return True

        return False

    async def _llm_contradiction_check(
        self, rule_a: BehavioralRule, rule_b: BehavioralRule
    ) -> tuple[bool, float, str]:
        """
        Stage 2 LLM check.
        Returns (contradicts: bool, score: float, reason: str).
        """
        prompt = _LLM_CONTRADICTION_PROMPT.format(
            rule_a=rule_a.rule_text,
            rule_b=rule_b.rule_text,
        )
        try:
            response = await self._llm.chat.completions.create(
                model=self._config.distiller_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.0,
            )
            raw = response.choices[0].message.content.strip()

            # Strip markdown fences
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return False, 0.0, "LLM returned no JSON"

            data = json.loads(match.group())
            contradicts = bool(data.get("contradicts", False))
            score = float(data.get("score", 0.0))
            reason = str(data.get("reason", ""))
            return contradicts, score, reason

        except Exception as exc:
            logger.warning(
                f"LLM contradiction check failed: {exc}",
                extra={
                    "rule_a": rule_a.id,
                    "rule_b": rule_b.id,
                    "event": "conflict_llm_failed",
                },
            )
            return False, 0.0, f"LLM error: {exc}"
