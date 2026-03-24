"""
DBA System – Confidence Decay Engine (Beta-Binomial)

Confidence is derived from evidence counts using Beta-Binomial smoothing:
    confidence = (alpha + pos_count) / (alpha + beta + pos_count + neg_count)

Temporal decay acts on evidence counts:
    decayed_pos = pos_count × e^(-λ × days_elapsed)
    decayed_neg = neg_count × e^(-λ × days_elapsed)

hot_score = confidence × recency_factor × log1p(access_count)
    recency_factor = exp(-days_since_access / halflife_days)

Tier is auto-derived from hot_score thresholds.
Rules below archive_threshold are soft-deleted.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import aiosqlite
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from loguru import logger

from .config import DBAConfig
from .rule_store import RuleStore, _compute_confidence, _compute_hot_score, _derive_tier, _parse_dt


class DecayEngine:
    def __init__(self, rule_store: RuleStore, config: DBAConfig) -> None:
        self._store = rule_store
        self._config = config
        self._scheduler: AsyncIOScheduler | None = None

    async def apply_decay(self) -> None:
        """
        Apply exponential count decay to all active rules.
        Recompute confidence, hot_score, and tier.
        Archive rules below archive_threshold.
        """
        cfg = self._config
        now = datetime.now(timezone.utc)

        async with aiosqlite.connect(cfg.db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM rules WHERE archived=0"
            )

        archived_count = 0
        updated_count = 0

        for row in rows:
            r = dict(row)
            rule_id = r["id"]
            pos_count = r["pos_count"]
            neg_count = r["neg_count"]
            access_count = r["access_count"]
            created_at = _parse_dt(r["created_at"])
            last_accessed = _parse_dt(r["last_accessed"])

            # Ensure timezone-awareness
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            if last_accessed.tzinfo is None:
                last_accessed = last_accessed.replace(tzinfo=timezone.utc)

            days_elapsed = (now - created_at).total_seconds() / 86400.0

            # Apply exponential decay to evidence counts
            decay_factor = math.exp(-cfg.decay_lambda * days_elapsed)
            decayed_pos = pos_count * decay_factor
            decayed_neg = neg_count * decay_factor

            # Recompute confidence from decayed counts
            confidence = _compute_confidence(
                decayed_pos, decayed_neg, cfg.bb_alpha, cfg.bb_beta
            )

            # Recompute hot_score
            hot_score = _compute_hot_score(
                confidence, last_accessed, access_count, cfg.recency_halflife_days
            )

            tier = _derive_tier(hot_score, cfg.hot_threshold, cfg.cold_threshold)

            # Auto-archive below threshold
            if hot_score < cfg.archive_threshold:
                async with aiosqlite.connect(cfg.db_path) as db:
                    await db.execute(
                        "UPDATE rules SET archived=1, write_state='committed' WHERE id=?",
                        (rule_id,),
                    )
                    await db.commit()
                await self._store._chroma_delete(rule_id)
                archived_count += 1
                logger.info(
                    "Rule auto-archived by decay",
                    extra={
                        "rule_id": rule_id,
                        "hot_score": hot_score,
                        "event": "decay_archived",
                    },
                )
                continue

            # Write updated values back
            async with aiosqlite.connect(cfg.db_path) as db:
                await db.execute(
                    """
                    UPDATE rules SET
                        pos_count=?, neg_count=?, confidence=?, hot_score=?, tier=?
                    WHERE id=?
                    """,
                    (
                        max(0, round(decayed_pos)),
                        max(0, round(decayed_neg)),
                        confidence,
                        hot_score,
                        tier,
                        rule_id,
                    ),
                )
                await db.commit()
            updated_count += 1

        logger.info(
            "Decay cycle complete",
            extra={
                "updated": updated_count,
                "archived": archived_count,
                "event": "decay_cycle",
            },
        )

    async def schedule(self, repair_fn=None, summarize_fn=None) -> None:
        """
        Start APScheduler with decay, repair, and optional summarization jobs.
        """
        self._scheduler = AsyncIOScheduler()

        self._scheduler.add_job(
            self.apply_decay,
            "interval",
            hours=self._config.decay_interval_hours,
            id="decay_job",
            replace_existing=True,
        )

        if repair_fn is not None:
            self._scheduler.add_job(
                repair_fn,
                "interval",
                hours=1,
                id="repair_job",
                replace_existing=True,
            )

        if summarize_fn is not None:
            self._scheduler.add_job(
                summarize_fn,
                "interval",
                minutes=30,
                id="summarize_job",
                replace_existing=True,
            )

        self._scheduler.start()
        logger.info(
            "Decay scheduler started",
            extra={
                "decay_interval_hours": self._config.decay_interval_hours,
                "event": "scheduler_started",
            },
        )

    def stop(self) -> None:
        if self._scheduler and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("Decay scheduler stopped")
