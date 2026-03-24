"""
DBA System – User Profile Memory (Fact Store)

Stores explicit, persistent facts about a user.
Unlike behavioral rules, user memory has NO decay – facts remain until
explicitly updated or deleted.

Facts are injected into the system prompt as a profile section.
Background extraction from conversation turns uses a lightweight LLM call.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

import aiosqlite
from loguru import logger

from .config import DBAConfig
from .models import UserMemoryEntry

# ─── Regex-based fast extraction (no LLM needed) ──────────────────────────────
# Each entry: (key, list_of_patterns). First capturing group = value.

_REGEX_PATTERNS: list[tuple[str, list[str]]] = [
    ("name", [
        # Only first-person self-identification. "ich bin" excluded (too ambiguous).
        r"(?:my name is|i(?:'m| am) called)\s+([A-Z][a-zA-Z\-]+)",
        r"(?:call me)\s+([A-Z][a-zA-Z\-]+)",
        r"(?:ich hei[ßs]e|mein name ist)\s+([A-ZÄÖÜ][a-zA-ZäöüÄÖÜß\-]+)",
    ]),
    ("birthday", [
        # DD.MM.YYYY / DD-MM-YYYY / DD/MM/YYYY – with optional German article (der/dem/die/am)
        r"(?:my birthday is|i was born on|mein geburtstag (?:ist|war)|ich bin am|ich wurde am|geboren am)\s+(?:der\s+|dem\s+|die\s+|am\s+)?(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})",
        # YYYY-MM-DD ISO format
        r"(?:my birthday is|i was born on|mein geburtstag (?:ist|war)|ich bin am|ich wurde am|geboren am)\s+(?:der\s+|dem\s+|die\s+|am\s+)?(\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})",
        # "ich/ich wurde am DD.MM.YYYY geboren" – explicit first-person only
        r"ich\s+(?:bin|wurde|war)\s+am\s+(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})\s+geboren",
        # "ich habe/hast am DATE Geburtstag" – first-person birthday phrasing
        r"ich\s+ha(?:be|st)\s+am\s+(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})\s+geburtstag",
        # "Geburtstag ist/war/am/: DATE" (e.g. "mein Geburtstag: 7.4.2015")
        r"(?:mein\s+)?geburtstag\s*(?:ist|war|am|:)\s*(?:der\s+|dem\s+|am\s+)?(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})",
    ]),
    ("dog_birthday", [
        # German: "mein Hund [name] hat/wurde am 7.4.2015 Geburtstag/geboren"
        r"(?:mein(?:em?)?\s+)?(?:hund|welpe|hündin)\s+(?:wurde am|hat am|ist am)\s+(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})\s*(?:geboren|geburtstag)?",
        r"(?:mein(?:em?)?\s+)?(?:hund|welpe|hündin)\s+\w+\s+(?:wurde am|hat am|ist am)\s+(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})\s*(?:geboren|geburtstag)?",
        # English: "my dog [name] was born on / has birthday on DATE"
        r"(?:my\s+)?(?:dog|puppy)\s+(?:was born\s+on|has (?:a )?birthday\s+on)\s+(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})",
        r"(?:my\s+)?(?:dog|puppy)\s+\w+\s+(?:was born\s+on|has (?:a )?birthday\s+on)\s+(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})",
    ]),
    ("role", [
        r"(?:i(?:'m| am) an?|i work as an?|ich arbeite als)\s+([a-zA-ZäöüÄÖÜß\s\-]+?(?:engineer|developer|designer|manager|architect|admin|scientist|analyst|consultant|student|researcher|devops|ops|cto|ceo|cfo|vp|director))",
    ]),
    ("language", [
        r"(?:please (?:respond|answer|reply) in|antworte (?:bitte )?auf|i prefer)\s+(german|english|french|spanish|dutch|italian|portuguese|russian|chinese|japanese|korean|deutsch|englisch|französisch|spanisch)",
    ]),
    ("vehicle", [
        # English: "I drive a Ford Kuga" / "I'm driving a BMW 3 Series"
        r"(?:i drive|i(?:'m| am) driving)(?: an?| a| my)?\s+([A-Z][a-zA-Z0-9\-]+(?:\s+[a-zA-Z0-9\-]+)?)",
        # German: "ich fahre einen Ford Kuga" / "mein Auto ist ein BMW"
        r"(?:ich fahre|ich fahre gerade)(?:\s+(?:einen?|eine|ein|das|die|den))?\s+([A-ZÄÖÜ][a-zA-ZäöüÄÖÜ0-9\-]+(?:\s+[a-zA-Z0-9\-]+)?)",
        r"(?:mein (?:auto|wagen|fahrzeug) ist(?: ein| eine| einer)?)(?:\s+(?:einen?|eine|ein))?\s+([A-ZÄÖÜ][a-zA-ZäöüÄÖÜ0-9\-]+(?:\s+[a-zA-Z0-9\-]+)?)",
    ]),
    ("location", [
        # English: "I live in Berlin" / "I'm from Munich"
        r"(?:i live in|i(?:'m| am) from|i(?:'m| am) based in)\s+([A-Z][a-zA-Z\s\-]+?)(?:\s*[,.]|$)",
        # German: "ich wohne in Berlin" / "ich komme aus München"
        r"(?:ich wohne in|ich lebe in|ich komme aus|ich bin aus)\s+([A-ZÄÖÜ][a-zA-ZäöüÄÖÜ\s\-]+?)(?:\s*[,.]|$)",
    ]),
]

# Regex confidence is intentionally higher than LLM confidence so explicit
# first-person statements always win over LLM inferences.
_REGEX_CONFIDENCE = 0.9

# LLM confidence cap – must stay below _REGEX_CONFIDENCE so LLM facts
# cannot silently overwrite facts the user stated explicitly.
_LLM_CONFIDENCE_CAP = 0.6


def _regex_extract(text: str) -> list[dict]:
    """Extract facts from text using regex patterns. Fast, no LLM."""
    facts: list[dict] = []
    for key, patterns in _REGEX_PATTERNS:
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                if not value:
                    continue
                # Proper nouns (names, brands, places) must start with an uppercase letter.
                # This prevents adverbs/adjectives ("gerne", "schnell") being captured when
                # re.IGNORECASE makes [A-Z] match lowercase in the capture group.
                if key in ("vehicle", "name", "location") and not value[0].isupper():
                    continue
                facts.append({"key": key, "value": value, "confidence": _REGEX_CONFIDENCE})
                break  # One match per key is enough
    return facts


# LLM supplement prompt – extracts facts not caught by regex patterns.
# Strictly first-person only to avoid extracting facts about third parties.
_EXTRACT_FACTS_PROMPT = """Extract facts about the USER or their PETS and close family members.
Include: first-person statements AND facts about the user's own pets, partner, or children.
Exclude: statements about unrelated people, strangers, or the AI itself.
Reply with a JSON array only, nothing else.

Format: [{{"key": "name", "value": "Alice", "confidence": 0.5}}]

Preferred keys (use these when applicable):
  name, role, preferred_language, location, tech_stack, birthday,
  vehicle, hobby, diet, pet, family_status, company, city, country,
  dog_name, dog_birthday, dog_breed, cat_name, cat_birthday, partner_name

For any other clear personal fact not covered above, use a short snake_case key.
Confidence must be at most 0.6. Return [] if the user says nothing about themselves or their pets/family.

Message: {message}

JSON array ([] if nothing to extract):"""


class UserMemory:
    def __init__(self, config: DBAConfig, db_path: str | None = None) -> None:
        self._config = config
        self._db_path = db_path or config.db_path
        self._llm_client = None

    def set_llm_client(self, client) -> None:
        self._llm_client = client

    # ── Public API ────────────────────────────────────────────────────────────

    async def upsert(
        self,
        user_id: str,
        key: str,
        value: str,
        source: str = "explicit",
        confidence: float = 1.0,
    ) -> None:
        """
        Insert or update a fact.
        Only overwrites if new confidence >= existing confidence.
        """
        now = datetime.now(timezone.utc).isoformat()
        entry_id = str(uuid.uuid4())

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            existing = await db.execute_fetchall(
                "SELECT confidence FROM user_memory WHERE user_id=? AND key=?",
                (user_id, key),
            )
            if existing:
                existing_confidence = existing[0]["confidence"]
                if confidence < existing_confidence:
                    # Skip lower-confidence update
                    return
                # Update
                await db.execute(
                    """
                    UPDATE user_memory SET value=?, source=?, confidence=?,
                        updated_at=?, last_used=?
                    WHERE user_id=? AND key=?
                    """,
                    (value, source, confidence, now, now, user_id, key),
                )
            else:
                # Insert
                await db.execute(
                    """
                    INSERT INTO user_memory
                        (id, user_id, key, value, source, confidence,
                         created_at, updated_at, last_used)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (entry_id, user_id, key, value, source, confidence, now, now, now),
                )
            await db.commit()

    async def get(self, user_id: str, key: str) -> UserMemoryEntry | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM user_memory WHERE user_id=? AND key=?",
                (user_id, key),
            )
        if not rows:
            return None
        r = dict(rows[0])
        return _row_to_entry(r)

    async def get_profile(self, user_id: str) -> dict[str, str]:
        """
        Return all facts for a user as flat dict {key: value}.
        Updates last_used for all returned entries.
        """
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM user_memory WHERE user_id=? ORDER BY key",
                (user_id,),
            )
            if rows:
                ids = [r["id"] for r in rows]
                placeholders = ",".join("?" * len(ids))
                await db.execute(
                    f"UPDATE user_memory SET last_used=? WHERE id IN ({placeholders})",
                    [now] + ids,
                )
                await db.commit()
        return {r["key"]: r["value"] for r in rows}

    async def get_all_entries(self, user_id: str) -> list[UserMemoryEntry]:
        """Return all UserMemoryEntry objects for a user (for history API)."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM user_memory WHERE user_id=? ORDER BY updated_at DESC",
                (user_id,),
            )
        return [_row_to_entry(dict(r)) for r in rows]

    async def delete(self, user_id: str, key: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "DELETE FROM user_memory WHERE user_id=? AND key=?",
                (user_id, key),
            )
            await db.commit()

    async def delete_all(self, user_id: str) -> None:
        """Delete all facts for a user ('Forget all' operation)."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "DELETE FROM user_memory WHERE user_id=?",
                (user_id,),
            )
            await db.commit()
        logger.info(
            "All user memory deleted",
            extra={"user_id": user_id, "event": "user_memory_deleted_all"},
        )

    async def build_profile_injection(self, user_id: str) -> str:
        """
        Return a formatted string for system prompt injection.
        Returns empty string if no facts exist for this user.
        """
        profile = await self.get_profile(user_id)
        if not profile:
            return ""
        lines = [f"  - {key}: {value}" for key, value in sorted(profile.items())]
        return "Known facts about this user:\n" + "\n".join(lines)

    async def extract_facts_from_turn(
        self, user_id: str, user_input: str
    ) -> None:
        """
        Background (non-blocking) fact extraction from a user message.
        Called asynchronously after each user turn; never in the chat path.

        Strategy:
        1. Regex patterns first (fast, reliable for common phrases)
        2. LLM fallback for anything not caught by regex (if client is set)
        """
        # Stage 1: Regex extraction – always runs, no LLM needed
        regex_facts = _regex_extract(user_input)
        await self._store_facts(user_id, regex_facts, source="inferred")

        # Stage 2: LLM supplement – extract facts not covered by regex.
        # Runs regardless of regex results; confidence ordering in upsert() prevents
        # LLM facts (capped at 0.6) from overwriting regex facts (0.9).
        if self._llm_client is None:
            return

        prompt = _EXTRACT_FACTS_PROMPT.format(message=user_input)
        try:
            response = await self._llm_client.chat.completions.create(
                model=self._config.distiller_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.0,
            )
            raw = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.debug(f"Fact extraction LLM failed: {exc}")
            return

        if not raw:
            return

        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return

        try:
            llm_facts: list[dict] = json.loads(match.group())
        except json.JSONDecodeError:
            return

        # Cap LLM confidence so it never overwrites higher-confidence regex facts.
        # Filter out non-dict items in case the LLM returned a malformed array.
        valid_facts = []
        for fact in llm_facts:
            if not isinstance(fact, dict):
                continue
            fact["confidence"] = min(float(fact.get("confidence", 0.5)), _LLM_CONFIDENCE_CAP)
            valid_facts.append(fact)
        await self._store_facts(user_id, valid_facts, source="inferred")

    async def _store_facts(
        self, user_id: str, facts: list[dict], source: str = "inferred"
    ) -> None:
        for fact in facts:
            key = str(fact.get("key", "")).strip().lower().replace(" ", "_")
            value = str(fact.get("value", "")).strip()
            confidence = float(fact.get("confidence", 0.7))
            if key and value:
                await self.upsert(
                    user_id=user_id,
                    key=key,
                    value=value,
                    source=source,
                    confidence=confidence,
                )
                logger.debug(
                    f"User fact stored: {key}={value!r}",
                    extra={
                        "user_id": user_id,
                        "key": key,
                        "source": source,
                        "event": "user_fact_inferred",
                    },
                )


# ── Private helpers ───────────────────────────────────────────────────────────

def _row_to_entry(r: dict) -> UserMemoryEntry:
    return UserMemoryEntry(
        id=r["id"],
        user_id=r["user_id"],
        key=r["key"],
        value=r["value"],
        source=r["source"],
        confidence=r["confidence"],
        created_at=datetime.fromisoformat(r["created_at"]),
        updated_at=datetime.fromisoformat(r["updated_at"]),
        last_used=datetime.fromisoformat(r["last_used"]),
    )
