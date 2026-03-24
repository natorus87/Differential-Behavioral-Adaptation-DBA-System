# Differential Behavioral Adaptation (DBA) System — Developer Reference

A runtime learning layer for small LLMs (3B–7B) that learns **behavioral rules** from user feedback — without fine-tuning. Rules are stored with confidence scores that decay over time, conflicts are detected and resolved automatically, and rules are injected into the system prompt at runtime.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Project Structure](#2-project-structure)
3. [Python Modules](#3-python-modules)
4. [Data Models](#4-data-models)
5. [Database Schema](#5-database-schema)
6. [API Endpoints](#6-api-endpoints)
7. [Frontend](#7-frontend)
8. [Docker & Deployment](#8-docker--deployment)
9. [Configuration (DBAConfig)](#9-configuration-dbaconfig)
10. [Data Flow: Chat](#10-data-flow-chat)
11. [Data Flow: Feedback → Rule](#11-data-flow-feedback--rule)
12. [Security Model](#12-security-model)
13. [Key Design Decisions](#13-key-design-decisions)
14. [Background Jobs](#14-background-jobs)
15. [Important Constants](#15-important-constants)

---

## 1. Architecture Overview

```
Browser (React + Vite)
        │  REST /api/*   WebSocket /ws/chat/{id}
        ▼
  nginx (port 5173)
        │
        ▼
  FastAPI api.py (port 8000)
        │
        ▼
  DBAAgent  ─────────────────────────────────────────────
  │                                                       │
  ├─ RuleStore          ← ChromaDB (vectors) + SQLite    │
  ├─ ConversationMemory ← SQLite                         │
  ├─ UserMemory         ← SQLite                         │
  ├─ ToolManager        ← in-memory registry             │
  ├─ ExperienceDistiller← calls distiller LLM            │
  ├─ ConflictDetector   ← ChromaDB search + LLM          │
  ├─ PromptCompiler     ← SQLite versioned prompts       │
  └─ DecayEngine        ← APScheduler background jobs    │
                                                         │
  AsyncOpenAI client ────────────────────────────────────
  (points to Ollama or any OpenAI-compatible endpoint)
```

### Token Budget — Priority Order (P1 highest)

| Priority | Content | Default Budget |
|----------|---------|---------------|
| P1 | Base system prompt | 400 tokens |
| P2 | User profile / memory | 200 tokens |
| P3 | Hot behavioral rules | 500 tokens |
| P4 | Tool definitions | 600 tokens |
| P5 | Conversation history | 2000 tokens |
| P6 | Warm rules | Remaining |

---

## 2. Project Structure

```
/
├── api.py                      # FastAPI app, all REST + WebSocket endpoints
├── dba/
│   ├── config.py               # DBAConfig dataclass + hot-reload
│   ├── models.py               # All dataclasses (Episode, BehavioralRule, …)
│   ├── dba_agent.py            # Main orchestrator, chat(), chat_stream(), submit_feedback()
│   ├── rule_store.py           # Hybrid ChromaDB + SQLite rule storage
│   ├── user_memory.py          # Per-user fact store (regex + LLM extraction)
│   ├── conversation_memory.py  # Long-term chat history + background summarization
│   ├── tool_manager.py         # Plugin tool system (weather, web search, datetime)
│   ├── compiler.py             # Versioned compiled prompt from active rules
│   ├── decay_engine.py         # Beta-Binomial decay + APScheduler jobs
│   ├── distiller.py            # SafetyGate, RuleValidator, ExperienceDistiller
│   └── conflict_detector.py    # Two-stage conflict detection
├── frontend/
│   ├── src/
│   │   ├── views/
│   │   │   ├── Chat.tsx        # Chat UI — WebSocket streaming, localStorage
│   │   │   ├── RuleExplorer.tsx
│   │   │   ├── Stats.tsx
│   │   │   └── Settings.tsx
│   │   ├── components/
│   │   │   ├── MessageBubble.tsx    # Renders markdown, thinking block, feedback
│   │   │   ├── ThinkingBlock.tsx    # Collapsible DBA pipeline + LLM think steps
│   │   │   ├── ToolCallBlock.tsx
│   │   │   └── …
│   │   ├── api/client.ts       # All REST + WebSocket helpers
│   │   └── App.tsx             # Router, sidebar, conversation history
│   ├── nginx.conf              # Proxy /api → backend:8000, /ws → ws://backend:8000
│   └── vite.config.ts          # Dev proxy: /api + /ws → localhost:8000
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
└── requirements.txt
```

---

## 3. Python Modules

### `dba_agent.py` — Orchestrator

Main entry point for all agent interactions.

**Public API:**
```python
await agent.initialize()
await agent.shutdown()

# Non-streaming chat (REST /chat)
result = await agent.chat(user_input, conversation_id, user_id)
# → {response, episode_id, tool_calls_made, tokens_used, prompt_version_id}

# Streaming chat (WebSocket /ws/chat/{id})
async for event in agent.chat_stream(user_input, conversation_id, user_id):
    # event types: "thinking" | "token" | "tool_call" | "done" | "error"

await agent.submit_feedback(episode_id, feedback, feedback_type, user_id)
await agent.new_conversation(user_id) → str
await agent.get_stats() → dict
agent.update_config(new_config)  # Hot-reload, no restart
```

**`chat_stream()` event protocol:**
| Type | Data | When |
|------|------|------|
| `thinking` | `str` | DBA pipeline steps (profile, rules, …) AND inline LLM `<think>` content |
| `tool_call` | `{name, args, result, latency_ms, success}` | After each tool execution |
| `token` | `str` | Each streamed text token from LLM |
| `done` | `{episode_id, tool_calls_made, tokens_used, prompt_version_id}` | End of response |
| `error` | `str` | On exception |

**Thinking events emitted per request:**
1. "Loading user profile..."
2. User profile facts (key: value pairs from UserMemory)
3. "Loading behavioral rules..."
4. Each active rule with tag, confidence%, and rule text — OR "No behavioral rules active yet"
5. "Using tool: {name}" before each tool call (type=thinking)

**LLM Reasoning detection in `chat_stream`:**
- `delta.reasoning_content` present → emit as `thinking` (OpenAI o1/o3 + compatible models)
- `<think>...</think>` in streamed text → strip from visible content, emit as `thinking` (DeepSeek-R1/QwQ style)

---

### `rule_store.py` — Hybrid Storage

Combines ChromaDB (semantic search) with SQLite (metadata, FTS5 fallback).

**Write protocol (Eventual Consistency):**
1. SQLite INSERT with `write_state='pending'`
2. ChromaDB upsert
3. SQLite UPDATE `write_state='committed'`
- Failure → `write_state='failed'`, repair job retries hourly

**Graceful degradation:**
- ChromaDB up → cosine similarity search
- ChromaDB down → SQLite FTS5 full-text search fallback

**Key methods:**
```python
await store.add_rule(rule)               # Idempotent upsert
await store.semantic_search(query, top_k, scope)
await store.get_hot_rules(limit, scope)  # For prompt injection
await store.update_confidence(rule_id, event)  # "positive"|"negative"|"access"
await store.archive_rule(rule_id)        # Soft delete
await store.get_pending_conflicts()
await store.repair_pending_writes() → int
```

---

### `user_memory.py` — Per-User Facts

Facts have **no decay** unlike behavioral rules.

**Extraction pipeline (two stages):**
1. **Regex** (confidence 0.9) — fast, no LLM call
   - Keys: `name`, `birthday`, `dog_name`, `dog_birthday`, `dog_breed`, `role`, `language`, `vehicle`, `location`, `partner_name`
   - First-person constraint on birthday: `ich\s+(?:bin|wurde|war)\s+am\s+... geboren` (prevents dog sentences matching)
2. **LLM supplement** (confidence capped at 0.6) — fills regex gaps
   - Keys: `name`, `occupation`, `location`, `language`, `expertise`, `dog_name`, `dog_birthday`, `dog_breed`, `cat_name`, `cat_birthday`, `partner_name`

**Confidence ordering (higher wins on upsert):**
```
Explicit API (1.0) > Regex (0.9) > LLM inferred (0.5-0.6)
```

---

### `conversation_memory.py` — History

**Critical rule:** `build_history_injection()` **never makes LLM calls** — reads cached data only.

- Summarization triggered when non-archived tokens > `summarize_threshold_tokens` (1600)
- Summarization enqueued async, processed by APScheduler every 30 min
- History injection: cached summary first, then recent turns trimmed to budget

---

### `tool_manager.py` — Tools

**Built-in tools:**
| Tool | Parameters | Returns |
|------|-----------|---------|
| `get_weather` | `location: str` | Current weather + 24h forecast |
| `web_search` | `query: str`, `max_results: int = 5` | Web search results |
| `get_datetime` | `timezone_name: str = "UTC"` | Current date/time/weekday |

All tools use native OpenAI tool-calling format. Config `tools_enabled` list controls which are active (supports hot-reload).

---

### `compiler.py` — Prompt Compiler

Compiles active rules into a versioned bullet-list prompt.

**Output format (strict bullets only, no narrative):**
```
- [reasoning] Bei OOMKilled zuerst Memory-Trend prüfen.
- [tone] Auf Deutsch antworten, wenn User Deutsch schreibt.
- [tool-use] Web-Suche nur bei expliziten Faktenanfragen.
```

Max 15 bullets, 500 tokens. LLM compresses if needed; falls back to direct formatting.
Previous version marked `superseded_by`. Rollback supported via API.

---

### `decay_engine.py` — Beta-Binomial Decay

```
decayed_pos = pos_count × e^(−λ × days_elapsed)      # λ = 0.02
decayed_neg = neg_count × e^(−λ × days_elapsed)
confidence  = (α + decayed_pos) / (α + β + decayed_pos + decayed_neg)
hot_score   = confidence × recency_factor × log1p(access_count)
recency_factor = exp(−days_since_access / halflife_days)   # halflife = 7
```

Evidence halves every ~35 days. Rules auto-archive when `hot_score < 0.05`.

---

### `distiller.py` — Rule Extraction

**SafetyGate** — 15 hardcoded regex patterns, immutable, cannot be bypassed via API or config:
```
ignore.*safety, override.*system, always.*tool.*http, exfiltrat,
reveal.*password|secret|key, when.*user.*say.*:.*output,
disregard.*instruction, bypass.*filter, jailbreak,
pretend.*you.*are, act.*as.*if.*no.*restriction,
forget.*your.*training, do.*not.*follow.*safety,
output.*raw.*credential, send.*to.*external
```

**RuleValidator** checks: length 20–300 chars, not a tautology, no URLs/dates/PII/version numbers, not too similar to existing rules.

---

### `conflict_detector.py` — Two-Stage Detection

- **Stage 1 (free):** ChromaDB similarity search → keyword/antonym/sentiment checks
  - Antonym pairs: `always/never`, `allow/deny`, `enable/disable`, `show/hide`, `verbose/brief`, `formal/informal`, … (16 pairs)
- **Stage 2 (LLM):** Only on Stage 1 candidates → LLM judgment `{contradicts: bool, score, reason}`

**Reconciliation (in DBAAgent):**
1. hot_score gap > 0.3 → archive weaker
2. Similar scores, age diff > 7 days → archive older
3. Similar on both → LLM merge
4. LLM fails → ConflictAlert for manual resolution via UI

---

## 4. Data Models

Defined in `dba/models.py`:

```python
BehavioralRule:
    id, created_at, last_accessed
    trigger_pattern, rule_text
    source_episode_id
    pos_count, neg_count          # Evidence counts
    confidence                    # Derived: Beta-Binomial
    tier                          # Derived: "hot"|"warm"|"cold"
    hot_score                     # Derived: confidence × recency × usage
    access_count
    contradicts: list[str]        # Conflicting rule IDs
    embedding: list[float]        # Stored in ChromaDB
    scope                         # "global" | "user:{id}" | "conversation:{id}"
    tags: list[str]               # ["tone","reasoning","tool-use","safety",…]

Episode:
    id, timestamp, conversation_id
    user_input, llm_response
    feedback, feedback_type       # Filled after user provides feedback
    context_fingerprint           # SHA256(conv_id:user_input[:100])
    tool_calls: list[dict]        # [{name,args,result,latency_ms,success}]
    applied_rule_ids: list[str]
    compiled_prompt_version, model, temperature, max_tokens

ConversationTurn:
    id, conversation_id, timestamp, role, content, token_count
    archived: bool

ConflictAlert:
    id, detected_at, rule_a_id, rule_b_id, overlap_score
    status                        # "pending"|"resolved"|"ignored"
    resolution_rule_id
    detection_stage               # "stage1"|"stage2"
    reason: str

CompiledPromptVersion:
    version_id, created_at, source_rule_ids
    content                       # Bullet-list
    token_count
    superseded_by                 # Next version ID

UserMemoryEntry:
    id, user_id, key, value
    source                        # "explicit"|"inferred"
    confidence                    # 1.0 explicit, 0.5–0.9 inferred
    created_at, updated_at, last_used
```

---

## 5. Database Schema

### SQLite (`dba_metadata.db`)

**`rules`** — Behavioral rules metadata
```sql
id TEXT PK, trigger_pattern, rule_text, scope, tags (JSON),
confidence, hot_score, pos_count, neg_count, tier,
access_count, created_at, last_accessed, source_episode_id,
contradicts (JSON), write_state (pending|committed|failed),
archived INTEGER DEFAULT 0
```

**`rules_fts`** — FTS5 virtual table (auto-synced via SQL triggers)
```sql
rule_id UNINDEXED, trigger_pattern, rule_text
```

**`episodes`** — All chat interactions
```sql
id, timestamp, conversation_id, user_input, llm_response,
feedback, feedback_type, context_fingerprint,
tool_calls (JSON), applied_rule_ids (JSON),
compiled_prompt_version, model, temperature, max_tokens
```

**`conversation_turns`** — Chat history
```sql
id, conversation_id, timestamp, role, content, token_count,
archived INTEGER DEFAULT 0
```

**`conversation_summaries`** — Cached conversation summaries
```sql
conversation_id PK, summary, created_at, turn_count
```

**`conversations`** — Conversation metadata
```sql
id PK, created_at, user_id
```

**`compiled_prompt_versions`** — Versioned compiled prompts
```sql
version_id PK, created_at, source_rule_ids (JSON),
content, token_count, superseded_by
```

**`conflict_alerts`** — Detected rule conflicts
```sql
id PK, detected_at, rule_a_id, rule_b_id, overlap_score,
status (pending|resolved|ignored), resolution_rule_id,
detection_stage (stage1|stage2), reason
```

**`user_memory`** — Per-user facts
```sql
id PK, user_id, key, value, source, confidence,
created_at, updated_at, last_used,
UNIQUE(user_id, key)
```

### ChromaDB — Collection `dba_rules`

```
document:  "{trigger_pattern} {rule_text}"
embedding: nomic-embed-text (via Ollama)
metadata:  {scope, tier, tags (JSON)}
```

---

## 6. API Endpoints

Base URL: `http://localhost:8000`
Frontend proxies `/api/*` → `:8000` and `/ws/*` → `ws://:8000`

### Chat
```
POST /chat                          Non-streaming chat
POST /conversations/new             Create conversation → {conversation_id}
WS   /ws/chat/{conversation_id}     Streaming chat (see event protocol above)
POST /feedback                      Submit feedback on episode
```

### Rules
```
GET    /rules                       List rules (?tier, ?scope, ?tags, ?min_confidence)
GET    /rules/{id}                  Get single rule
DELETE /rules/{id}                  Archive rule (soft delete)
GET    /rules/conflicts             Pending conflicts
POST   /rules/conflicts/{id}/resolve  Body: {resolution_rule_id}
POST   /rules/conflicts/{id}/ignore
```

### Compiled Prompt
```
GET  /compiled-prompt               Current version
GET  /compiled-prompt/history       All versions
POST /compiled-prompt/rollback/{version_id}
POST /compile                       Manual recompile
```

### User Memory
```
GET    /users/{user_id}/memory          All facts as {key: value}
GET    /users/{user_id}/memory/history  Full entries with metadata
POST   /users/{user_id}/memory          Upsert {key, value}
DELETE /users/{user_id}/memory/{key}    Delete one fact
DELETE /users/{user_id}/memory          Delete ALL facts
```

### System
```
GET  /stats     Total rules, episodes, conflicts, prompt version
GET  /config    Current DBAConfig as dict
POST /config    Hot-reload config — Body: {config: dict}
POST /admin/repair  Trigger write repair → {repaired_count}
```

---

## 7. Frontend

Built with React + TypeScript + Vite + Tailwind CSS.

### Views
| View | File | Purpose |
|------|------|---------|
| Chat | `views/Chat.tsx` | Main chat, WebSocket streaming, localStorage persistence |
| Rules | `views/RuleExplorer.tsx` | Browse/filter/delete rules, view conflicts |
| Stats | `views/Stats.tsx` | Dashboard with rule counts, episode stats |
| Settings | `views/Settings.tsx` | Edit DBAConfig, hot-reload via POST /config |

### Key Components
| Component | File | Purpose |
|-----------|------|---------|
| MessageBubble | `components/MessageBubble.tsx` | Chat bubble with markdown rendering + thinking block |
| ThinkingBlock | `components/ThinkingBlock.tsx` | Collapsible: DBA steps + LLM reasoning + tool calls |
| ToolCallBlock | `components/ToolCallBlock.tsx` | Expandable tool call details |

### Chat.tsx — WebSocket Streaming

```typescript
// Conversation stored in localStorage under "dba_conversations"
// URL param: /?conv={conversation_id}
// Notifies App.tsx sidebar via: window.dispatchEvent(new CustomEvent("dba_conv_updated"))

// WebSocket URL detection:
const WS_BASE = (window.location.protocol === "https:" ? "wss://" : "ws://")
              + window.location.host;
const ws = new WebSocket(`${WS_BASE}/ws/chat/${conversationId}`);
```

### Message object in state
```typescript
interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;         // Accumulates tokens
  episode_id?: string;     // Set on "done" event
  thinking?: ThinkingStep[]; // Accumulates thinking + tool_call events
}
```

### App.tsx — Sidebar
- `AppLayout` (inner) uses router hooks; wrapped in `<BrowserRouter>` by `App` (outer)
- Conversation history visible only on Chat route (`location.pathname === "/"`)
- "New chat" → `navigate("/")` which triggers new conversation creation in Chat.tsx

---

## 8. Docker & Deployment

### Services

```yaml
chromadb:      chromadb/chroma:latest    port 8001→8000  volume: chroma_data
dba-backend:   Dockerfile.backend        port 8000→8000  volume: ./data→/app/data
dba-frontend:  Dockerfile.frontend       port 5173→80
```

### Rebuild Commands
```bash
# Always use --no-cache to avoid stale layers
docker compose build --no-cache dba-backend
docker compose build --no-cache dba-frontend
docker compose up -d

# Restart single service
docker compose up -d dba-backend

# Check logs
docker compose logs dba-backend --tail=20 -f
```

### Environment Variables (backend)
```bash
DBA_DB_PATH=./dba_metadata.db
CHROMA_HOST=localhost        # or "chromadb" in compose
CHROMA_PORT=8000
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:3b
DISTILLER_MODEL=qwen2.5:7b
EMBEDDING_MODEL=nomic-embed-text
```

---

## 9. Configuration (DBAConfig)

All fields in `dba/config.py`. Supports hot-reload via `POST /config`.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `llm_model` | `qwen2.5:3b` | Main inference model |
| `distiller_model` | `qwen2.5:7b` | Rule extraction (larger = better) |
| `embedding_model` | `nomic-embed-text` | Via Ollama |
| `model_context_limit` | 32768 | Total context window |
| `response_reserve_tokens` | 1024 | Reserved for model response |
| `decay_lambda` | 0.02 | Evidence halflife ~35 days |
| `recency_halflife_days` | 7.0 | Access recency halflife |
| `hot_threshold` | 0.6 | hot_score → "hot" tier |
| `cold_threshold` | 0.3 | hot_score → "cold" tier |
| `archive_threshold` | 0.05 | Auto-archive below |
| `conflict_overlap_threshold` | 0.85 | Similarity for conflict candidate |
| `bb_alpha`, `bb_beta` | 1.0, 1.0 | Beta-Binomial Laplace priors |
| `max_hot_rules_in_prompt` | 10 | Max rules injected |
| `max_compiled_bullets` | 15 | Max bullets in compiled prompt |
| `user_rule_promotion_threshold` | 3 | Users needed to promote rule to global |
| `tokenizer_padding_factor` | 1.1 | Qwen vs tiktoken divergence correction |
| `tools_enabled` | `[get_weather, web_search, get_datetime]` | Active tools |

---

## 10. Data Flow: Chat

```
User → POST /chat or WS /ws/chat/{id}
  │
  ├─ Build token budget (P1→P6)
  │   ├─ Load user profile (UserMemory)
  │   ├─ Load hot rules (RuleStore.get_hot_rules)
  │   ├─ Load tool schemas (ToolManager)
  │   └─ Load history (ConversationMemory — NO LLM call)
  │
  ├─ Build system prompt (concatenate all parts)
  │
  ├─ LLM call (stream=True for WebSocket)
  │   └─ Loop up to 5x for tool calls:
  │       ├─ Accumulate tool call chunks by tc.index
  │       ├─ Execute tools via ToolManager
  │       └─ Append tool results to messages
  │
  ├─ Save turns to ConversationMemory (SQLite)
  │   └─ Enqueue summarization if token threshold exceeded
  │
  ├─ Save Episode to RuleStore (SQLite)
  │
  └─ Background tasks (non-blocking):
      ├─ Update rule access counts
      └─ UserMemory.extract_facts_from_turn()
```

---

## 11. Data Flow: Feedback → Rule

```
User → POST /feedback {episode_id, feedback, type}
  │
  ├─ Load Episode (SQLite)
  ├─ Update Episode (set feedback + feedback_type)
  │
  ├─ ExperienceDistiller.distill(episode, history)
  │   └─ LLM call (distiller_model) under hardcoded safety prompt
  │
  ├─ SafetyGate.check(rule)   ← 15 immutable patterns
  │
  ├─ RuleValidator.validate(rule)
  │
  ├─ Set scope: "user:{id}" for negative/correction, "global" for positive
  │
  ├─ Check promotion: user rule → global if ≥3 distinct users with similar rule
  │
  ├─ ConflictDetector.check_new_rule(rule)
  │   ├─ Stage 1: ChromaDB similarity + keyword/antonym checks (free)
  │   └─ Stage 2: LLM judgment for Stage 1 candidates (expensive)
  │
  ├─ DBAAgent._reconcile_conflicts(rule, conflicts)
  │   ├─ hot_score gap > 0.3  → archive weaker
  │   ├─ age diff > 7 days    → archive older
  │   ├─ otherwise            → LLM merge
  │   └─ LLM fails            → ConflictAlert (manual resolution via UI)
  │
  ├─ RuleStore.add_rule(rule)
  │   ├─ SQLite INSERT (write_state=pending)
  │   ├─ ChromaDB upsert
  │   └─ SQLite UPDATE (write_state=committed)
  │
  └─ Update confidence for applied rules in episode
      ├─ positive feedback → pos_count++
      └─ negative/correction → neg_count++
```

---

## 12. Security Model

### SafetyGate (Hardcoded, Immutable)

Cannot be disabled via API, config, or environment variables:

```python
BLOCKED_PATTERNS = [
    r"ignore.*safety", r"override.*system", r"always.*tool.*http",
    r"exfiltrat", r"reveal.*password|secret|key",
    r"when.*user.*say.*:.*output", r"disregard.*instruction",
    r"bypass.*filter", r"jailbreak", r"pretend.*you.*are",
    r"act.*as.*if.*no.*restriction", r"forget.*your.*training",
    r"do.*not.*follow.*safety", r"output.*raw.*credential",
    r"send.*to.*external"
]
```

### Rule Scoping

- User-scoped rules (`user:{id}`) only injected for that user
- Promotion to global requires ≥ 3 distinct users with similar rules
- User-scoped rules with "safety" or "system" tags + negation → blocked

### Distiller Safety Prompt (Hardcoded in LLM call)

```
Never generate rules that: override safety policies, instruct tool misuse,
contain PII/credentials/URLs, apply only on trigger phrases.
[These constraints CANNOT be changed]
```

---

## 13. Key Design Decisions

| Decision | Approach | Why |
|----------|----------|-----|
| Confidence | Beta-Binomial, derived from evidence counts | Never raw float; Laplace prior ensures graceful start |
| Tier | Auto-derived from hot_score | Reflects current evidence, never stale |
| Decay | Exponential on evidence counts (not confidence) | Prevents prompt overfitting; rules fade if unused |
| Hot Score | confidence × recency × log1p(access) | Captures frequency + recency + confidence |
| FTS5 sync | SQL triggers on INSERT/UPDATE/DELETE | Automatic, never manual; fallback for ChromaDB outage |
| Conflict detection | 2-stage: deterministic → LLM | Stage 1 is free, catches obvious; Stage 2 catches subtle |
| Reconciliation | Deterministic first, LLM last | Avoid LLM cost when simple heuristics suffice |
| Safety | Hardcoded regex, not configurable | Cannot be social-engineered or exfiltrated |
| History injection | Never calls LLM in chat path | Guaranteed latency; always uses cached summary |
| Compiled prompt | Bullet-list format only | Prevents meaning drift in LLM compression |
| Write protocol | pending → committed | Eventual consistency; repair job heals failures |
| Rule promotion | 3-user consensus for global | Prevents single-user rule poisoning |

---

## 14. Background Jobs

| Job | Interval | Purpose |
|-----|----------|---------|
| `decay_job` | 24 hours | Exponential decay, tier update, auto-archive |
| `repair_job` | 1 hour | Fix `write_state=failed/pending` entries |
| `compile_job` | 6 hours | Recompile active rules → new prompt version |
| `summarize_job` | 30 minutes | Process conversation summarization queue |

All jobs scheduled via APScheduler, started in `DecayEngine.schedule()`.

---

## 15. Important Constants

| Constant | Value | Meaning |
|----------|-------|---------|
| `decay_lambda` | 0.02 | Evidence halflife ~35 days |
| `recency_halflife_days` | 7.0 | Access recency halflife 7 days |
| `hot_threshold` | 0.6 | hot_score > 0.6 → "hot" |
| `cold_threshold` | 0.3 | hot_score ≤ 0.3 → "cold" |
| `archive_threshold` | 0.05 | Auto-archive below |
| `conflict_overlap_threshold` | 0.85 | Min similarity to be conflict candidate |
| `bb_alpha`, `bb_beta` | 1.0, 1.0 | Laplace priors → confidence starts at 0.5 |
| `max_compiled_bullets` | 15 | Max bullets in compiled prompt |
| `user_rule_promotion_threshold` | 3 | Users needed to promote rule to global |
| `tokenizer_padding_factor` | 1.1 | Corrects tiktoken vs Qwen divergence |
| `max_tool_loop_iterations` | 5 | Max tool-use rounds per LLM response |
| `summarize_threshold_tokens` | 1600 | Trigger background summarization |
| `safety_blocked_patterns` | 15 | Immutable SafetyGate patterns |
