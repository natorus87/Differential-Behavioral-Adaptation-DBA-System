# Differential Behavioral Adaptation (DBA) System

A runtime learning layer for small LLMs that enables behavioral adaptation without model fine-tuning. The system learns **behavioral rules** (not facts) from feedback, stores them with confidence scores that decay over time, detects and resolves conflicts, and injects compiled rules into the LLM's system prompt at runtime.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Web GUI (React + Vite)                    │
│              Chat | Settings | Rule Explorer | Stats             │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                        DBA Agent Core                            │
│   Dynamic Behavior Layer (Compiled System Prompt, versioned)     │
│   + Conversation Memory Injection (cached summary only)          │
│   + Semantic Rule Retrieval (ChromaDB + hot + scoped)            │
└────┬──────────────┬──────────────────┬──────────────────────────┘
     │              │                  │
┌────▼───┐  ┌───────▼──────┐  ┌───────▼───────────────────────┐
│Tool    │  │Experience    │  │ConflictDetector                │
│Manager │  │Distiller     │  │Stage 1: deterministic (cheap)  │
│(APIs)  │  │+ Validator   │  │Stage 2: LLM (candidates only)  │
│        │  │+ Safety Gate │  └────────────────────────────────┘
└────────┘  └───────┬──────┘
                    │
     ┌──────────────▼──────────────────────────┐
     │         ChromaDB (Vector Store)          │
     │  Rules as Vectors (Trigger + Text)       │
     └──────────────┬──────────────────────────┘
                    │
     ┌──────────────▼──────────────────────────┐
     │    SQLite (Metadata + Consistency Layer) │
     │  write_state | FTS5 | Episodes | Memory  │
     └─────────────────────────────────────────┘
```

## Quick Start

### Prerequisites
- Docker & Docker Compose
- (Optional) Local GPU for faster Ollama inference

### 1. Start all services

```bash
docker compose up -d
```

### 2. Pull required models (first time only)

```bash
docker exec dba-ollama ollama pull qwen2.5:3b
docker exec dba-ollama ollama pull qwen2.5:7b
docker exec dba-ollama ollama pull nomic-embed-text
```

### 3. Access the GUI

Open **http://localhost:5173** in your browser.

### 4. API

The FastAPI backend runs at **http://localhost:8000**. Interactive docs: **http://localhost:8000/docs**

## Development Setup

```bash
# Backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

## Running Tests

```bash
pytest
```

## Key Design Decisions

| Feature | Approach |
|---|---|
| Confidence | Beta-Binomial (pos_count + neg_count + priors) – never a raw float |
| Tier | Auto-derived from `hot_score` thresholds, never set directly |
| Rule writing | Idempotent upsert with `write_state` + background repair job |
| FTS5 sync | SQL triggers (INSERT/UPDATE/DELETE) – never manually managed |
| Conflict detection | Two-stage: deterministic first, LLM only for candidates |
| Reconciliation | Deterministic (hot_score gap / age) first, LLM only when both are similar |
| Safety | Hardcoded `SafetyGate.BLOCKED_PATTERNS` and `DISTILLER_SAFETY_PROMPT` – not configurable |
| Conversation memory | `build_history_injection()` never calls LLM – reads cached data only |
| System prompt | Bullet-list format only (no narrative drift) |
| Token budget | Strict priority P1–P6, padding factor for Qwen tokenizer divergence |

## Module Overview

| Module | Purpose |
|---|---|
| `dba/models.py` | Data classes: Episode, BehavioralRule, ConversationTurn, etc. |
| `dba/config.py` | All system configuration with hot-reload support |
| `dba/rule_store.py` | Hybrid ChromaDB + SQLite store with write_state protocol |
| `dba/decay_engine.py` | Beta-Binomial decay + APScheduler integration |
| `dba/conversation_memory.py` | Long-term memory with background summarization |
| `dba/distiller.py` | SafetyGate + RuleValidator + ExperienceDistiller |
| `dba/conflict_detector.py` | Two-stage conflict detection |
| `dba/compiler.py` | Versioned bullet-list prompt compiler with rollback |
| `dba/user_memory.py` | Per-user fact store with background extraction |
| `dba/tool_manager.py` | Dynamic tool registration + OpenAI-format calling |
| `dba/dba_agent.py` | Main orchestrator with dynamic token budget |
| `api.py` | FastAPI REST + WebSocket endpoints |

## API Reference

```
# Chat
POST   /chat                         → {response, episode_id, tool_calls, prompt_version_id}
POST   /feedback                     → {rule_created, conflicts, safety_rejected}
POST   /conversations/new            → {conversation_id}
WS     /ws/chat/{conversation_id}    Streaming chat

# Rules
GET    /rules                        Filter: tier, scope, tags, min_confidence
GET    /rules/{id}
DELETE /rules/{id}                   Archive
GET    /rules/conflicts
POST   /rules/conflicts/{id}/resolve
POST   /rules/conflicts/{id}/ignore

# Compiled Prompt
GET    /compiled-prompt
GET    /compiled-prompt/history
POST   /compiled-prompt/rollback/{version_id}
POST   /compile

# System
GET    /stats
GET    /config
POST   /config                       Hot-reload
POST   /admin/repair

# User Memory
GET    /users/{user_id}/memory
POST   /users/{user_id}/memory       {key, value}
DELETE /users/{user_id}/memory/{key}
DELETE /users/{user_id}/memory       Forget all
GET    /users/{user_id}/memory/history
```

## Security

- **SafetyGate**: 15 hardcoded blocked patterns (regex, case-insensitive). Cannot be disabled via API or config.
- **Distiller safety prompt**: Hardcoded constant injected into every distillation call.
- **Scope isolation**: User-scoped rules are injected only for the matching `user_id`. Promotion to global requires N distinct users contributing similar rules.
- **No fact injection into rules**: Rules may not contain URLs, credentials, or PII (validator rejects; safety gate blocks exfiltration patterns).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgment

This system was developed with the help of **[Claude](https://claude.ai)** by Anthropic — as a coding assistant, architecture partner, and author of large parts of the code.
