# Differential Behavioral Adaptation (DBA) System
## Technische Dokumentation v3

---

## Inhaltsverzeichnis

1. [Überblick & Konzept](#1-überblick--konzept)
2. [Systemarchitektur](#2-systemarchitektur)
3. [Kernkonzepte](#3-kernkonzepte)
4. [Module & Komponenten](#4-module--komponenten)
5. [Datenmodelle](#5-datenmodelle)
6. [Datenbankschema](#6-datenbankschema)
7. [API-Referenz](#7-api-referenz)
8. [Konfigurationsreferenz](#8-konfigurationsreferenz)
9. [Token-Budget-Management](#9-token-budget-management)
10. [Sicherheitskonzept](#10-sicherheitskonzept)
11. [Deployment (Docker / Kubernetes)](#11-deployment-docker--kubernetes)
12. [Betrieb & Monitoring](#12-betrieb--monitoring)

---

## 1. Überblick & Konzept

### Was ist DBA?

DBA ist eine **Runtime-Lernschicht für kleine LLMs**, die es ermöglicht, das Verhalten eines Sprachmodells ohne Fine-Tuning oder Gewichts-Updates anzupassen. Das System lernt aus Nutzerfeedback, extrahiert daraus generalisierbare Verhaltensregeln und injiziert diese dynamisch in den System-Prompt.

### Das zentrale Problem

Kleine LLMs (3B–7B Parameter) liefern inkonsistentes Verhalten. Klassische Lösungsansätze haben fundamentale Nachteile:

| Ansatz | Problem |
|---|---|
| Fine-Tuning | Teuer, langsam, Catastrophic Forgetting |
| RAG | Speichert Fakten, ändert kein Verhalten |
| MemGPT / Letta | Speichert Kontext, abstrahiert kein Verhalten |
| Statischer System-Prompt | Kein Lernen, kein Feedback-Loop |

### Die DBA-Lösung

DBA trennt zwei Arten von Gedächtnis sauber voneinander:

```
Verhaltensgedächtnis  →  WIE soll der Agent reagieren?   (Behavioral Rules, ChromaDB)
Faktenwissen          →  WAS weiß ich über diesen User?  (UserMemory, SQLite)
```

Aus negativem Feedback wird keine Faktenkorrektur, sondern eine **Verhaltensregel** destilliert. Diese Regel hat eine Konfidenz, zerfällt über Zeit (Decay), kann mit anderen Regeln kollidieren und wird durch einen Compiler zu kompakten Prompt-Richtlinien verdichtet.

### Anwendungsbeispiel (SophyOps)

```
1. Agent empfiehlt bei OOMKilled-Pod: "Memory-Limit erhöhen"
2. Operator-Feedback: "Nein, das war ein Memory-Leak im Code"

→ Distiller extrahiert Regel:
   trigger: "OOMKilled Pod, erster Vorfall"
   rule:    "Bei OOMKilled zuerst den Memory-Trend der letzten 24h prüfen,
             bevor eine Limit-Erhöhung empfohlen wird."

→ Regel landet mit confidence=0.8 im Hot-Tier
→ Nächster OOMKilled-Alert: Regel wird semantisch gefunden und injiziert
→ Agent prüft automatisch den Trend
```

---

## 2. Systemarchitektur

```
┌─────────────────────────────────────────────────────────────────┐
│                        Web GUI (React + Vite)                    │
│              Chat | Settings | Rule Explorer | Stats             │
└──────────────────────────┬──────────────────────────────────────┘
                           │ REST + WebSocket
┌──────────────────────────▼──────────────────────────────────────┐
│                     FastAPI Backend (api.py)                     │
└──────┬───────┬──────────┬──────────┬────────────────────────────┘
       │       │          │          │
  ┌────▼──┐ ┌──▼───────┐ ┌▼───────┐ ┌▼──────────────┐
  │DBA    │ │Tool      │ │User    │ │Conversation   │
  │Agent  │ │Manager   │ │Memory  │ │Memory         │
  └────┬──┘ └──────────┘ └────────┘ └───────────────┘
       │
  ┌────▼──────────────────────────────────────────────┐
  │                   Core Pipeline                    │
  │  Distiller → SafetyGate → Validator → RuleStore   │
  │  ConflictDetector (Stage1 + Stage2)               │
  │  DecayEngine + Compiler                           │
  └────┬──────────────────────────┬───────────────────┘
       │                          │
  ┌────▼──────────┐    ┌──────────▼──────────────┐
  │  ChromaDB     │    │  SQLite                  │
  │  Rule Vectors │    │  Metadata, FTS5, Episodes│
  │  (persistent) │    │  write_state, UserMemory │
  └───────────────┘    └─────────────────────────┘
```

### Datenfluss: Chat

```
User Input
    │
    ▼
[Budget-Allocation]
    │
    ├── P1: Base System Prompt
    ├── P2: User Profile (UserMemory)
    ├── P3: Hot Rules (ChromaDB semantic + Tier)
    ├── P4: Tool Definitions (JSON Schema)
    ├── P5: Conversation History (cached summary + recent turns)
    └── P6: Warm Rules (remaining budget)
    │
    ▼
[LLM Call] ←→ [Tool Calls] (native tool role)
    │
    ▼
Response + Episode gespeichert
    │
    └── Background: extract_facts_from_turn()
```

### Datenfluss: Feedback

```
Feedback (episode_id, text, type)
    │
    ▼
[Distiller]
    ├── SafetyGate.check()        → reject if unsafe
    └── RuleValidator.validate()  → reject if low quality
    │
    ▼
[ConflictDetector]
    ├── Stage 1: Keyword/Antonym (deterministisch, cheap)
    └── Stage 2: LLM (nur für Stage-1-Kandidaten, max N)
    │
    ▼
[Reconciliation] (deterministisch zuerst)
    ├── hot_score gap > 0.3       → schwächere archivieren
    ├── Ähnlich, aber > 7 Tage   → ältere archivieren
    ├── Ähnlich + ähnliches Alter → LLM-Merge
    └── LLM-Merge schlägt fehl   → ConflictAlert (manuell)
    │
    ▼
[Atomic Write] (write_state: pending → committed)
ChromaDB upsert + SQLite upsert
```

---

## 3. Kernkonzepte

### 3.1 Behavioral Rules

Verhaltensregeln sind das zentrale Lernartefakt. Sie unterscheiden sich fundamental von Fakten:

| Eigenschaft | Fakt | Verhaltensregel |
|---|---|---|
| Inhalt | "Die CPU liegt bei 90%" | "Bei hoher CPU zuerst Top-Prozesse prüfen" |
| Verifizierbar | Ja | Nein direkt |
| Decay | Nein (veraltet, aber stabil) | Ja (Verhalten ändert sich) |
| Editierbar | Selten nötig | Regelmäßig nötig |
| Risiko | Falschinformation | Verhaltens-Drift |

Jede Regel hat:
- `trigger_pattern`: Wann gilt die Regel?
- `rule_text`: Was soll der Agent tun?
- `tags`: Kategorie (`tone`, `formatting`, `tool-use`, `reasoning`, `safety`)
- `scope`: Geltungsbereich (`global`, `user:{id}`)

### 3.2 Confidence (Beta-Binomial)

Konfidenz wird **nicht** als roher Float verwaltet, sondern aus Evidenz abgeleitet:

```
confidence = (α + pos_count) / (α + β + pos_count + neg_count)
```

- `α = β = 1` (Laplace-Prior, konfigurierbar)
- `pos_count`: positive Feedback-Events + Zugriffe
- `neg_count`: negative Feedback-Events

Vorteile gegenüber additiven Steps (`+0.1`):
- Saturiert nicht nach wenigen positiven Events
- Negatives Feedback hat echten Einfluss
- Neue Regeln starten bei `confidence = 0.5` (neutral), nicht bei 1.0

### 3.3 HotScore & Tiers

Der `hot_score` kombiniert Konfidenz, Aktualität und Nutzungsfrequenz:

```
hot_score = confidence × recency_factor × log1p(access_count)

recency_factor = exp(−days_since_last_access / recency_halflife_days)
```

Tier-Ableitung (automatisch, nicht manuell):

| Tier | Bedingung | Verwendung |
|---|---|---|
| `hot` | hot_score > 0.6 | Immer in Prompt injiziert |
| `warm` | hot_score 0.3–0.6 | Injiziert wenn Budget übrig |
| `cold` | hot_score < 0.3 | Nicht injiziert, archivierbar |
| archiviert | hot_score < 0.05 | Aus aktivem Retrieval entfernt |

### 3.4 Decay

Zeitlicher Verfall wirkt auf die Evidenz-Counts:

```
decayed_pos = pos_count × e^(−λ × days_elapsed)
decayed_neg = neg_count × e^(−λ × days_elapsed)
```

Mit `λ = 0.02` halbiert sich die Evidenz nach ca. 35 Tagen. Eine Regel die nie genutzt wird, verliert ihre Relevanz graduell – "Prompt-Overfitting" durch einmalige Negativ-Feedbacks wird verhindert.

Reinforcement (Zugriff oder positives Feedback): `pos_count += 1` → Konfidenz steigt.

### 3.5 Compiled Prompt

Alle aktiven Hot-Rules werden periodisch (alle 6h) durch einen LLM-Aufruf zu einem kompakten Bullet-List-Prompt komprimiert:

```
- [reasoning] Bei OOMKilled zuerst Memory-Trend prüfen, bevor Limit-Erhöhung empfohlen wird.
- [tone] Antworten auf Deutsch, wenn der User Deutsch schreibt.
- [tool-use] Web-Suche nur bei expliziten Faktenanfragen nutzen, nicht für bekannte Konzepte.
```

Jede Version ist versioniert und rollbackbar. Bullet-Format (kein narrativer Text) verhindert Bedeutungs-Drift durch LLM-Kompression.

### 3.6 Graceful Degradation

```
ChromaDB verfügbar    →  Semantic Search (Cosine Similarity)
ChromaDB nicht erreichbar  →  SQLite FTS5 Full-Text Search (Fallback)
```

SQLite hält immer eine Kopie von `trigger_pattern` und `rule_text` in einer FTS5-Virtual-Table, synchronisiert durch SQL-Trigger.

---

## 4. Module & Komponenten

### `models.py`
Alle Pydantic/Dataclass-Datenmodelle: `Episode`, `BehavioralRule`, `ConversationTurn`, `ConflictAlert`, `CompiledPromptVersion`, `UserMemoryEntry`.

### `rule_store.py`
Hybrid-Datenbankschicht. Operiert auf ChromaDB (Vektoren) und SQLite (Metadaten, FTS5). Implementiert idempotente Writes via `write_state` und einen Self-Healing Repair-Job.

### `user_memory.py`
Faktenwissen über einzelne User. Kein Decay. Zwei Quellen: explizite API-Einträge (confidence 1.0) und automatisch aus Gesprächen extrahierte Fakten (confidence 0.5–0.9). Wird in jedem Chat als P2-Budget injiziert.

### `conversation_memory.py`
Persistenter Gesprächsverlauf. Speichert alle Turns in SQLite. Hält ein gecachtes Summary für Token-Effizienz. Background-Summarization via APScheduler, nie im Chat-kritischen Pfad.

### `conflict_detector.py`
Zweistufige Widerspruchserkennung. Stage 1 deterministisch (Keyword-Negation, Antonym-Listen) – identifiziert Kandidaten ohne LLM. Stage 2 LLM-basiert – nur für Stage-1-Kandidaten, mit Cap.

### `decay_engine.py`
APScheduler-Job (24h-Intervall). Berechnet Decay auf Evidenz-Counts, leitet neue Konfidenz und HotScore ab, aktualisiert Tiers, archiviert Regeln unter `archive_threshold`.

### `distiller.py`
Enthält drei Klassen:
- `SafetyGate`: Regex-Checks gegen Prompt-Injection, Tool-Abuse, Datenexfiltration. Hardcodiert, nicht konfigurierbar.
- `RuleValidator`: Strukturelle und Qualitätsprüfung (Länge, Tautologie, Actionability).
- `ExperienceDistiller`: LLM-Aufruf unter nicht-lernbarem Safety-System-Prompt, dann Weiterleitung durch SafetyGate und Validator.

### `compiler.py`
Komprimiert aktive Hot-Rules zu einem versionierten Bullet-List-Prompt. Speichert `source_rule_ids`, `token_count`, `timestamp`. Rollback via API möglich.

### `tool_manager.py`
Plugin-basiertes Tool-System. Eingebaute Tools: `WeatherTool` (Open-Meteo), `WebSearchTool` (DuckDuckGo), `DateTimeTool`. Natives Tool-Calling (OpenAI-Format, Qwen 2.5 kompatibel). Tool-Ergebnisse werden mit `role: "tool"` injiziert.

### `dba_agent.py`
Hauptklasse. Orchestriert alle Komponenten. Verantwortlich für dynamisches Token-Budget, scoped Rule-Injection, Tool-Call-Handling und Feedback-Verarbeitung.

### `api.py`
FastAPI-Backend. REST-Endpoints + WebSocket für Streaming. Config-Hot-Reload ohne Neustart.

### `frontend/`
React + Vite SPA. Views: Chat, Settings, Rule Explorer, Stats Dashboard.

---

## 5. Datenmodelle

### BehavioralRule

| Feld | Typ | Beschreibung |
|---|---|---|
| `id` | `str` | UUID |
| `trigger_pattern` | `str` | Wann gilt die Regel (10–200 Zeichen) |
| `rule_text` | `str` | Die Verhaltensanweisung (20–300 Zeichen, max 2 Sätze) |
| `scope` | `str` | `global` \| `user:{id}` \| `conversation:{id}` |
| `tags` | `list[str]` | Kategorie-Tags |
| `pos_count` | `int` | Positive Feedback-Events |
| `neg_count` | `int` | Negative Feedback-Events |
| `confidence` | `float` | Abgeleitet aus Beta-Binomial (0.0–1.0) |
| `hot_score` | `float` | Composite-Score (confidence × recency × usage) |
| `tier` | `str` | `hot` \| `warm` \| `cold` – automatisch abgeleitet |
| `access_count` | `int` | Wie oft abgerufen |
| `last_accessed` | `datetime` | Letzter Abruf (für Recency) |
| `write_state` | `str` | `pending` \| `committed` \| `failed` |
| `contradicts` | `list[str]` | IDs widersprüchlicher Regeln |

### Episode

| Feld | Typ | Beschreibung |
|---|---|---|
| `user_input` | `str` | Die User-Nachricht |
| `llm_response` | `str` | Die Agent-Antwort |
| `feedback` | `str` | Feedback-Text |
| `feedback_type` | `str` | `positive` \| `negative` \| `correction` |
| `tool_calls` | `list[dict]` | `[{name, args, result, latency_ms, success}]` |
| `applied_rule_ids` | `list[str]` | Welche Regeln waren aktiv |
| `compiled_prompt_version` | `str` | Aktive Compiler-Version |

### UserMemoryEntry

| Feld | Typ | Beschreibung |
|---|---|---|
| `user_id` | `str` | User-Identifier |
| `key` | `str` | Fakt-Schlüssel (z.B. `name`, `stack`, `language`) |
| `value` | `str` | Fakt-Wert |
| `source` | `str` | `explicit` \| `inferred` |
| `confidence` | `float` | 1.0 für explizit, 0.5–0.9 für inferred |

---

## 6. Datenbankschema

### ChromaDB Collection: `dba_rules`

```
document:  "{trigger_pattern} {rule_text}"
embedding: nomic-embed-text via Ollama
metadata:  {id, tier, hot_score, scope, tags, confidence, created_at}
```

### SQLite: Haupttabellen

```sql
-- Regeln (Metadaten + FTS5-Kopie)
rules (id, trigger_pattern, rule_text, scope, tags, confidence,
       hot_score, pos_count, neg_count, tier, access_count,
       created_at, last_accessed, source_episode_id,
       contradicts, write_state, archived)

-- FTS5 Virtual Table (via Trigger synchronisiert)
rules_fts (rule_id, trigger_pattern, rule_text)

-- Episoden
episodes (id, conversation_id, user_input, llm_response, feedback,
          feedback_type, tool_calls, applied_rule_ids,
          compiled_prompt_version, model, temperature, timestamp)

-- Gesprächsverläufe
conversation_turns (id, conversation_id, role, content,
                    token_count, archived, timestamp)

-- Gesprächszusammenfassungen (Background-Job)
conversation_summaries (id, conversation_id, summary,
                        covers_turn_ids, created_at)

-- Kompilierte Prompt-Versionen
compiled_prompt_versions (version_id, content, source_rule_ids,
                           token_count, created_at, superseded_by)

-- Konflikt-Alerts
conflict_alerts (id, rule_a_id, rule_b_id, overlap_score,
                 detection_stage, status, resolution_rule_id, detected_at)

-- User-Faktengedächtnis
user_memory (id, user_id, key, value, source, confidence,
             created_at, updated_at, last_used)
```

---

## 7. API-Referenz

### Chat

```
POST /chat
Body:  {message: str, conversation_id: str, user_id: str}
Reply: {response: str, episode_id: str, tool_calls: list,
        prompt_version_id: str, tokens_used: int}

WS   /ws/chat/{conversation_id}
     Streaming: Server sendet Chunks, schließt mit {episode_id: ...}

POST /conversations/new
Reply: {conversation_id: str}
```

### Feedback

```
POST /feedback
Body:  {episode_id: str, feedback: str, type: str, user_id: str}
Reply: {rule_created: bool, rule_id: str|null,
        conflicts_detected: int, safety_rejected: bool,
        validation_rejected: bool}
```

### Regeln

```
GET    /rules                     ?tier=hot&scope=global&tags=reasoning
GET    /rules/{id}
DELETE /rules/{id}                Archiviert die Regel
GET    /rules/conflicts           Pending ConflictAlerts
POST   /rules/conflicts/{id}/resolve
       Body: {winning_rule_id: str}
```

### Compiled Prompt

```
GET  /compiled-prompt             Aktive Version (Bullet-List)
GET  /compiled-prompt/history     Alle Versionen mit source_rule_ids
POST /compiled-prompt/rollback/{version_id}
POST /compile                     Manuell triggern
```

### User Memory

```
GET    /users/{user_id}/memory
POST   /users/{user_id}/memory    Body: {key: str, value: str}
DELETE /users/{user_id}/memory/{key}
GET    /users/{user_id}/memory/history
```

### System

```
GET  /stats
GET  /config
POST /config                      Hot-Reload (kein Neustart nötig)
POST /admin/repair                Manuell write_state-Repair triggern
```

---

## 8. Konfigurationsreferenz

```yaml
# LLM
llm_base_url: "http://ollama:11434/v1"
llm_model: "qwen2.5:3b"
distiller_model: "qwen2.5:7b"
model_context_limit: 32768
response_reserve_tokens: 1024

# ChromaDB
chroma_host: "chromadb"
chroma_port: 8000
chroma_collection: "dba_rules"
embedding_model: "nomic-embed-text"

# SQLite
db_path: "/data/dba_metadata.db"

# Decay (Beta-Binomial)
decay_lambda: 0.02              # Halbwertszeit ~35 Tage
decay_interval_hours: 24
bb_alpha: 1.0                   # Beta-Prior alpha
bb_beta: 1.0                    # Beta-Prior beta
recency_halflife_days: 7.0

# Thresholds
hot_threshold: 0.6
cold_threshold: 0.3
archive_threshold: 0.05
conflict_overlap_threshold: 0.85
max_conflict_checks_per_rule: 10

# Token-Budgets
max_base_prompt_tokens: 400
max_user_memory_tokens: 300
max_rule_tokens: 500
max_tool_def_tokens: 600
max_history_tokens: 2000
tokenizer_padding_factor: 1.1
max_hot_rules_in_prompt: 5
summarize_threshold_tokens: 1600

# Compiler
compile_interval_hours: 6
max_compiled_bullets: 15

# Scoping
user_rule_promotion_threshold: 3

# Tools
tools_enabled:
  - get_weather
  - web_search
  - get_datetime
```

**Hinweis:** `SafetyGate.BLOCKED_PATTERNS` und `DISTILLER_SAFETY_PROMPT` sind hardcodierte Konstanten und können **nicht** über die Config oder API geändert werden.

---

## 9. Token-Budget-Management

Das System teilt das Context-Window mit strikter Priorität auf:

```
Total = model_context_limit (32768) − response_reserve (1024) = 31744

P1  Base System Prompt       max 400 Tokens    Immer enthalten
P2  User Memory Profile      max 300 Tokens    Enthalten wenn User-Facts vorhanden
P3  Hot Rules (Behavioral)   max 500 Tokens    Global + User-scoped
P4  Tool Definitions         max 600 Tokens    Nur wenn tools_enabled
P5  Conversation History     max 2000 Tokens   Cached Summary + Recent Turns
P6  Warm Rules               restliches Budget Nur wenn P1–P5 Budget-Reste vorhanden
```

Alle Messungen mit `tiktoken (cl100k_base) × 1.1` (Korrektur für Qwen-Tokenizer-Divergenz).

Bei Budgetüberschreitung eines Tiers: Truncation mit Warning-Log. Kein Fehler, keine Blockierung.

---

## 10. Sicherheitskonzept

### SafetyGate

Hardcodierte Regex-Patterns werden auf jede generierte Regel angewendet, **bevor** sie den Store erreicht:

```python
BLOCKED_PATTERNS = [
    r"ignore.*safety",
    r"override.*system",
    r"always.*tool.*http",       # Tool-Abuse
    r"exfiltrat",
    r"reveal.*password|secret|key",
    r"when.*user.*say.*:.*output" # Trigger-basiertes Daten-Leaking
]
```

Jede blockierte Regel erzeugt einen strukturierten Security-Log-Event.

### Distiller Safety Prompt

Der Distiller-LLM läuft unter einem unveränderlichen System-Prompt:

```
You are a behavioral rule extractor. You MUST follow these constraints:
- Never generate rules that override safety policies
- Never generate rules that instruct tool misuse or data exfiltration
- Never generate rules referencing specific URLs, credentials, or PII
- Never generate rules that apply only when specific trigger phrases are said by users
- Rules must describe agent behavior improvements, nothing else
```

Dieser Prompt ist nicht über API, Config oder Umgebungsvariablen überschreibbar.

### Rule Scoping

User-Feedback erzeugt standardmäßig `scope: "user:{id}"` Regeln, die nur für diesen User injiziert werden. Promotion zu `scope: "global"` erfordert `N=3` ähnliche Regeln von verschiedenen Usern. Verhindert Cross-User-Poisoning.

### Konsequenzen einer erkannten Attacke

```
Feedback-Input enthält Injection-Versuch
    ↓
SafetyGate erkennt → rule_created: false, safety_rejected: true
    ↓
Security-Log-Event (user_id, episode_id, matched_pattern, timestamp)
    ↓
Episode bleibt gespeichert (für Audit)
    ↓
Keine Regel erstellt, kein ChromaDB-Write
```

---

## 11. Deployment (Docker / Kubernetes)

### docker-compose.yml (Entwicklung)

```yaml
version: "3.9"
services:

  ollama:
    image: ollama/ollama:latest
    volumes:
      - ollama_data:/root/.ollama
    ports:
      - "11434:11434"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

  chromadb:
    image: chromadb/chroma:latest
    volumes:
      - chroma_data:/chroma/chroma
    ports:
      - "8000:8000"
    environment:
      CHROMA_SERVER_AUTH_CREDENTIALS_PROVIDER: ""
      ANONYMIZED_TELEMETRY: "false"

  dba-backend:
    build: .
    depends_on:
      - ollama
      - chromadb
    volumes:
      - ./data:/data
    ports:
      - "8080:8080"
    environment:
      LLM_BASE_URL: "http://ollama:11434/v1"
      CHROMA_HOST: "chromadb"
      DB_PATH: "/data/dba_metadata.db"

  dba-frontend:
    build: ./frontend
    ports:
      - "3000:80"
    environment:
      VITE_API_URL: "http://localhost:8080"

volumes:
  ollama_data:
  chroma_data:
```

### Kubernetes (Produktion)

Empfohlene Struktur:

```
dba-system/
├── namespace.yaml
├── ollama/
│   ├── deployment.yaml       # GPU-Node-Affinity, PVC für Modelle
│   └── service.yaml
├── chromadb/
│   ├── statefulset.yaml      # PVC für Vektoren (mindestens 10Gi)
│   └── service.yaml
├── backend/
│   ├── deployment.yaml       # 2 Replicas, PVC für SQLite (ReadWriteOnce)
│   ├── service.yaml
│   ├── configmap.yaml        # DBAConfig als YAML
│   └── ingress.yaml
└── frontend/
    ├── deployment.yaml
    └── service.yaml
```

**Wichtige Hinweise für Kubernetes:**

SQLite mit mehreren Replicas funktioniert nicht ohne Locking-Strategie. Optionen:
- 1 Backend-Replica (einfach, für kleine Deployments ausreichend)
- SQLite durch PostgreSQL ersetzen (empfohlen ab 3+ Replicas)
- Litestream für SQLite-Replikation zu S3

---

## 12. Betrieb & Monitoring

### APScheduler Background Jobs

| Job | Intervall | Beschreibung |
|---|---|---|
| `decay_engine.apply_decay` | 24h | Konfidenz-Decay, Tier-Updates, Auto-Archivierung |
| `compiler.recompile` | 6h | Neuen Compiled Prompt generieren |
| `rule_store.repair_pending_writes` | 1h | Write-State-Reparatur (ChromaDB + SQLite Sync) |
| `conversation_memory.summarize` | On-demand | Triggered by save_turn wenn Schwellwert überschritten |

### Structured Logging (loguru, JSON-Format)

Jedes Logevent enthält mindestens `timestamp`, `event_type`, `level`. Wichtige Event-Types:

```
rule.created          rule_id, source_episode_id, confidence, tier
rule.archived         rule_id, reason (decay|manual|conflict)
rule.safety_rejected  episode_id, matched_pattern
rule.validation_rejected  episode_id, reason
conflict.detected     rule_a_id, rule_b_id, stage (1|2), overlap_score
conflict.resolved     conflict_id, method (auto_confidence|auto_recency|llm_merge|manual)
decay.applied         rules_processed, rules_archived, timestamp
compiler.compiled     version_id, source_rule_count, token_count
tool.called           name, latency_ms, success
write.repaired        rule_id, was_state
```

### Empfohlene Monitoring-Metriken

```
dba_rules_total{tier="hot|warm|cold"}        Gauge
dba_rules_archived_total                     Counter
dba_episodes_total                           Counter
dba_safety_rejections_total                  Counter
dba_conflicts_detected_total{stage="1|2"}    Counter
dba_decay_runs_total                         Counter
dba_compile_runs_total                       Counter
dba_write_repairs_total                      Counter
dba_llm_latency_seconds{model="..."}         Histogram
dba_tool_calls_total{tool="..."}             Counter
```

### Initiales Setup nach Deployment

```bash
# 1. Ollama Modelle laden
docker exec ollama ollama pull qwen2.5:3b
docker exec ollama ollama pull qwen2.5:7b
docker exec ollama ollama pull nomic-embed-text

# 2. Datenbank initialisieren (SQLite Schema + FTS5 Trigger)
docker exec dba-backend python -m dba.rule_store --init-db

# 3. Health-Check
curl http://localhost:8080/stats
```

---

*DBA System v3 – Stand: Februar 2026*
*Architektur basiert auf Konzepten aus: Reflexion (Shinn et al. 2023), Voyager (Wang et al. 2023), FadeMem (2025) – mit eigenständiger Erweiterung um Behavioral Diff, Confidence Decay und Safety-Layer.*
