"""
DBA System – Configuration
All system-wide settings with sensible defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DBAConfig:
    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:3b"
    distiller_model: str = "qwen2.5:7b"
    model_context_limit: int = 32768
    response_reserve_tokens: int = 1024

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_collection: str = "dba_rules"
    embedding_model: str = "nomic-embed-text"  # via Ollama

    # ── SQLite ────────────────────────────────────────────────────────────────
    db_path: str = "./dba_metadata.db"

    # ── Decay (Beta-Binomial) ─────────────────────────────────────────────────
    decay_lambda: float = 0.02
    decay_interval_hours: int = 24
    bb_alpha: float = 1.0  # Beta-Binomial prior alpha (Laplace smoothing)
    bb_beta: float = 1.0   # Beta-Binomial prior beta
    recency_halflife_days: float = 7.0

    # ── Thresholds ────────────────────────────────────────────────────────────
    hot_threshold: float = 0.6        # hot_score threshold for "hot" tier
    cold_threshold: float = 0.3       # hot_score threshold for "cold" tier
    archive_threshold: float = 0.05   # auto-archive below this hot_score
    conflict_overlap_threshold: float = 0.85
    max_conflict_checks_per_rule: int = 10

    # ── Token budgets ─────────────────────────────────────────────────────────
    max_base_prompt_tokens: int = 400
    max_rule_tokens: int = 500
    max_tool_def_tokens: int = 600
    max_history_tokens: int = 2000
    max_user_memory_tokens: int = 200
    tokenizer_padding_factor: float = 1.1  # tiktoken → Qwen divergence correction
    max_hot_rules_in_prompt: int = 5
    summarize_threshold_tokens: int = 1600

    # ── Compiler ──────────────────────────────────────────────────────────────
    compile_interval_hours: int = 6
    max_compiled_bullets: int = 15

    # ── Scoping ───────────────────────────────────────────────────────────────
    user_rule_promotion_threshold: int = 3  # N similar rules from distinct users → global

    # ── Tools ─────────────────────────────────────────────────────────────────
    tools_enabled: list[str] = field(
        default_factory=lambda: ["get_weather", "web_search", "get_datetime"]
    )

    def to_dict(self) -> dict:
        """Serialize to plain dict (for API hot-reload)."""
        import dataclasses
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DBAConfig":
        """Deserialize from plain dict (for API hot-reload)."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
