/**
 * DBA API client – wraps all backend endpoints.
 */

const BASE = "/api";

async function req<T>(
  method: string,
  path: string,
  body?: unknown
): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${method} ${path} → ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

// ── Chat ──────────────────────────────────────────────────────────────────────

export interface ChatResponse {
  response: string;
  episode_id: string;
  tool_calls_made: ToolCall[];
  tokens_used: number;
  prompt_version_id: string;
}

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  result: string;
  latency_ms: number;
  success: boolean;
}

export const api = {
  newConversation: (user_id = "anonymous") =>
    req<{ conversation_id: string }>("POST", "/conversations/new", { user_id }),

  chat: (message: string, conversation_id: string, user_id = "anonymous") =>
    req<ChatResponse>("POST", "/chat", { message, conversation_id, user_id }),

  feedback: (
    episode_id: string,
    feedback: string,
    type: string,
    user_id = "anonymous"
  ) =>
    req<{
      rule_created: boolean;
      rule_id?: string;
      conflicts_detected: number;
      safety_rejected: boolean;
      reason: string;
    }>("POST", "/feedback", { episode_id, feedback, type, user_id }),

  // ── Rules ──────────────────────────────────────────────────────────────────

  getRules: (params?: {
    tier?: string;
    scope?: string;
    tags?: string;
    min_confidence?: number;
  }) => {
    const qs = new URLSearchParams(
      Object.entries(params ?? {})
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, String(v)])
    ).toString();
    return req<Rule[]>("GET", `/rules${qs ? "?" + qs : ""}`);
  },

  getRule: (id: string) => req<Rule>("GET", `/rules/${id}`),
  archiveRule: (id: string) => req("DELETE", `/rules/${id}`),
  getConflicts: () => req<Conflict[]>("GET", "/rules/conflicts"),

  resolveConflict: (conflict_id: string, resolution_rule_id: string) =>
    req("POST", `/rules/conflicts/${conflict_id}/resolve`, {
      resolution_rule_id,
    }),

  ignoreConflict: (conflict_id: string) =>
    req("POST", `/rules/conflicts/${conflict_id}/ignore`, {}),

  // ── Compiled Prompt ────────────────────────────────────────────────────────

  getCompiledPrompt: () =>
    req<{
      version_id: string;
      created_at: string;
      content: string;
      token_count: number;
      source_rule_count: number;
    }>("GET", "/compiled-prompt"),

  getCompiledPromptHistory: () =>
    req<PromptVersion[]>("GET", "/compiled-prompt/history"),

  rollbackPrompt: (version_id: string) =>
    req("POST", `/compiled-prompt/rollback/${version_id}`, {}),

  triggerCompile: () => req("POST", "/compile", {}),

  // ── Stats & Config ─────────────────────────────────────────────────────────

  getStats: () =>
    req<{
      total_rules: number;
      rules_by_tier: Record<string, number>;
      total_episodes: number;
      pending_conflicts: number;
      compiled_prompt_version: string | null;
      compiled_prompt_tokens: number;
    }>("GET", "/stats"),

  getConfig: () => req<Record<string, unknown>>("GET", "/config"),
  updateConfig: (config: Record<string, unknown>) =>
    req("POST", "/config", { config }),

  triggerRepair: () => req("POST", "/admin/repair", {}),

  // ── User Memory ────────────────────────────────────────────────────────────

  getUserMemory: (user_id: string) =>
    req<Record<string, string>>("GET", `/users/${user_id}/memory`),

  getUserMemoryHistory: (user_id: string) =>
    req<MemoryEntry[]>("GET", `/users/${user_id}/memory/history`),

  upsertUserMemory: (user_id: string, key: string, value: string) =>
    req("POST", `/users/${user_id}/memory`, { key, value }),

  deleteUserMemory: (user_id: string, key: string) =>
    req("DELETE", `/users/${user_id}/memory/${key}`),

  deleteAllUserMemory: (user_id: string) =>
    req("DELETE", `/users/${user_id}/memory`),
};

// ── Types ─────────────────────────────────────────────────────────────────────

export interface Rule {
  id: string;
  created_at: string;
  last_accessed: string;
  trigger_pattern: string;
  rule_text: string;
  source_episode_id: string;
  pos_count: number;
  neg_count: number;
  confidence: number;
  tier: "hot" | "warm" | "cold";
  hot_score: number;
  access_count: number;
  contradicts: string[];
  scope: string;
  tags: string[];
}

export interface Conflict {
  id: string;
  detected_at: string;
  rule_a_id: string;
  rule_b_id: string;
  overlap_score: number;
  status: "pending" | "resolved" | "ignored";
  resolution_rule_id: string | null;
  detection_stage: "stage1" | "stage2";
  reason: string;
}

export interface PromptVersion {
  version_id: string;
  created_at: string;
  token_count: number;
  source_rule_count: number;
  superseded_by: string | null;
}

export interface MemoryEntry {
  id: string;
  key: string;
  value: string;
  source: "explicit" | "inferred";
  confidence: number;
  created_at: string;
  updated_at: string;
  last_used: string;
}

// ── WebSocket helper ──────────────────────────────────────────────────────────

export function createChatSocket(
  conversation_id: string,
  onMessage: (data: { type: string; data: unknown }) => void,
  onError?: (e: Event) => void
): WebSocket {
  const ws = new WebSocket(`ws://localhost:8000/ws/chat/${conversation_id}`);
  ws.onmessage = (e) => {
    try {
      onMessage(JSON.parse(e.data));
    } catch (_) {
      /* ignore parse errors */
    }
  };
  if (onError) ws.onerror = onError;
  return ws;
}
