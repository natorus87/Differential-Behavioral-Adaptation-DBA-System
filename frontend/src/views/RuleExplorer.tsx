import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import RuleCard from "../components/RuleCard";
import ConflictAlertPanel from "../components/ConflictAlertPanel";
import CompiledPromptPanel from "../components/CompiledPromptPanel";

const TIERS = ["", "hot", "warm", "cold"];

export default function RuleExplorer() {
  const [tier, setTier] = useState("");
  const [minConf, setMinConf] = useState(0);
  const [tag, setTag] = useState("");
  const [tab, setTab] = useState<"rules" | "conflicts" | "prompt">("rules");

  const { data: rules = [], isLoading } = useQuery({
    queryKey: ["rules", tier, minConf, tag],
    queryFn: () =>
      api.getRules({
        tier: tier || undefined,
        min_confidence: minConf > 0 ? minConf / 100 : undefined,
        tags: tag || undefined,
      }),
    refetchInterval: 15_000,
  });

  return (
    <div className="p-6 h-full overflow-auto">
      <h1 className="text-xl font-bold text-gray-100 mb-4">Rule Explorer</h1>

      {/* Tabs */}
      <div className="flex gap-2 mb-6 border-b border-gray-800 pb-2">
        {(["rules", "conflicts", "prompt"] as const).map((t) => (
          <button
            key={t}
            className={`px-4 py-1.5 text-sm rounded-t capitalize ${
              tab === t
                ? "bg-gray-800 text-indigo-400 font-semibold"
                : "text-gray-500 hover:text-gray-300"
            }`}
            onClick={() => setTab(t)}
          >
            {t === "conflicts" ? "Conflict Alerts" : t === "prompt" ? "Compiled Prompt" : "Rules"}
          </button>
        ))}
      </div>

      {tab === "rules" && (
        <>
          {/* Filters */}
          <div className="flex flex-wrap gap-4 mb-4 items-end">
            <label className="flex flex-col gap-1 text-xs text-gray-400">
              Tier
              <select
                className="bg-gray-800 text-gray-200 rounded px-2 py-1 text-sm"
                value={tier}
                onChange={(e) => setTier(e.target.value)}
              >
                <option value="">All</option>
                {TIERS.filter(Boolean).map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-gray-400">
              Min confidence: {minConf}%
              <input
                type="range"
                min={0}
                max={100}
                value={minConf}
                onChange={(e) => setMinConf(Number(e.target.value))}
                className="w-32"
              />
            </label>

            <label className="flex flex-col gap-1 text-xs text-gray-400">
              Tag filter
              <input
                className="bg-gray-800 text-gray-200 rounded px-2 py-1 text-sm w-36"
                placeholder="tone, formatting…"
                value={tag}
                onChange={(e) => setTag(e.target.value)}
              />
            </label>

            <span className="text-xs text-gray-600 self-end">
              {rules.length} rules
            </span>
          </div>

          {isLoading ? (
            <p className="text-gray-500">Loading…</p>
          ) : rules.length === 0 ? (
            <p className="text-gray-500 italic">No rules found.</p>
          ) : (
            <div className="grid gap-3 grid-cols-1 xl:grid-cols-2">
              {rules.map((r) => (
                <RuleCard key={r.id} rule={r} />
              ))}
            </div>
          )}
        </>
      )}

      {tab === "conflicts" && <ConflictAlertPanel />}
      {tab === "prompt" && <CompiledPromptPanel />}
    </div>
  );
}
