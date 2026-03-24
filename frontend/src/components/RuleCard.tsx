import type { Rule } from "../api/client";
import { api } from "../api/client";
import { useMutation, useQueryClient } from "@tanstack/react-query";

const TIER_COLORS: Record<string, string> = {
  hot: "bg-red-600",
  warm: "bg-yellow-600",
  cold: "bg-blue-700",
};

interface Props {
  rule: Rule;
}

export default function RuleCard({ rule }: Props) {
  const qc = useQueryClient();
  const archive = useMutation({
    mutationFn: () => api.archiveRule(rule.id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["rules"] }),
  });

  return (
    <div className="bg-gray-800 rounded-lg p-4 border border-gray-700 flex flex-col gap-2">
      <div className="flex items-center gap-2 flex-wrap">
        <span
          className={`text-xs font-bold px-2 py-0.5 rounded uppercase ${TIER_COLORS[rule.tier] ?? "bg-gray-600"}`}
        >
          {rule.tier}
        </span>
        {rule.tags.map((t) => (
          <span key={t} className="text-xs bg-gray-700 px-2 py-0.5 rounded text-gray-300">
            {t}
          </span>
        ))}
        <span className="ml-auto text-xs text-gray-500 font-mono">
          {rule.scope}
        </span>
      </div>

      <div>
        <div className="text-xs text-gray-500 mb-0.5">Trigger</div>
        <p className="text-sm text-gray-300 italic">{rule.trigger_pattern}</p>
      </div>

      <div>
        <div className="text-xs text-gray-500 mb-0.5">Rule</div>
        <p className="text-sm text-gray-100">{rule.rule_text}</p>
      </div>

      <div className="flex items-center gap-4 text-xs text-gray-500">
        <span>
          Confidence:{" "}
          <span className="text-gray-300 font-mono">
            {(rule.confidence * 100).toFixed(0)}%
          </span>
        </span>
        <span>
          Hot score:{" "}
          <span className="text-gray-300 font-mono">
            {rule.hot_score.toFixed(3)}
          </span>
        </span>
        <span>
          Access:{" "}
          <span className="text-gray-300 font-mono">{rule.access_count}</span>
        </span>
        <span className="ml-auto">
          {new Date(rule.created_at).toLocaleDateString()}
        </span>
      </div>

      {/* Confidence bar */}
      <div className="w-full bg-gray-700 rounded-full h-1.5">
        <div
          className="bg-indigo-500 h-1.5 rounded-full"
          style={{ width: `${rule.confidence * 100}%` }}
        />
      </div>

      <button
        className="self-end text-xs text-gray-600 hover:text-red-400 transition-colors"
        onClick={() => archive.mutate()}
        disabled={archive.isPending}
      >
        {archive.isPending ? "Archiving…" : "Archive"}
      </button>
    </div>
  );
}
