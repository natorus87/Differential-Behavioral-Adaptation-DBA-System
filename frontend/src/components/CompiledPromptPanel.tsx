import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";

export default function CompiledPromptPanel() {
  const qc = useQueryClient();

  const { data: current } = useQuery({
    queryKey: ["compiled-prompt"],
    queryFn: api.getCompiledPrompt,
    refetchInterval: 30_000,
  });

  const { data: history = [] } = useQuery({
    queryKey: ["compiled-prompt-history"],
    queryFn: api.getCompiledPromptHistory,
  });

  const compile = useMutation({
    mutationFn: api.triggerCompile,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["compiled-prompt"] });
      qc.invalidateQueries({ queryKey: ["compiled-prompt-history"] });
    },
  });

  const rollback = useMutation({
    mutationFn: (version_id: string) => api.rollbackPrompt(version_id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["compiled-prompt"] });
      qc.invalidateQueries({ queryKey: ["compiled-prompt-history"] });
    },
  });

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <h3 className="font-semibold text-gray-200">Compiled System Prompt</h3>
        <button
          className="px-3 py-1 text-xs bg-indigo-600 hover:bg-indigo-700 rounded disabled:opacity-50"
          onClick={() => compile.mutate()}
          disabled={compile.isPending}
        >
          {compile.isPending ? "Compiling…" : "Recompile"}
        </button>
      </div>

      {current?.content ? (
        <pre className="bg-gray-900 border border-gray-700 rounded p-3 text-xs text-gray-300 whitespace-pre-wrap max-h-64 overflow-auto">
          {current.content}
        </pre>
      ) : (
        <p className="text-gray-500 text-sm italic">No compiled prompt yet.</p>
      )}

      {current && (
        <div className="text-xs text-gray-500">
          Version: {current.version_id?.slice(0, 8)}… | Tokens: {current.token_count} |
          Rules: {current.source_rule_count}
        </div>
      )}

      {history.length > 1 && (
        <div>
          <h4 className="text-sm font-medium text-gray-400 mb-2">Version History</h4>
          <div className="space-y-1 max-h-48 overflow-auto">
            {history.map((v) => (
              <div
                key={v.version_id}
                className="flex items-center gap-2 text-xs text-gray-500"
              >
                <span className="font-mono">{v.version_id.slice(0, 8)}…</span>
                <span>{new Date(v.created_at).toLocaleString()}</span>
                <span>{v.token_count} tok</span>
                {!v.superseded_by ? (
                  <span className="ml-auto text-green-400 font-bold">ACTIVE</span>
                ) : (
                  <button
                    className="ml-auto text-indigo-400 hover:text-indigo-300"
                    onClick={() => rollback.mutate(v.version_id)}
                  >
                    Rollback
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
