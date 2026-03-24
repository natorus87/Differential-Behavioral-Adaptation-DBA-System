import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, type Conflict } from "../api/client";

export default function ConflictAlertPanel() {
  const qc = useQueryClient();
  const { data: conflicts = [], isLoading } = useQuery({
    queryKey: ["conflicts"],
    queryFn: api.getConflicts,
    refetchInterval: 15_000,
  });

  const ignore = useMutation({
    mutationFn: (id: string) => api.ignoreConflict(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["conflicts"] }),
  });

  if (isLoading) return <div className="text-gray-500 text-sm">Loading conflicts…</div>;

  if (!conflicts.length) {
    return (
      <div className="text-gray-500 text-sm italic">No pending conflicts.</div>
    );
  }

  return (
    <div className="space-y-3">
      {conflicts.map((c) => (
        <ConflictRow key={c.id} conflict={c} onIgnore={() => ignore.mutate(c.id)} />
      ))}
    </div>
  );
}

function ConflictRow({
  conflict,
  onIgnore,
}: {
  conflict: Conflict;
  onIgnore: () => void;
}) {
  const qc = useQueryClient();
  const resolve = useMutation({
    mutationFn: (rule_id: string) =>
      api.resolveConflict(conflict.id, rule_id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["conflicts"] }),
  });

  return (
    <div className="bg-gray-800 border border-yellow-700 rounded-lg p-3 text-sm space-y-2">
      <div className="flex items-center gap-2">
        <span className="text-yellow-400 font-bold">⚠ Conflict</span>
        <span className="text-xs bg-gray-700 px-2 py-0.5 rounded">
          {conflict.detection_stage}
        </span>
        <span className="ml-auto text-xs text-gray-500">
          score: {(conflict.overlap_score * 100).toFixed(0)}%
        </span>
      </div>
      {conflict.reason && (
        <p className="text-gray-400 text-xs">{conflict.reason}</p>
      )}
      <div className="font-mono text-xs text-gray-500">
        <div>A: {conflict.rule_a_id}</div>
        <div>B: {conflict.rule_b_id}</div>
      </div>
      <div className="flex gap-2">
        <button
          className="px-2 py-1 text-xs bg-indigo-700 hover:bg-indigo-600 rounded"
          onClick={() => resolve.mutate(conflict.rule_a_id)}
        >
          Keep A
        </button>
        <button
          className="px-2 py-1 text-xs bg-indigo-700 hover:bg-indigo-600 rounded"
          onClick={() => resolve.mutate(conflict.rule_b_id)}
        >
          Keep B
        </button>
        <button
          className="px-2 py-1 text-xs bg-gray-700 hover:bg-gray-600 rounded"
          onClick={onIgnore}
        >
          Ignore
        </button>
      </div>
    </div>
  );
}
