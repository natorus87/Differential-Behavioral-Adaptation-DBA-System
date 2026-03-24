import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, type MemoryEntry } from "../api/client";

const USER_ID = "default-user";

export default function Settings() {
  const qc = useQueryClient();

  const { data: config } = useQuery({
    queryKey: ["config"],
    queryFn: api.getConfig,
  });

  const [localConfig, setLocalConfig] = useState<Record<string, unknown>>({});

  useEffect(() => {
    if (config) setLocalConfig(config);
  }, [config]);

  const saveConfig = useMutation({
    mutationFn: () => api.updateConfig(localConfig),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["config"] }),
  });

  const repair = useMutation({ mutationFn: api.triggerRepair });

  return (
    <div className="p-6 overflow-auto max-w-3xl space-y-10">
      <h1 className="text-xl font-bold text-gray-100">Settings</h1>

      {/* Config section */}
      <section>
        <h2 className="text-lg font-semibold text-gray-300 mb-4">
          System Configuration
        </h2>
        <div className="bg-gray-800 rounded-xl p-4 space-y-4">
          <ConfigField
            label="LLM Base URL"
            value={String(localConfig.llm_base_url ?? "")}
            onChange={(v) => setLocalConfig((c) => ({ ...c, llm_base_url: v }))}
          />
          <ConfigField
            label="Chat Model"
            value={String(localConfig.llm_model ?? "")}
            onChange={(v) => setLocalConfig((c) => ({ ...c, llm_model: v }))}
          />
          <ConfigField
            label="Distiller Model"
            value={String(localConfig.distiller_model ?? "")}
            onChange={(v) => setLocalConfig((c) => ({ ...c, distiller_model: v }))}
          />

          <SliderField
            label="Decay λ"
            value={Number(localConfig.decay_lambda ?? 0.02)}
            min={0.001}
            max={0.1}
            step={0.001}
            onChange={(v) => setLocalConfig((c) => ({ ...c, decay_lambda: v }))}
          />
          <SliderField
            label="Hot score threshold"
            value={Number(localConfig.hot_threshold ?? 0.6)}
            min={0.1}
            max={1.0}
            step={0.05}
            onChange={(v) => setLocalConfig((c) => ({ ...c, hot_threshold: v }))}
          />
          <SliderField
            label="Cold score threshold"
            value={Number(localConfig.cold_threshold ?? 0.3)}
            min={0.05}
            max={0.9}
            step={0.05}
            onChange={(v) => setLocalConfig((c) => ({ ...c, cold_threshold: v }))}
          />
          <SliderField
            label="Conflict overlap threshold"
            value={Number(localConfig.conflict_overlap_threshold ?? 0.85)}
            min={0.5}
            max={1.0}
            step={0.05}
            onChange={(v) =>
              setLocalConfig((c) => ({ ...c, conflict_overlap_threshold: v }))
            }
          />

          <div className="flex gap-3 pt-2">
            <button
              className="px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white text-sm rounded disabled:opacity-50"
              onClick={() => saveConfig.mutate()}
              disabled={saveConfig.isPending}
            >
              {saveConfig.isPending ? "Saving…" : "Save Config"}
            </button>
            <button
              className="px-4 py-2 bg-gray-700 hover:bg-gray-600 text-white text-sm rounded disabled:opacity-50"
              onClick={() => repair.mutate()}
              disabled={repair.isPending}
            >
              {repair.isPending
                ? "Repairing…"
                : `Repair Writes ${repair.data ? `(${(repair.data as { repaired_count: number }).repaired_count} fixed)` : ""}`}
            </button>
          </div>

          {saveConfig.isSuccess && (
            <p className="text-green-400 text-sm">Config saved and hot-reloaded.</p>
          )}
        </div>
      </section>

      {/* User memory section */}
      <UserMemorySection />
    </div>
  );
}

// ── User Memory ───────────────────────────────────────────────────────────────

function UserMemorySection() {
  const qc = useQueryClient();
  const [newKey, setNewKey] = useState("");
  const [newValue, setNewValue] = useState("");

  const { data: entries = [] } = useQuery({
    queryKey: ["user-memory-history", USER_ID],
    queryFn: () => api.getUserMemoryHistory(USER_ID),
    refetchInterval: 20_000,
  });

  const upsert = useMutation({
    mutationFn: () => api.upsertUserMemory(USER_ID, newKey, newValue),
    onSuccess: () => {
      setNewKey("");
      setNewValue("");
      qc.invalidateQueries({ queryKey: ["user-memory-history"] });
    },
  });

  const del = useMutation({
    mutationFn: (key: string) => api.deleteUserMemory(USER_ID, key),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["user-memory-history"] }),
  });

  const delAll = useMutation({
    mutationFn: () => api.deleteAllUserMemory(USER_ID),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["user-memory-history"] }),
  });

  return (
    <section>
      <h2 className="text-lg font-semibold text-gray-300 mb-4">
        User Profile Memory
      </h2>
      <div className="bg-gray-800 rounded-xl p-4 space-y-4">
        {/* Add fact */}
        <div className="flex gap-2">
          <input
            className="bg-gray-700 text-gray-100 rounded px-2 py-1 text-sm w-36"
            placeholder="Key"
            value={newKey}
            onChange={(e) => setNewKey(e.target.value)}
          />
          <input
            className="bg-gray-700 text-gray-100 rounded px-2 py-1 text-sm flex-1"
            placeholder="Value"
            value={newValue}
            onChange={(e) => setNewValue(e.target.value)}
          />
          <button
            className="px-3 py-1 bg-indigo-600 hover:bg-indigo-700 text-white text-sm rounded disabled:opacity-50"
            onClick={() => upsert.mutate()}
            disabled={!newKey || !newValue || upsert.isPending}
          >
            Add
          </button>
        </div>

        {/* Fact table */}
        {entries.length === 0 ? (
          <p className="text-gray-500 text-sm italic">No facts stored.</p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-gray-500 text-xs text-left border-b border-gray-700">
                <th className="pb-1">Key</th>
                <th className="pb-1">Value</th>
                <th className="pb-1">Source</th>
                <th className="pb-1">Confidence</th>
                <th className="pb-1"></th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e: MemoryEntry) => (
                <tr key={e.key} className="border-b border-gray-700/50">
                  <td className="py-1.5 font-mono text-indigo-300">{e.key}</td>
                  <td className="py-1.5 text-gray-200">{e.value}</td>
                  <td className="py-1.5">
                    <span
                      className={`text-xs px-1.5 py-0.5 rounded ${
                        e.source === "explicit"
                          ? "bg-green-800 text-green-300"
                          : "bg-yellow-800 text-yellow-300"
                      }`}
                    >
                      {e.source}
                    </span>
                  </td>
                  <td className="py-1.5 text-gray-400 font-mono text-xs">
                    {(e.confidence * 100).toFixed(0)}%
                  </td>
                  <td className="py-1.5 text-right">
                    <button
                      className="text-xs text-gray-600 hover:text-red-400"
                      onClick={() => del.mutate(e.key)}
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {entries.length > 0 && (
          <button
            className="text-xs text-red-600 hover:text-red-400"
            onClick={() => delAll.mutate()}
          >
            Forget all facts
          </button>
        )}
      </div>
    </section>
  );
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function ConfigField({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className="flex items-center gap-3">
      <label className="text-sm text-gray-400 w-40 shrink-0">{label}</label>
      <input
        className="bg-gray-700 text-gray-100 rounded px-2 py-1 text-sm flex-1"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </div>
  );
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex items-center gap-3">
      <label className="text-sm text-gray-400 w-40 shrink-0">{label}</label>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="flex-1"
      />
      <span className="text-sm text-gray-300 w-12 text-right font-mono">
        {value.toFixed(step < 0.01 ? 3 : 2)}
      </span>
    </div>
  );
}
