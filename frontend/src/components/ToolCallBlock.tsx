import { useState } from "react";
import type { ToolCall } from "../api/client";

export default function ToolCallBlock({ tc }: { tc: ToolCall }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="my-1 border border-gray-700 rounded bg-gray-900 text-xs">
      <button
        className="w-full flex items-center gap-2 px-3 py-1.5 text-left text-gray-400 hover:text-gray-200"
        onClick={() => setOpen((o) => !o)}
      >
        <span className={`w-2 h-2 rounded-full ${tc.success ? "bg-green-500" : "bg-red-500"}`} />
        <span className="font-mono text-indigo-300">{tc.name}</span>
        <span className="ml-auto text-gray-600">{tc.latency_ms}ms</span>
        <span>{open ? "▲" : "▼"}</span>
      </button>
      {open && (
        <div className="px-3 pb-2 space-y-1">
          <div className="text-gray-500">Args:</div>
          <pre className="bg-gray-800 rounded p-1 overflow-auto text-gray-300">
            {JSON.stringify(tc.args, null, 2)}
          </pre>
          <div className="text-gray-500">Result:</div>
          <pre className="bg-gray-800 rounded p-1 overflow-auto text-gray-300 whitespace-pre-wrap">
            {tc.result}
          </pre>
        </div>
      )}
    </div>
  );
}
