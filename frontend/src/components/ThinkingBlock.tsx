import { useState } from "react";

export interface ThinkingStep {
  type: "thinking" | "tool_call";
  data: string | Record<string, unknown>;
}

interface Props {
  steps: ThinkingStep[];
  isStreaming?: boolean;
}

export default function ThinkingBlock({ steps, isStreaming = false }: Props) {
  const [expanded, setExpanded] = useState(false);

  const toolCallCount = steps.filter((s) => s.type === "tool_call").length;
  const label = isStreaming
    ? "Thinking…"
    : toolCallCount > 0
    ? `Thought · used ${toolCallCount} tool${toolCallCount > 1 ? "s" : ""}`
    : "Thought";

  return (
    <div className="max-w-2xl w-full mb-1">
      {/* Header / toggle */}
      <button
        className="flex items-center gap-1.5 text-xs text-gray-500 hover:text-gray-300 transition-colors"
        onClick={() => setExpanded((o) => !o)}
      >
        {/* Spinner while streaming, chevron when done */}
        {isStreaming ? (
          <span className="inline-block w-3 h-3 border-2 border-gray-600 border-t-indigo-400 rounded-full animate-spin" />
        ) : (
          <span className="text-gray-600">{expanded ? "▾" : "▸"}</span>
        )}
        <span className={isStreaming ? "animate-pulse" : ""}>{label}</span>
      </button>

      {/* Expanded content */}
      {expanded && steps.length > 0 && (
        <div className="mt-1.5 border-l-2 border-gray-700 pl-3 space-y-1.5">
          {steps.map((step, i) => (
            <div key={i}>
              {step.type === "thinking" ? (
                <p className="text-xs text-gray-500">{step.data as string}</p>
              ) : (
                <ToolCallStep tc={step.data as Record<string, unknown>} />
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function ToolCallStep({ tc }: { tc: Record<string, unknown> }) {
  const [open, setOpen] = useState(false);
  const name = tc.name as string;
  const success = tc.success as boolean;
  const latency = tc.latency_ms as number;

  return (
    <div className="text-xs">
      <button
        className="flex items-center gap-1.5 text-gray-400 hover:text-gray-200 transition-colors"
        onClick={() => setOpen((o) => !o)}
      >
        <span>{open ? "▾" : "▸"}</span>
        <span className={success ? "text-green-500" : "text-red-500"}>⬤</span>
        <span className="font-mono">{name}</span>
        <span className="text-gray-600">({latency}ms)</span>
      </button>

      {open && (
        <div className="mt-1 space-y-1">
          <div>
            <span className="text-gray-600">Args: </span>
            <code className="text-gray-400 bg-gray-900 px-1 rounded">
              {JSON.stringify(tc.args)}
            </code>
          </div>
          <div>
            <span className="text-gray-600">Result: </span>
            <code className="text-gray-400 bg-gray-900 px-1 rounded break-all">
              {String(tc.result).slice(0, 200)}
              {String(tc.result).length > 200 ? "…" : ""}
            </code>
          </div>
        </div>
      )}
    </div>
  );
}
