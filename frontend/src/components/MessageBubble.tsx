import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ToolCall } from "../api/client";
import ToolCallBlock from "./ToolCallBlock";
import ThinkingBlock, { type ThinkingStep } from "./ThinkingBlock";

interface Props {
  role: "user" | "assistant";
  content: string;
  episode_id?: string;
  tool_calls?: ToolCall[];
  thinking?: ThinkingStep[];
  isStreaming?: boolean;
  onFeedback?: (type: "positive" | "negative" | "correction", text?: string) => void;
}

// Markdown component overrides – styled for the dark chat bubble
const mdComponents = {
  p: ({ children }: { children?: React.ReactNode }) => (
    <p className="mb-2 last:mb-0">{children}</p>
  ),
  h1: ({ children }: { children?: React.ReactNode }) => (
    <h1 className="text-base font-bold mt-3 mb-1">{children}</h1>
  ),
  h2: ({ children }: { children?: React.ReactNode }) => (
    <h2 className="text-sm font-bold mt-3 mb-1">{children}</h2>
  ),
  h3: ({ children }: { children?: React.ReactNode }) => (
    <h3 className="text-sm font-semibold mt-2 mb-1">{children}</h3>
  ),
  ul: ({ children }: { children?: React.ReactNode }) => (
    <ul className="list-disc list-outside pl-5 mb-2 space-y-0.5">{children}</ul>
  ),
  ol: ({ children }: { children?: React.ReactNode }) => (
    <ol className="list-decimal list-outside pl-5 mb-2 space-y-0.5">{children}</ol>
  ),
  li: ({ children }: { children?: React.ReactNode }) => (
    <li className="leading-relaxed">{children}</li>
  ),
  // Block code (fenced with ```) vs inline code
  code: ({
    inline,
    className,
    children,
    ...props
  }: {
    inline?: boolean;
    className?: string;
    children?: React.ReactNode;
  }) =>
    inline ? (
      <code
        className="bg-gray-900 rounded px-1 py-0.5 font-mono text-xs text-pink-300"
        {...props}
      >
        {children}
      </code>
    ) : (
      <code className={`font-mono text-xs text-gray-200 ${className ?? ""}`} {...props}>
        {children}
      </code>
    ),
  pre: ({ children }: { children?: React.ReactNode }) => (
    <pre className="bg-gray-900 rounded-lg p-3 mb-2 overflow-x-auto text-xs leading-relaxed">
      {children}
    </pre>
  ),
  a: ({ children, href }: { children?: React.ReactNode; href?: string }) => (
    <a
      href={href}
      className="text-indigo-400 hover:underline"
      target="_blank"
      rel="noopener noreferrer"
    >
      {children}
    </a>
  ),
  blockquote: ({ children }: { children?: React.ReactNode }) => (
    <blockquote className="border-l-2 border-gray-600 pl-3 text-gray-400 italic my-2">
      {children}
    </blockquote>
  ),
  strong: ({ children }: { children?: React.ReactNode }) => (
    <strong className="font-semibold">{children}</strong>
  ),
  em: ({ children }: { children?: React.ReactNode }) => (
    <em className="italic">{children}</em>
  ),
  table: ({ children }: { children?: React.ReactNode }) => (
    <div className="overflow-x-auto mb-2">
      <table className="w-full border-collapse text-xs">{children}</table>
    </div>
  ),
  th: ({ children }: { children?: React.ReactNode }) => (
    <th className="border border-gray-600 px-2 py-1 bg-gray-700 font-medium text-left">
      {children}
    </th>
  ),
  td: ({ children }: { children?: React.ReactNode }) => (
    <td className="border border-gray-600 px-2 py-1">{children}</td>
  ),
  hr: () => <hr className="border-gray-700 my-3" />,
};

export default function MessageBubble({
  role,
  content,
  tool_calls = [],
  thinking,
  isStreaming = false,
  onFeedback,
}: Props) {
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [correctionText, setCorrectionText] = useState("");
  const [feedbackDone, setFeedbackDone] = useState<string | null>(null);

  const isUser = role === "user";

  const handleFeedback = (type: "positive" | "negative" | "correction", text?: string) => {
    onFeedback?.(type, text);
    setFeedbackDone(type);
    setFeedbackOpen(false);
  };

  return (
    <div className={`flex flex-col ${isUser ? "items-end" : "items-start"} gap-1`}>
      {/* Thinking block – only for assistant messages */}
      {!isUser && (thinking && thinking.length > 0 || isStreaming) && (
        <ThinkingBlock steps={thinking ?? []} isStreaming={isStreaming} />
      )}

      <div
        className={`max-w-2xl rounded-2xl px-4 py-2 text-sm ${
          isUser
            ? "bg-indigo-600 text-white rounded-br-none"
            : "bg-gray-800 text-gray-100 rounded-bl-none"
        }`}
      >
        {isUser ? (
          <p className="whitespace-pre-wrap">{content}</p>
        ) : (
          <div className="markdown-body">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={mdComponents as never}
            >
              {content}
            </ReactMarkdown>
            {isStreaming && (
              <span className="inline-block w-0.5 h-4 bg-gray-400 animate-pulse ml-0.5 align-text-bottom" />
            )}
          </div>
        )}
      </div>

      {/* Tool calls */}
      {tool_calls.length > 0 && (
        <div className="max-w-2xl w-full">
          {tool_calls.map((tc, i) => (
            <ToolCallBlock key={i} tc={tc} />
          ))}
        </div>
      )}

      {/* Feedback buttons (assistant only) */}
      {!isUser && onFeedback && (
        <div className="flex items-center gap-1 text-xs text-gray-600">
          {feedbackDone ? (
            <span className="text-green-500">
              {feedbackDone === "positive" ? "👍 Thanks!" : "👎 Noted"}
            </span>
          ) : (
            <>
              <button
                className="hover:text-green-400"
                title="Positive feedback"
                onClick={() => handleFeedback("positive")}
              >
                👍
              </button>
              <button
                className="hover:text-red-400"
                title="Negative feedback"
                onClick={() => setFeedbackOpen((o) => !o)}
              >
                👎
              </button>
              <button
                className="hover:text-yellow-400"
                title="Correction"
                onClick={() => setFeedbackOpen((o) => !o)}
              >
                ✏️
              </button>
            </>
          )}
        </div>
      )}

      {feedbackOpen && (
        <div className="max-w-2xl w-full bg-gray-800 rounded p-2 flex flex-col gap-2">
          <textarea
            className="w-full bg-gray-700 text-sm text-gray-100 rounded p-2 resize-none"
            rows={2}
            placeholder="Describe the issue or provide the correct response..."
            value={correctionText}
            onChange={(e) => setCorrectionText(e.target.value)}
          />
          <div className="flex gap-2">
            <button
              className="px-3 py-1 bg-red-600 hover:bg-red-700 text-white text-xs rounded"
              onClick={() => handleFeedback("negative", correctionText)}
            >
              Submit Negative
            </button>
            <button
              className="px-3 py-1 bg-yellow-600 hover:bg-yellow-700 text-white text-xs rounded"
              onClick={() => handleFeedback("correction", correctionText)}
            >
              Submit Correction
            </button>
            <button
              className="px-3 py-1 bg-gray-600 hover:bg-gray-700 text-white text-xs rounded"
              onClick={() => setFeedbackOpen(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
