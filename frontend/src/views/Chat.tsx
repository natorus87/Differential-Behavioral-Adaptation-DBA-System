import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import MessageBubble from "../components/MessageBubble";
import type { ThinkingStep } from "../components/ThinkingBlock";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  episode_id?: string;
  thinking?: ThinkingStep[];
}

interface StoredConversation {
  id: string;
  title: string;
  createdAt: string;
  messages: Message[];
}

const USER_ID = "default-user";
const STORAGE_KEY = "dba_conversations";

// Detect dev vs production WebSocket URL
const WS_BASE =
  (window.location.protocol === "https:" ? "wss://" : "ws://") +
  window.location.host;

function loadStoredConversations(): StoredConversation[] {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
  } catch {
    return [];
  }
}

function persistConversations(convs: StoredConversation[]) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(convs));
  window.dispatchEvent(new CustomEvent("dba_conv_updated"));
}

export default function Chat() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const convParam = searchParams.get("conv");

  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  // Streaming state refs (avoid stale closures in ws handlers)
  const streamingMsgIdRef = useRef<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const convIdRef = useRef<string | null>(null);

  const bottomRef = useRef<HTMLDivElement>(null);
  const creating = useRef(false);

  // Keep convIdRef in sync
  useEffect(() => {
    convIdRef.current = conversationId;
  }, [conversationId]);

  // Load existing conversation OR create new one
  useEffect(() => {
    if (convParam) {
      const stored = loadStoredConversations();
      const conv = stored.find((c) => c.id === convParam);
      if (conv) {
        setConversationId(conv.id);
        setMessages(conv.messages);
        return;
      }
      return;
    }

    if (creating.current) return;
    creating.current = true;
    api.newConversation(USER_ID).then((r) => {
      setConversationId(r.conversation_id);
      setMessages([]);
      navigate(`/?conv=${r.conversation_id}`, { replace: true });
      creating.current = false;
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [convParam]);

  // Persist messages to localStorage whenever they change
  useEffect(() => {
    if (!conversationId || messages.length === 0) return;
    const firstUser = messages.find((m) => m.role === "user");
    const title = firstUser
      ? firstUser.content.slice(0, 42) + (firstUser.content.length > 42 ? "…" : "")
      : "New conversation";

    const stored = loadStoredConversations();
    const idx = stored.findIndex((c) => c.id === conversationId);
    const entry: StoredConversation = {
      id: conversationId,
      title,
      createdAt: idx >= 0 ? stored[idx].createdAt : new Date().toISOString(),
      messages,
    };
    const updated =
      idx >= 0
        ? stored.map((c) => (c.id === conversationId ? entry : c))
        : [entry, ...stored];
    persistConversations(updated);
  }, [messages, conversationId]);

  // Auto-scroll on new content
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  const handleSend = () => {
    const text = input.trim();
    if (!text || isStreaming || !conversationId) return;
    setInput("");

    // Add user message
    const userMsgId = Date.now().toString();
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "user", content: text },
    ]);

    // Placeholder assistant message (will be filled by stream)
    const assistantMsgId = userMsgId + "-a";
    streamingMsgIdRef.current = assistantMsgId;
    setMessages((prev) => [
      ...prev,
      { id: assistantMsgId, role: "assistant", content: "", thinking: [] },
    ]);
    setIsStreaming(true);

    // Open WebSocket
    const wsUrl = `${WS_BASE}/ws/chat/${conversationId}`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ message: text, user_id: USER_ID }));
    };

    ws.onmessage = (evt) => {
      const event = JSON.parse(evt.data) as {
        type: string;
        data: unknown;
      };

      const msgId = assistantMsgId;

      if (event.type === "thinking") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? {
                  ...m,
                  thinking: [
                    ...(m.thinking ?? []),
                    { type: "thinking", data: event.data as string },
                  ],
                }
              : m
          )
        );
      } else if (event.type === "tool_call") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? {
                  ...m,
                  thinking: [
                    ...(m.thinking ?? []),
                    { type: "tool_call", data: event.data as Record<string, unknown> },
                  ],
                }
              : m
          )
        );
      } else if (event.type === "token") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? { ...m, content: m.content + (event.data as string) }
              : m
          )
        );
      } else if (event.type === "done") {
        const done = event.data as {
          episode_id: string;
          tokens_used: number;
          prompt_version_id: string;
        };
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId ? { ...m, episode_id: done.episode_id } : m
          )
        );
        setIsStreaming(false);
        streamingMsgIdRef.current = null;
        ws.close();
      } else if (event.type === "error") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? { ...m, content: `Error: ${event.data as string}` }
              : m
          )
        );
        setIsStreaming(false);
        streamingMsgIdRef.current = null;
        ws.close();
      }
    };

    ws.onerror = () => {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? { ...m, content: "Connection error. Please try again." }
            : m
        )
      );
      setIsStreaming(false);
      streamingMsgIdRef.current = null;
    };

    ws.onclose = () => {
      if (streamingMsgIdRef.current === assistantMsgId) {
        // Closed before "done" – mark as done anyway
        setIsStreaming(false);
        streamingMsgIdRef.current = null;
      }
    };
  };

  const handleFeedback = async (
    episodeId: string,
    type: "positive" | "negative" | "correction",
    text?: string
  ) => {
    await api.feedback(episodeId, text ?? type, type, USER_ID);
  };

  return (
    <div className="flex flex-col h-full">
      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-6 space-y-4">
        {messages.length === 0 && (
          <div className="text-gray-600 text-center mt-20 text-sm">
            Send a message to start chatting.
          </div>
        )}
        {messages.map((m) => (
          <MessageBubble
            key={m.id}
            role={m.role}
            content={m.content}
            episode_id={m.episode_id}
            thinking={m.thinking}
            isStreaming={isStreaming && m.id === streamingMsgIdRef.current}
            onFeedback={
              m.role === "assistant" && m.episode_id
                ? (type, text) => handleFeedback(m.episode_id!, type, text)
                : undefined
            }
          />
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input bar */}
      <div className="border-t border-gray-800 p-4 flex gap-3">
        <textarea
          className="flex-1 bg-gray-800 text-gray-100 rounded-xl px-4 py-2.5 text-sm resize-none focus:outline-none focus:ring-2 focus:ring-indigo-500"
          rows={1}
          placeholder="Message…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSend();
            }
          }}
        />
        <button
          className="px-5 py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl text-sm font-medium disabled:opacity-50 transition-colors"
          onClick={handleSend}
          disabled={isStreaming || !input.trim()}
        >
          Send
        </button>
      </div>
    </div>
  );
}
