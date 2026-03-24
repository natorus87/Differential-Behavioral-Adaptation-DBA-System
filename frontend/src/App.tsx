import { useEffect, useState } from "react";
import {
  BrowserRouter,
  NavLink,
  Route,
  Routes,
  useLocation,
  useNavigate,
  useSearchParams,
} from "react-router-dom";
import Chat from "./views/Chat";
import RuleExplorer from "./views/RuleExplorer";
import Settings from "./views/Settings";
import Stats from "./views/Stats";

interface ConvMeta {
  id: string;
  title: string;
  createdAt: string;
}

const STORAGE_KEY = "dba_conversations";

function loadConvHistory(): ConvMeta[] {
  try {
    const raw: ConvMeta[] = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return raw.map(({ id, title, createdAt }) => ({ id, title, createdAt }));
  } catch {
    return [];
  }
}

const NAV = [
  { to: "/", label: "Chat" },
  { to: "/rules", label: "Rules" },
  { to: "/stats", label: "Stats" },
  { to: "/settings", label: "Settings" },
];

function AppLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const [convHistory, setConvHistory] = useState<ConvMeta[]>(loadConvHistory);

  const isChat = location.pathname === "/";
  const activeConvId = searchParams.get("conv");

  // Refresh conversation list when Chat.tsx updates localStorage
  useEffect(() => {
    const refresh = () => setConvHistory(loadConvHistory());
    window.addEventListener("dba_conv_updated", refresh);
    return () => window.removeEventListener("dba_conv_updated", refresh);
  }, []);

  const deleteConv = (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    const updated = convHistory.filter((c) => c.id !== id);
    const full: unknown[] = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    const filtered = (full as { id: string }[]).filter((c) => c.id !== id);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(filtered));
    setConvHistory(updated);
    if (activeConvId === id) navigate("/");
  };

  return (
    <div className="flex h-screen overflow-hidden">
      {/* ── Left sidebar ── */}
      <nav className="w-56 bg-gray-900 border-r border-gray-800 flex flex-col shrink-0">
        {/* Logo */}
        <div className="px-4 pt-4 pb-3">
          <div className="text-lg font-bold text-indigo-400">DBA System</div>
        </div>

        {/* Nav links */}
        <div className="px-2 space-y-0.5">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.to === "/"}
              className={({ isActive }) =>
                `block px-3 py-2 rounded text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-indigo-600 text-white"
                    : "text-gray-400 hover:text-white hover:bg-gray-800"
                }`
              }
            >
              {n.label}
            </NavLink>
          ))}
        </div>

        {/* Conversation history – only when on Chat route */}
        {isChat && (
          <div className="flex flex-col flex-1 overflow-hidden mt-3 border-t border-gray-800">
            <div className="px-2 pt-2 pb-1">
              <button
                className="w-full px-3 py-1.5 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors"
                onClick={() => navigate("/")}
              >
                <span className="text-sm leading-none">+</span> New chat
              </button>
            </div>

            <div className="flex-1 overflow-y-auto px-2 pb-2 space-y-0.5 mt-1">
              {convHistory.length === 0 && (
                <p className="text-xs text-gray-600 text-center py-4">No conversations yet</p>
              )}
              {convHistory.map((conv) => (
                <div
                  key={conv.id}
                  className={`group relative rounded-lg px-3 py-2 cursor-pointer transition-colors ${
                    activeConvId === conv.id
                      ? "bg-gray-700 text-white"
                      : "text-gray-400 hover:bg-gray-800 hover:text-gray-200"
                  }`}
                  onClick={() => navigate(`/?conv=${conv.id}`)}
                >
                  <p className="truncate pr-4 text-xs font-medium leading-snug">{conv.title}</p>
                  <p className="text-xs text-gray-600 mt-0.5">
                    {new Date(conv.createdAt).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                    })}
                  </p>
                  <button
                    className="absolute right-1.5 top-2 opacity-0 group-hover:opacity-100 text-gray-600 hover:text-red-400 text-xs transition-opacity"
                    onClick={(e) => deleteConv(e, conv.id)}
                    title="Delete"
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </nav>

      {/* ── Main content ── */}
      <main className="flex-1 overflow-auto">
        <Routes>
          <Route path="/" element={<Chat />} />
          <Route path="/rules" element={<RuleExplorer />} />
          <Route path="/stats" element={<Stats />} />
          <Route path="/settings" element={<Settings />} />
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppLayout />
    </BrowserRouter>
  );
}
