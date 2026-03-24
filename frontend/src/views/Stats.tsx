import { useQuery } from "@tanstack/react-query";
import {
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  Legend,
} from "recharts";
import { api } from "../api/client";

const TIER_COLORS: Record<string, string> = {
  hot: "#ef4444",
  warm: "#f59e0b",
  cold: "#3b82f6",
};

export default function Stats() {
  const { data: stats, isLoading } = useQuery({
    queryKey: ["stats"],
    queryFn: api.getStats,
    refetchInterval: 10_000,
  });

  if (isLoading) return <div className="p-6 text-gray-500">Loading stats…</div>;
  if (!stats) return null;

  const tierData = Object.entries(stats.rules_by_tier ?? {}).map(([tier, count]) => ({
    name: tier,
    value: count,
  }));

  return (
    <div className="p-6 overflow-auto">
      <h1 className="text-xl font-bold text-gray-100 mb-6">Stats Dashboard</h1>

      {/* KPI cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
        <KpiCard label="Total Rules" value={stats.total_rules} />
        <KpiCard label="Episodes Processed" value={stats.total_episodes} />
        <KpiCard
          label="Pending Conflicts"
          value={stats.pending_conflicts}
          highlight={stats.pending_conflicts > 0}
        />
        <KpiCard
          label="Compiled Tokens"
          value={stats.compiled_prompt_tokens}
        />
      </div>

      {/* Tier doughnut */}
      <div className="bg-gray-800 rounded-xl p-4 mb-6 w-full max-w-sm">
        <h2 className="text-sm font-semibold text-gray-300 mb-3">
          Rules by Tier
        </h2>
        {tierData.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie
                data={tierData}
                cx="50%"
                cy="50%"
                innerRadius={55}
                outerRadius={80}
                dataKey="value"
                label={({ name, value }) => `${name}: ${value}`}
                labelLine={false}
              >
                {tierData.map((entry) => (
                  <Cell
                    key={entry.name}
                    fill={TIER_COLORS[entry.name] ?? "#6b7280"}
                  />
                ))}
              </Pie>
              <Tooltip
                contentStyle={{ background: "#1f2937", border: "none", color: "#f3f4f6" }}
              />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        ) : (
          <p className="text-gray-500 text-sm italic">No rules yet.</p>
        )}
      </div>

      {/* Compiled prompt version */}
      {stats.compiled_prompt_version && (
        <div className="text-xs text-gray-500">
          Active compiled version: {stats.compiled_prompt_version}
        </div>
      )}
    </div>
  );
}

function KpiCard({
  label,
  value,
  highlight = false,
}: {
  label: string;
  value: number | string;
  highlight?: boolean;
}) {
  return (
    <div
      className={`rounded-xl p-4 border ${
        highlight
          ? "bg-yellow-900/30 border-yellow-700"
          : "bg-gray-800 border-gray-700"
      }`}
    >
      <div className="text-xs text-gray-400 mb-1">{label}</div>
      <div
        className={`text-2xl font-bold ${
          highlight ? "text-yellow-400" : "text-gray-100"
        }`}
      >
        {value}
      </div>
    </div>
  );
}
