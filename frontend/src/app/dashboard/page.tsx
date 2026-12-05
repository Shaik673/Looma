"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowUpRight,
  Clock,
  Cpu,
  FileText,
  GitBranch,
  Layers,
  Loader2,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import { loomaApi } from "@/lib/api";

const CHART_COLORS = ["#22D3EE", "#818CF8", "#A78BFA", "#34D399", "#FBBF24", "#FB7185"];

const TOOLTIP_CONTENT_STYLE = {
  backgroundColor: "#0c1426",
  borderColor: "#334155",
  borderRadius: "10px",
  color: "#f8fafc",
  fontSize: "12px",
};
const TOOLTIP_ITEM_STYLE = { color: "#f8fafc" };
const TOOLTIP_LABEL_STYLE = { color: "#22d3ee", fontWeight: 600 };

function DashboardContent() {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [timeframe, setTimeframe] = useState<"daily" | "weekly" | "monthly">("daily");

  const loadAnalytics = useCallback(async (isManual = false) => {
    if (isManual) setRefreshing(true);
    try {
      const res = await loomaApi.getDashboardAnalytics();
      setData(res);
    } catch {
      // ignore transient errors
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
    const interval = setInterval(() => loadAnalytics(false), 6000);
    return () => clearInterval(interval);
  }, [loadAnalytics]);

  if (loading) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-24 flex justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
      </div>
    );
  }

  const kpis = data?.kpis || {};
  const timelineSeries = data?.timelines?.[timeframe] || [];

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-medium text-emerald-300 mb-2">
            <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
            Live Real-Time Telemetry • Auto-Sync 6s
          </div>
          <h1 className="text-3xl font-bold text-white">Research Activity Dashboard</h1>
          <p className="text-sm text-slate-400 mt-1">
            Welcome back, <span className="text-cyan-300 font-medium">{data?.user?.full_name}</span>. Your personal paper metrics, domains, and latency trends.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => loadAnalytics(true)}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-navy-900/70 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin text-cyan-300" : ""}`} />
            Refresh
          </button>
          <Link
            href="/workspace"
            className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2 text-xs font-semibold text-slate-950 shadow-glow-cyan"
          >
            Analyze Paper
            <ArrowUpRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        {[
          { label: "Your Papers", val: kpis.total_papers ?? 0, icon: FileText, accent: "text-cyan-300" },
          { label: "Completed Runs", val: kpis.completed_papers ?? 0, icon: Sparkles, accent: "text-emerald-300" },
          { label: "Active Jobs", val: kpis.active_jobs ?? 0, icon: Activity, accent: "text-amber-300" },
          { label: "Entities Extracted", val: kpis.total_entities ?? 0, icon: Layers, accent: "text-violet-300" },
          { label: "Graph Relations", val: kpis.total_relations ?? 0, icon: GitBranch, accent: "text-indigo-300" },
        ].map((card, i) => {
          const Icon = card.icon;
          return (
            <motion.div
              key={card.label}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.05 }}
              className="glass-panel-glow rounded-2xl p-5 space-y-2"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-400">{card.label}</span>
                <Icon className={`h-4 w-4 ${card.accent}`} />
              </div>
              <p className="text-2xl font-bold font-mono text-white">{card.val}</p>
            </motion.div>
          );
        })}
      </div>

      {/* Main Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-white">Research Progress Timeline</h2>
              <p className="text-[11px] text-slate-400">Hover points for exact paper counts</p>
            </div>
            <div className="flex items-center gap-1 rounded-xl border border-slate-800 bg-navy-950/70 p-1">
              {(["daily", "weekly", "monthly"] as const).map((tf) => (
                <button
                  key={tf}
                  type="button"
                  onClick={() => setTimeframe(tf)}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-medium capitalize transition-colors ${
                    timeframe === tf
                      ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/30"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {tf}
                </button>
              ))}
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timelineSeries}>
                <defs>
                  <linearGradient id="gradPapers" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#22D3EE" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#22D3EE" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="gradCompleted" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#818CF8" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#818CF8" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="label" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <Tooltip
                  contentStyle={TOOLTIP_CONTENT_STYLE}
                  itemStyle={TOOLTIP_ITEM_STYLE}
                  labelStyle={TOOLTIP_LABEL_STYLE}
                />
                <Area type="monotone" dataKey="papers" name="Uploaded Papers" stroke="#22D3EE" fill="url(#gradPapers)" strokeWidth={2} />
                <Area type="monotone" dataKey="completed" name="Completed Analyses" stroke="#818CF8" fill="url(#gradCompleted)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white">Entity Type Distribution</h2>
          {(data?.entity_distribution?.length ?? 0) > 0 ? (
            <div className="h-64 flex items-center">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={data.entity_distribution}
                    dataKey="count"
                    nameKey="type"
                    innerRadius={52}
                    outerRadius={88}
                    paddingAngle={3}
                  >
                    {data.entity_distribution.map((_: unknown, idx: number) => (
                      <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-center text-xs text-slate-400 px-4">
              No entity data yet. Analyze your first research paper in Workspace to see your entity breakdown.
            </div>
          )}
        </div>
      </div>

      {/* Second Row: Domain Distribution, Latency & Live Paper History */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white">Research Domains</h2>
          {(data?.domain_distribution?.length ?? 0) > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.domain_distribution} layout="vertical" margin={{ left: 10, right: 16 }}>
                  <XAxis type="number" allowDecimals={false} hide />
                  <YAxis type="category" dataKey="domain" width={120} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                    cursor={{ fill: "rgba(34,211,238,0.08)" }}
                  />
                  <Bar dataKey="count" name="Papers" fill="#22D3EE" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-56 flex items-center justify-center text-center text-xs text-slate-400">
              No domains classified yet for your account.
            </div>
          )}
        </div>

        <div className="lg:col-span-4 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Cpu className="h-4 w-4 text-violet-300" />
            Avg Model Latency (ms)
          </h2>
          {(data?.latency_by_model?.length ?? 0) > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.latency_by_model}>
                  <XAxis dataKey="task" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <YAxis tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                    cursor={{ fill: "rgba(167,139,250,0.08)" }}
                  />
                  <Bar dataKey="avg_ms" name="Avg Latency (ms)" fill="#A78BFA" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-56 flex items-center justify-center text-center text-xs text-slate-400">
              No inference runs recorded yet for your account.
            </div>
          )}
        </div>

        <div className="lg:col-span-4 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Clock className="h-4 w-4 text-cyan-300" />
            Live Analyzed Paper History
          </h2>
          <div className="space-y-2.5 max-h-56 overflow-y-auto pr-1">
            {(data?.recent_activity || []).length === 0 ? (
              <div className="h-44 flex flex-col items-center justify-center text-center text-xs text-slate-400 gap-2">
                <p>No research papers analyzed yet.</p>
                <Link href="/workspace" className="text-cyan-300 hover:underline font-medium">
                  Upload or paste a paper →
                </Link>
              </div>
            ) : (
              data.recent_activity.map((ev: any) => (
                <Link
                  key={ev.id}
                  href={`/papers/${ev.paper_id}`}
                  className="block rounded-xl border border-slate-800 bg-navy-950/60 hover:border-cyan-400/40 p-3 text-xs space-y-0.5 transition-colors"
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="font-medium text-slate-100 line-clamp-1">{ev.title}</p>
                    <span className="text-[10px] font-mono text-cyan-300 shrink-0">{ev.domain}</span>
                  </div>
                  <p className="text-[11px] text-slate-400 line-clamp-1">{ev.detail}</p>
                </Link>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default function DashboardPage() {
  return (
    <ProtectedRoute>
      <DashboardContent />
    </ProtectedRoute>
  );
}
