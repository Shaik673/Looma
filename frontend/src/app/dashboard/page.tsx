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

function DashboardContent() {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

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
            Welcome back, <span className="text-cyan-300 font-medium">{data?.user?.full_name}</span>. Track live NLP runs, domain trends, and graph growth.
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
          { label: "Total Papers", val: kpis.total_papers ?? 0, icon: FileText, accent: "text-cyan-300" },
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
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">7-Day Research Activity Timeline</h2>
            <span className="text-xs text-slate-400">Papers & Pipeline Events</span>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data?.activity_timeline || []}>
                <defs>
                  <linearGradient id="gradEvents" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#22D3EE" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#22D3EE" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="gradPapers" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#818CF8" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#818CF8" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Area type="monotone" dataKey="events" name="Activity Events" stroke="#22D3EE" fill="url(#gradEvents)" strokeWidth={2} />
                <Area type="monotone" dataKey="papers" name="Papers Uploaded" stroke="#818CF8" fill="url(#gradPapers)" strokeWidth={2} />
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
                  <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-xs text-slate-400">
              Analyze a paper in Workspace to populate entity charts.
            </div>
          )}
        </div>
      </div>

      {/* Second Row: Domain Distribution, Latency & Live Feed */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white">Research Domains</h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data?.domain_distribution || []} layout="vertical" margin={{ left: 10 }}>
                <XAxis type="number" allowDecimals={false} hide />
                <YAxis type="category" dataKey="domain" width={120} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Bar dataKey="count" fill="#22D3EE" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-4 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Cpu className="h-4 w-4 text-violet-300" />
              Avg Model Latency (ms)
            </h2>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data?.latency_by_model || []}>
                <XAxis dataKey="task" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Bar dataKey="avg_ms" name="Avg Latency (ms)" fill="#A78BFA" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-4 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Clock className="h-4 w-4 text-cyan-300" />
            Live Activity Feed
          </h2>
          <div className="space-y-2.5 max-h-56 overflow-y-auto pr-1">
            {(data?.recent_activity || []).length === 0 ? (
              <p className="text-xs text-slate-400">No recent activity recorded yet.</p>
            ) : (
              data.recent_activity.map((ev: any) => (
                <div
                  key={ev.id}
                  className="rounded-xl border border-slate-800 bg-navy-950/60 p-3 text-xs space-y-0.5"
                >
                  <p className="font-medium text-slate-100 line-clamp-1">{ev.title}</p>
                  <p className="text-[11px] text-slate-400 line-clamp-1">{ev.detail}</p>
                </div>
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
