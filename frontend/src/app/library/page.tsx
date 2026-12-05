"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  BookOpen,
  FileDown,
  Loader2,
  Network,
  Plus,
  Search,
  Trash2,
} from "lucide-react";
import { loomaApi } from "@/lib/api";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import { useAuth } from "@/context/AuthContext";
import type { PaperListItem } from "@/types/api";
import { formatBytes, formatPct } from "@/lib/utils";
import { PaperStatusBadge } from "@/components/StatusBadge";

function LibraryContent() {
  const { user } = useAuth();
  const [papers, setPapers] = useState<PaperListItem[]>([]);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const loadPapers = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await loomaApi.listPapers({
        search: search || undefined,
        category: category || undefined,
      });
      setPapers(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load papers.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (user?.id) {
      loadPapers();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [category, user?.id]);

  const handleDelete = async (id: string, title: string) => {
    if (!confirm(`Delete "${title}" and its extracted graph/entities permanently?`)) return;
    try {
      await loomaApi.deletePaper(id);
      setPapers((prev) => prev.filter((p) => p.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete paper.");
    }
  };

  const categories = Array.from(
    new Set(papers.map((p) => p.predicted_category).filter(Boolean) as string[])
  );

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white flex items-center gap-2.5">
            <BookOpen className="h-7 w-7 text-cyan-300" />
            Research Paper Library
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Personal repository for <span className="text-cyan-300 font-medium">{user?.full_name}</span> ({papers.length} paper{papers.length === 1 ? "" : "s"}).
          </p>
        </div>

        <Link
          href="/workspace"
          className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2.5 text-xs font-semibold text-slate-950 shadow-glow-cyan"
        >
          <Plus className="h-4 w-4" />
          Analyze New Paper
        </Link>
      </div>

      {/* Search & Category Filters */}
      <div className="glass-panel rounded-2xl p-4 flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && loadPapers()}
            placeholder="Search paper titles (press Enter)..."
            className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 pl-9 pr-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>
        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
        >
          <option value="">All Predicted Domains</option>
          {categories.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={loadPapers}
          className="rounded-xl border border-slate-700 bg-navy-900 px-4 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/50"
        >
          Search
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="py-16 flex justify-center">
          <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
        </div>
      ) : papers.length === 0 ? (
        <div className="glass-panel rounded-2xl p-12 text-center space-y-3">
          <BookOpen className="mx-auto h-10 w-10 text-slate-500" />
          <h2 className="text-lg font-semibold text-white">No Papers Found</h2>
          <p className="text-sm text-slate-400">
            Upload a scientific PDF or paste paper text in the Workspace to get started.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4">
          {papers.map((p) => (
            <div
              key={p.id}
              className="glass-panel rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 hover:border-cyan-400/35 transition-colors"
            >
              <div className="space-y-1.5 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <PaperStatusBadge status={p.status} />
                  {p.predicted_category && (
                    <span className="rounded-full border border-cyan-400/30 bg-cyan-500/10 px-2.5 py-0.5 text-xs text-cyan-200">
                      {p.predicted_category} ({formatPct(p.classification_confidence)})
                    </span>
                  )}
                  <span className="text-xs text-slate-500 font-mono">
                    {p.filename} • {formatBytes(p.file_size_bytes)} • {p.page_count}p
                  </span>
                </div>

                <h3 className="text-base font-semibold text-white">{p.title}</h3>
                <p className="text-xs text-slate-400">
                  Entities: <strong className="text-slate-200">{p.entity_count}</strong> •
                  Relations: <strong className="text-slate-200">{p.relation_count}</strong> • Stage:{" "}
                  <span className="text-slate-300">{p.current_stage}</span>
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Link
                  href={`/papers/${p.id}`}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-400/15 border border-cyan-400/35 px-3.5 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-400/25"
                >
                  Analysis
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
                {p.status === "completed" && (
                  <button
                    type="button"
                    disabled={downloadingId === p.id}
                    onClick={async () => {
                      setDownloadingId(p.id);
                      try {
                        await loomaApi.downloadPaperPdfReport(p.id, p.title);
                      } catch (err) {
                        setError(err instanceof Error ? err.message : "Failed to download PDF report.");
                      } finally {
                        setDownloadingId(null);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-400/35 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25"
                  >
                    {downloadingId === p.id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <FileDown className="h-3.5 w-3.5" />
                    )}
                    PDF
                  </button>
                )}
                <Link
                  href={`/graph?paperId=${p.id}`}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-violet-400/35 bg-violet-500/15 px-3.5 py-2 text-xs font-medium text-violet-200 hover:bg-violet-500/25"
                >
                  <Network className="h-3.5 w-3.5" />
                  Graph
                </Link>
                <button
                  type="button"
                  onClick={() => handleDelete(p.id, p.title)}
                  aria-label={`Delete ${p.title}`}
                  className="rounded-xl border border-slate-700 bg-navy-950 p-2 text-slate-400 hover:border-rose-500/50 hover:text-rose-300"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function LibraryPage() {
  return (
    <ProtectedRoute>
      <LibraryContent />
    </ProtectedRoute>
  );
}
