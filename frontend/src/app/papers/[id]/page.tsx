"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  CheckCircle2,
  FileDown,
  FileText,
  GitBranch,
  Layers,
  Loader2,
  Network,
  Sparkles,
  Tag,
} from "lucide-react";
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { loomaApi } from "@/lib/api";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import type {
  ClassificationResult,
  EntitiesRelationsResponse,
  PaperDetail,
  SummaryResult,
} from "@/types/api";
import { cn, formatPct, NODE_TYPE_COLORS } from "@/lib/utils";
import { ModelStatusBadge, PaperStatusBadge } from "@/components/StatusBadge";

function PaperAnalysisContent() {
  const params = useParams<{ id: string }>();
  const paperId = params.id;

  const [paper, setPaper] = useState<PaperDetail | null>(null);
  const [classification, setClassification] = useState<ClassificationResult | null>(null);
  const [entitiesData, setEntitiesData] = useState<EntitiesRelationsResponse | null>(null);
  const [summary, setSummary] = useState<SummaryResult | null>(null);
  const [entityFilter, setEntityFilter] = useState<string>("ALL");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState(false);
  const [editedTitle, setEditedTitle] = useState("");
  const [savingTitle, setSavingTitle] = useState(false);

  useEffect(() => {
    let active = true;
    async function loadAll() {
      setLoading(true);
      setError(null);
      try {
        const p = await loomaApi.getPaper(paperId);
        if (!active) return;
        setPaper(p);

        const [clsRes, entRes, sumRes] = await Promise.allSettled([
          loomaApi.getClassification(paperId),
          loomaApi.getEntities(paperId),
          loomaApi.getSummary(paperId),
        ]);
        if (!active) return;
        if (clsRes.status === "fulfilled") setClassification(clsRes.value);
        if (entRes.status === "fulfilled") setEntitiesData(entRes.value);
        if (sumRes.status === "fulfilled") setSummary(sumRes.value);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load paper.");
      } finally {
        if (active) setLoading(false);
      }
    }
    loadAll();
    return () => {
      active = false;
    };
  }, [paperId]);

  const entityTypes = useMemo(() => {
    if (!entitiesData) return [];
    return Array.from(new Set(entitiesData.entities.map((e) => e.entity_type)));
  }, [entitiesData]);

  const filteredEntities = useMemo(() => {
    if (!entitiesData) return [];
    if (entityFilter === "ALL") return entitiesData.entities;
    return entitiesData.entities.filter((e) => e.entity_type === entityFilter);
  }, [entitiesData, entityFilter]);

  const distributionChart = useMemo(() => {
    if (!classification) return [];
    return Object.entries(classification.probability_distribution)
      .map(([name, prob]) => ({
        name: name.length > 18 ? `${name.slice(0, 17)}…` : name,
        fullName: name,
        probability: Number((prob * 100).toFixed(1)),
      }))
      .sort((a, b) => b.probability - a.probability)
      .slice(0, 6);
  }, [classification]);

  if (loading) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-20 flex flex-col items-center justify-center gap-3 text-slate-300">
        <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
        <p className="text-sm">Loading paper analysis dashboard...</p>
      </div>
    );
  }

  if (error || !paper) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16">
        <div className="glass-panel rounded-2xl p-8 text-center space-y-4">
          <AlertTriangle className="mx-auto h-10 w-10 text-rose-400" />
          <h1 className="text-xl font-bold text-white">Unable to Load Paper Analysis</h1>
          <p className="text-sm text-slate-400">{error || "Paper not found."}</p>
          <Link
            href="/library"
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2 text-sm font-semibold text-slate-950"
          >
            <ArrowLeft className="h-4 w-4" />
            Back to Paper Library
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      {/* Header */}
      <div className="glass-panel-glow rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Link
            href="/library"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-cyan-300"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Paper Library
          </Link>
          <div className="flex flex-wrap items-center gap-2">
            <PaperStatusBadge status={paper.status} />
            {paper.status === "completed" && (
              <button
                type="button"
                onClick={() => loomaApi.downloadPaperPdfReport(paper.id, paper.title)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-400/40 bg-emerald-500/15 px-3.5 py-2 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25"
              >
                <FileDown className="h-3.5 w-3.5" />
                Download PDF Report
              </button>
            )}
            <Link
              href={`/graph?paperId=${paper.id}`}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:brightness-110"
            >
              <Network className="h-3.5 w-3.5" />
              Explore Knowledge Graph
            </Link>
          </div>
        </div>

        <div className="flex flex-wrap items-start justify-between gap-3">
          {editingTitle ? (
            <div className="flex-1 flex items-center gap-2">
              <input
                type="text"
                value={editedTitle}
                onChange={(e) => setEditedTitle(e.target.value)}
                className="flex-1 rounded-xl border border-cyan-500/40 bg-midnight px-3 py-2 text-lg font-bold text-white focus:outline-none"
              />
              <button
                type="button"
                disabled={savingTitle || editedTitle.trim().length < 3}
                onClick={async () => {
                  setSavingTitle(true);
                  try {
                    await loomaApi.updatePaperTitle(paper.id, editedTitle.trim());
                    const refreshed = await loomaApi.getPaper(paper.id);
                    setPaper(refreshed);
                    setEditingTitle(false);
                  } finally {
                    setSavingTitle(false);
                  }
                }}
                className="rounded-xl bg-cyan-400 px-3.5 py-2 text-xs font-semibold text-slate-950"
              >
                {savingTitle ? "Saving..." : "Save"}
              </button>
              <button
                type="button"
                onClick={() => setEditingTitle(false)}
                className="rounded-xl border border-slate-700 px-3 py-2 text-xs text-slate-300"
              >
                Cancel
              </button>
            </div>
          ) : (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                {(() => {
                  const src = String(paper.metadata?.raw_metadata?.title_source || "extracted");
                  const label =
                    src === "ai_generated"
                      ? "AI Generated"
                      : src === "user_edited"
                      ? "User Edited"
                      : "Extracted";
                  return (
                    <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 text-[10px] font-medium text-cyan-200">
                      Title: {label}
                    </span>
                  );
                })()}
                <button
                  type="button"
                  onClick={() => {
                    setEditedTitle(paper.metadata?.title || paper.title);
                    setEditingTitle(true);
                  }}
                  className="text-xs text-cyan-300 hover:underline"
                >
                  Edit Title
                </button>
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold text-white leading-snug">
                {paper.metadata?.title || paper.title}
              </h1>
            </div>
          )}
        </div>

        <div className="flex flex-wrap gap-x-6 gap-y-2 text-xs text-slate-300">
          <span>
            <strong className="text-slate-400">Authors:</strong>{" "}
            {paper.metadata?.authors?.length
              ? paper.metadata.authors.join(", ")
              : "Not extracted"}
          </span>
          <span>
            <strong className="text-slate-400">Year:</strong>{" "}
            {paper.metadata?.publication_year || "—"}
          </span>
          <span>
            <strong className="text-slate-400">DOI:</strong>{" "}
            {paper.metadata?.doi || "—"}
          </span>
          {Boolean(paper.metadata?.raw_metadata?.venue) && (
            <span>
              <strong className="text-slate-400">Venue:</strong>{" "}
              {String(paper.metadata?.raw_metadata?.venue)}
            </span>
          )}
          <span>
            <strong className="text-slate-400">Pages:</strong> {paper.page_count} •{" "}
            <strong className="text-slate-400">Sections:</strong> {paper.sections.length}
          </span>
        </div>

        {Array.isArray(paper.metadata?.raw_metadata?.keywords) &&
          (paper.metadata?.raw_metadata?.keywords as string[]).length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <strong className="text-slate-400">Keywords:</strong>
              {(paper.metadata?.raw_metadata?.keywords as string[]).map((kw) => (
                <span key={kw} className="rounded-full border border-slate-700 bg-navy-950/70 px-2.5 py-0.5 text-[11px] text-slate-300">
                  {kw}
                </span>
              ))}
            </div>
          )}

        {Array.isArray(paper.metadata?.raw_metadata?.warnings) &&
          (paper.metadata?.raw_metadata?.warnings as string[]).length > 0 && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200 space-y-1">
              {(paper.metadata?.raw_metadata?.warnings as string[]).map((w, idx) => (
                <p key={idx}>{w}</p>
              ))}
            </div>
          )}
      </div>

      {/* Model 1: Classification & Model 3: Short TL;DR */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Tag className="h-4 w-4 text-cyan-300" />
              Model 1: Research Domain
            </h2>
            {classification && <ModelStatusBadge status={classification.model_status} />}
          </div>

          {classification ? (
            <>
              <div className="rounded-xl border border-cyan-400/30 bg-cyan-500/10 p-4 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs text-cyan-200 uppercase tracking-wider">Predicted Category</p>
                  {classification.calibrated && (
                    <span className="rounded-full border border-emerald-500/30 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-mono text-emerald-200">
                      Calibrated (T={classification.temperature?.toFixed(2)})
                    </span>
                  )}
                </div>
                <div className="mt-1 flex items-baseline justify-between">
                  <span className="text-xl font-bold text-white">
                    {classification.predicted_label}
                  </span>
                  <span className="font-mono text-lg font-semibold text-cyan-300">
                    {formatPct(classification.confidence)}
                  </span>
                </div>
                {classification.multi_label_domains && classification.multi_label_domains.length > 1 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {classification.multi_label_domains.map((dom) => (
                      <span
                        key={dom}
                        className="rounded-full border border-cyan-500/30 bg-midnight px-2 py-0.5 text-[10px] text-cyan-200"
                      >
                        {dom}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {(classification.low_confidence || classification.confidence < 0.4) && (
                <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200 flex items-start gap-2">
                  <AlertTriangle className="h-4 w-4 text-amber-300 shrink-0 mt-0.5" />
                  <span>
                    {classification.uncertainty_message ||
                      "Low Classification Confidence — Multiple research domains may be relevant."}
                  </span>
                </div>
              )}

              <div className="space-y-2">
                <p className="text-xs font-medium text-slate-400">Top 3 Predictions</p>
                {classification.top_predictions.map((item) => (
                  <div key={item.label} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-200">{item.label}</span>
                      <span className="font-mono text-slate-300">{formatPct(item.confidence)}</span>
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-cyan-400 to-indigo-400"
                        style={{ width: `${Math.min(100, item.confidence * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="h-44 pt-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={distributionChart} layout="vertical" margin={{ left: 10, right: 15 }}>
                    <XAxis type="number" domain={[0, 100]} hide />
                    <YAxis type="category" dataKey="name" width={115} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12, color: "#f8fafc", borderRadius: 10 }}
                      itemStyle={{ color: "#f8fafc" }}
                      labelStyle={{ color: "#22d3ee", fontWeight: 600 }}
                      cursor={{ fill: "rgba(34,211,238,0.08)" }}
                      formatter={(val: number) => [`${val}%`, "Probability"]}
                    />
                    <Bar dataKey="probability" fill="#22D3EE" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <p className="text-[11px] text-slate-400 border-t border-slate-800 pt-3">
                {classification.disclaimer}
              </p>
            </>
          ) : (
            <p className="text-sm text-slate-400">Classification output not available yet.</p>
          )}
        </div>

        {/* Model 3: Summarization */}
        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-violet-300" />
              Model 3: Structured Scientific Summary
            </h2>
            {summary && <ModelStatusBadge status={summary.model_status} />}
          </div>

          {summary ? (
            <div className="space-y-4">
              <div className="rounded-xl border border-violet-400/25 bg-violet-500/10 p-4 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-violet-200 uppercase tracking-wider">
                    Short Summary (TL;DR)
                  </span>
                  <span className="text-[11px] rounded-full bg-violet-500/20 px-2 py-0.5 text-violet-200 border border-violet-400/30">
                    {summary.short_summary_provenance || "Paraphrased from Source"}
                  </span>
                </div>
                <p className="text-sm text-slate-100 leading-relaxed">{summary.short_summary}</p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-navy-950/70 p-4 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-cyan-300 uppercase tracking-wider">
                    Detailed Section-Synthesized Summary
                  </span>
                  <span className="text-[10px] rounded-full border border-slate-700 px-2 py-0.5 text-slate-300">
                    {summary.detailed_summary_provenance || "Paraphrased from Source"}
                  </span>
                </div>
                <p className="text-sm text-slate-200 leading-relaxed">{summary.detailed_summary}</p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="rounded-xl border border-slate-800 bg-navy-950/50 p-4 space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300 flex items-center gap-1.5">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Key Contributions
                  </h3>
                  {summary.key_contributions.length > 0 ? (
                    <ul className="space-y-2 text-xs text-slate-300">
                      {summary.key_contributions.map((c, idx) => (
                        <li key={idx} className="border-l-2 border-emerald-500/40 pl-2.5 space-y-0.5">
                          <p>{c.text}</p>
                          <span className="text-[10px] font-mono text-slate-400">
                            {c.provenance}
                            {c.source_section ? ` • ${c.source_section}` : ""}
                            {c.page_number ? ` (p.${c.page_number})` : ""}
                            {c.evidence_confidence ? ` • ${Math.round(c.evidence_confidence * 100)}%` : ""}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-xs text-slate-400 italic">
                      No explicit contributions detected in the provided excerpt.
                    </p>
                  )}
                </div>

                <div className="rounded-xl border border-slate-800 bg-navy-950/50 p-4 space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Supported Limitations
                  </h3>
                  {summary.limitations.length > 0 ? (
                    <ul className="space-y-2 text-xs text-slate-300">
                      {summary.limitations.map((l, idx) => (
                        <li key={idx} className="border-l-2 border-amber-500/40 pl-2.5 space-y-0.5">
                          <p>{l.text}</p>
                          <span className="text-[10px] font-mono text-slate-400">
                            {l.provenance} • {l.source_section || "Body"}
                            {l.page_number ? ` (p.${l.page_number})` : ""}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-xs text-slate-400 italic">
                      No explicit limitations identified in the provided text.
                    </p>
                  )}
                </div>
              </div>

              {([
                { title: "Research Problem", items: summary.research_problem || [], color: "text-cyan-300 border-cyan-500/40" },
                { title: "Proposed Methodology", items: summary.proposed_methodology || [], color: "text-indigo-300 border-indigo-500/40" },
                { title: "Major Findings", items: summary.major_findings || [], color: "text-emerald-300 border-emerald-500/40" },
                { title: "Future Research Directions", items: summary.future_directions || [], color: "text-violet-300 border-violet-500/40" },
              ]).some((g) => g.items.length > 0) && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {[
                    { title: "Research Problem", items: summary.research_problem || [], color: "text-cyan-300 border-cyan-500/40" },
                    { title: "Proposed Methodology", items: summary.proposed_methodology || [], color: "text-indigo-300 border-indigo-500/40" },
                    { title: "Major Findings", items: summary.major_findings || [], color: "text-emerald-300 border-emerald-500/40" },
                    { title: "Future Research Directions", items: summary.future_directions || [], color: "text-violet-300 border-violet-500/40" },
                  ]
                    .filter((g) => g.items.length > 0)
                    .map((group) => (
                      <div key={group.title} className="rounded-xl border border-slate-800 bg-navy-950/40 p-3.5 space-y-1.5">
                        <h4 className={cn("text-[11px] font-semibold uppercase tracking-wider", group.color.split(" ")[0])}>
                          {group.title}
                        </h4>
                        <ul className="space-y-1.5 text-xs text-slate-300">
                          {group.items.map((it, i) => (
                            <li key={i} className={cn("border-l-2 pl-2 space-y-0.5", group.color.split(" ")[1])}>
                              <p>{it.text}</p>
                              <span className="text-[10px] font-mono text-slate-400">
                                {it.provenance}{it.source_section ? ` • ${it.source_section}` : ""}
                              </span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    ))}
                </div>
              )}

              <p className="text-[11px] text-slate-400">{summary.provenance_notice}</p>
            </div>
          ) : (
            <p className="text-sm text-slate-400">Summary not available yet.</p>
          )}
        </div>
      </div>

      {/* Model 2: Scientific Entities & Relations */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-6 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Layers className="h-4 w-4 text-cyan-300" />
              Model 2: Extracted Scientific Entities ({entitiesData?.entity_count ?? 0})
            </h2>
            {entitiesData && <ModelStatusBadge status={entitiesData.model_status} />}
          </div>

          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => setEntityFilter("ALL")}
              className={cn(
                "rounded-full px-3 py-1 text-xs font-medium border transition-colors",
                entityFilter === "ALL"
                  ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                  : "border-slate-700 text-slate-400 hover:text-white"
              )}
            >
              All
            </button>
            {entityTypes.map((et) => (
              <button
                key={et}
                type="button"
                onClick={() => setEntityFilter(et)}
                className={cn(
                  "rounded-full px-3 py-1 text-xs font-medium border transition-colors",
                  entityFilter === et
                    ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                    : "border-slate-700 text-slate-400 hover:text-white"
                )}
              >
                {et}
              </button>
            ))}
          </div>

          <div className="max-h-96 overflow-y-auto space-y-2 pr-1">
            {filteredEntities.length === 0 ? (
              <p className="text-xs text-slate-400 py-4">
                No entities extracted for this filter.
              </p>
            ) : (
              filteredEntities.map((ent) => {
                const badge = NODE_TYPE_COLORS[ent.entity_type] || NODE_TYPE_COLORS.Concept;
                return (
                  <div
                    key={ent.id}
                    className="rounded-xl border border-slate-800 bg-navy-950/60 p-3 space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-white">{ent.entity_text}</span>
                      <div className="flex items-center gap-2">
                        <span className={cn("rounded-full border px-2 py-0.5 text-[11px] font-medium", badge.bg, badge.border, badge.text)}>
                          {ent.entity_type}
                        </span>
                        <span className="font-mono text-xs text-slate-400">
                          {formatPct(ent.confidence)}
                        </span>
                      </div>
                    </div>
                    <p className="text-xs text-slate-400 line-clamp-2">“{ent.source_sentence}”</p>
                    <p className="text-[10px] font-mono text-slate-500">
                      Page {ent.page_number ?? 1} • Char offsets [{ent.start_char ?? "?"}, {ent.end_char ?? "?"}]
                    </p>
                  </div>
                );
              })
            )}
          </div>
        </div>

        <div className="lg:col-span-6 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-violet-300" />
            Extracted Scientific Relations ({entitiesData?.relation_count ?? 0})
          </h2>

          <div className="max-h-[430px] overflow-y-auto space-y-2.5 pr-1">
            {!entitiesData || entitiesData.relations.length === 0 ? (
              <p className="text-xs text-slate-400 py-4">
                No cross-entity relations above confidence threshold were detected. Note: fine-tuning Model 2 on SciERC improves relation recall.
              </p>
            ) : (
              entitiesData.relations.map((rel) => (
                <div
                  key={rel.id}
                  className="rounded-xl border border-slate-800 bg-navy-950/70 p-3.5 space-y-2"
                >
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-semibold text-cyan-200">{rel.subject_text}</span>
                    <span className="rounded-md bg-violet-500/20 border border-violet-400/35 px-2 py-0.5 font-mono text-[11px] text-violet-200">
                      {rel.relation_type}
                    </span>
                    <span className="font-semibold text-emerald-200">{rel.object_text}</span>
                    <span className="ml-auto font-mono text-slate-400">
                      {formatPct(rel.confidence)}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400">
                    Evidence (p.{rel.page_number ?? 1}): “{rel.source_sentence}”
                  </p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Extracted Sections Viewer */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <h2 className="text-base font-semibold text-white flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-cyan-300" />
          Detected Document Sections ({paper.sections.length})
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {paper.sections.map((sec) => (
            <div key={sec.id} className="rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-white flex items-center gap-1.5">
                  <FileText className="h-3.5 w-3.5 text-cyan-300" />
                  {sec.section_name}
                </span>
                <span className="font-mono text-slate-400">
                  {sec.section_type} • p.{sec.start_page ?? 1}
                </span>
              </div>
              <p className="text-xs text-slate-400 line-clamp-4 leading-relaxed">{sec.content}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default function PaperAnalysisPage() {
  return (
    <ProtectedRoute>
      <PaperAnalysisContent />
    </ProtectedRoute>
  );
}
