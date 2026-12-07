"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  FileDown,
  FileText,
  Loader2,
  Network,
  Play,
  StopCircle,
  UploadCloud,
} from "lucide-react";
import { loomaApi } from "@/lib/api";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import type { ClassificationResult, PaperDetail, SummaryResult } from "@/types/api";
import { cn, formatBytes } from "@/lib/utils";
import { PaperStatusBadge } from "@/components/StatusBadge";

const PIPELINE_STAGES = [
  { key: "extracting", label: "PDF / Text Extraction & Section Detection" },
  { key: "classifying", label: "Model 1: SciBERT Domain Classification" },
  { key: "extracting_entities", label: "Model 2: SciBERT NER & Relation Extraction" },
  { key: "summarizing", label: "Model 3: T5-Small Section Summarization" },
  { key: "building_graph", label: "Knowledge Graph Construction" },
];

function WorkspaceContent() {
  const [mode, setMode] = useState<"file" | "text">("file");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [titleInput, setTitleInput] = useState("");
  const [rawText, setRawText] = useState("");

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activePaperId, setActivePaperId] = useState<string | null>(null);
  const [paperDetail, setPaperDetail] = useState<PaperDetail | null>(null);
  const [editingTitle, setEditingTitle] = useState(false);
  const [editedTitle, setEditedTitle] = useState("");
  const [savingTitle, setSavingTitle] = useState(false);
  const [reportSummary, setReportSummary] = useState<SummaryResult | null>(null);
  const [reportCls, setReportCls] = useState<ClassificationResult | null>(null);
  const [downloadingPdf, setDownloadingPdf] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const textWordCount = rawText.trim() ? rawText.trim().split(/\s+/).length : 0;

  const handleFilePick = (file?: File | null) => {
    setErrorMsg(null);
    if (!file) return;
    const ext = file.name.toLowerCase();
    if (!ext.endsWith(".pdf") && !ext.endsWith(".txt")) {
      setErrorMsg("Only PDF (.pdf) and plain text (.txt) files are supported.");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setErrorMsg("File exceeds 25 MB upload limit.");
      return;
    }
    setSelectedFile(file);
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    handleFilePick(e.dataTransfer.files?.[0]);
  }, []);

  const startUploadAndAnalysis = async () => {
    setErrorMsg(null);
    setSubmitting(true);
    try {
      let uploadRes;
      if (mode === "file") {
        if (!selectedFile) {
          throw new Error("Please select a PDF or TXT research paper first.");
        }
        uploadRes = await loomaApi.uploadFile(selectedFile, titleInput);
      } else {
        if (rawText.trim().length < 50) {
          throw new Error("Please paste at least 50 characters of scientific text.");
        }
        uploadRes = await loomaApi.uploadText(rawText, titleInput);
      }

      setActivePaperId(uploadRes.paper_id);
      await loomaApi.analyzePaper(uploadRes.paper_id);
      const initial = await loomaApi.getPaper(uploadRes.paper_id);
      setPaperDetail(initial);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  useEffect(() => {
    if (!activePaperId) return;
    const terminal = new Set(["completed", "failed", "cancelled"]);
    if (paperDetail && terminal.has(paperDetail.status)) return;

    const timer = setInterval(async () => {
      try {
        const updated = await loomaApi.getPaper(activePaperId);
        setPaperDetail(updated);
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [activePaperId, paperDetail]);

  useEffect(() => {
    if (!paperDetail || paperDetail.status !== "completed") {
      setReportSummary(null);
      setReportCls(null);
      return;
    }
    Promise.allSettled([
      loomaApi.getSummary(paperDetail.id),
      loomaApi.getClassification(paperDetail.id),
    ]).then(([sRes, cRes]) => {
      if (sRes.status === "fulfilled") setReportSummary(sRes.value);
      if (cRes.status === "fulfilled") setReportCls(cRes.value);
    });
  }, [paperDetail]);

  const handleCancel = async () => {
    if (!activePaperId) return;
    try {
      await loomaApi.cancelAnalysis(activePaperId);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to cancel.");
    }
  };

  const isProcessing =
    paperDetail !== null &&
    !["completed", "failed", "cancelled", "uploaded"].includes(paperDetail.status);

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 lg:px-8 space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white">Research Analysis Workspace</h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload a scientific PDF/TXT or paste paper text to run all three NLP pipelines and generate a Knowledge Graph.
          </p>
        </div>
        <Link
          href="/library"
          className="text-sm font-medium text-cyan-300 hover:underline"
        >
          Open Paper Library →
        </Link>
      </div>

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left: Upload / Text Input */}
        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-5">
          <div className="flex items-center gap-2 rounded-xl bg-navy-950/80 p-1 border border-slate-800">
            <button
              type="button"
              onClick={() => {
                setMode("file");
                setErrorMsg(null);
              }}
              className={cn(
                "flex-1 rounded-lg py-2 text-sm font-medium transition-all",
                mode === "file"
                  ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/30"
                  : "text-slate-400 hover:text-slate-200"
              )}
            >
              Upload PDF / TXT
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("text");
                setErrorMsg(null);
              }}
              className={cn(
                "flex-1 rounded-lg py-2 text-sm font-medium transition-all",
                mode === "text"
                  ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/30"
                  : "text-slate-400 hover:text-slate-200"
              )}
            >
              Paste Scientific Text
            </button>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Paper Title (optional — auto-detected from document if left blank)
            </label>
            <input
              type="text"
              value={titleInput}
              onChange={(e) => setTitleInput(e.target.value)}
              placeholder="e.g., SciBERT: A Pretrained Language Model for Scientific Text"
              className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3.5 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          {mode === "file" ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={cn(
                "cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition-all",
                dragActive
                  ? "border-cyan-400 bg-cyan-500/10"
                  : "border-slate-700 hover:border-cyan-400/50 bg-navy-950/50"
              )}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.txt"
                className="hidden"
                onChange={(e) => handleFilePick(e.target.files?.[0])}
              />
              <UploadCloud className="mx-auto h-10 w-10 text-cyan-300 mb-3" />
              {selectedFile ? (
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-white">{selectedFile.name}</p>
                  <p className="text-xs text-cyan-300">{formatBytes(selectedFile.size)} • Ready to analyze</p>
                </div>
              ) : (
                <div className="space-y-1">
                  <p className="text-sm font-medium text-slate-200">
                    Drag & drop a scientific PDF or TXT file here, or click to browse
                  </p>
                  <p className="text-xs text-slate-500">Maximum file size: 25 MB</p>
                </div>
              )}
            </div>
          ) : (
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Scientific Paper Text (Title, Abstract, Sections)
              </label>
              <textarea
                rows={10}
                value={rawText}
                onChange={(e) => setRawText(e.target.value)}
                placeholder="Paste scientific paper abstract and body text here (minimum 50 characters)..."
                className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 p-3.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none font-mono"
              />
              <div className="flex items-center justify-between text-xs mt-1.5">
                <span className="text-slate-400">
                  {textWordCount} words • {rawText.length} characters
                </span>
                {textWordCount > 0 && textWordCount < 150 && (
                  <span className="text-amber-300 font-medium">
                    Warning: Under 150 words — too short for reliable research analysis
                  </span>
                )}
                {textWordCount >= 150 && textWordCount <= 200 && (
                  <span className="text-amber-200">
                    Limited context (150–200 words) — partial analysis
                  </span>
                )}
                {textWordCount > 200 && (
                  <span className="text-emerald-300">
                    Sufficient length (excerpt may not represent full paper)
                  </span>
                )}
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-sm text-rose-200">
              <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}

          <button
            type="button"
            disabled={submitting || isProcessing}
            onClick={startUploadAndAnalysis}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-5 py-3 text-sm font-semibold text-slate-950 shadow-glow-cyan hover:brightness-110 disabled:opacity-50 disabled:cursor-not-allowed transition-all"
          >
            {submitting || isProcessing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                {isProcessing ? "Running NLP Pipelines..." : "Uploading..."}
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Upload & Run Full NLP Analysis
              </>
            )}
          </button>
        </div>

        {/* Right: Live Execution Status & Preview */}
        <div className="lg:col-span-5 glass-panel-glow rounded-2xl p-6 space-y-5 flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-white">Pipeline Execution Status</h2>
              {paperDetail && <PaperStatusBadge status={paperDetail.status} />}
            </div>

            {!paperDetail ? (
              <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-6 text-center space-y-2">
                <FileText className="mx-auto h-8 w-8 text-slate-500" />
                <p className="text-sm text-slate-300">No active job yet</p>
                <p className="text-xs text-slate-500">
                  Submit a PDF or scientific text to track real-time stage execution across the three models.
                </p>
              </div>
            ) : (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="space-y-4"
              >
                <div className="rounded-xl border border-slate-800 bg-navy-950/70 p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs text-slate-400">Active Document</p>
                    {(() => {
                      const src = String(paperDetail.metadata?.raw_metadata?.title_source || "extracted");
                      const label =
                        src === "ai_generated"
                          ? "AI Generated"
                          : src === "user_edited"
                          ? "User Edited"
                          : "Extracted";
                      return (
                        <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium text-cyan-200">
                          Title: {label}
                        </span>
                      );
                    })()}
                  </div>

                  {editingTitle ? (
                    <div className="flex items-center gap-2">
                      <input
                        type="text"
                        value={editedTitle}
                        onChange={(e) => setEditedTitle(e.target.value)}
                        className="flex-1 rounded-lg border border-cyan-500/40 bg-midnight px-2.5 py-1.5 text-xs text-white focus:outline-none"
                      />
                      <button
                        type="button"
                        disabled={savingTitle || editedTitle.trim().length < 3}
                        onClick={async () => {
                          setSavingTitle(true);
                          try {
                            await loomaApi.updatePaperTitle(paperDetail.id, editedTitle.trim());
                            const refreshed = await loomaApi.getPaper(paperDetail.id);
                            setPaperDetail(refreshed);
                            setEditingTitle(false);
                          } finally {
                            setSavingTitle(false);
                          }
                        }}
                        className="rounded-lg bg-cyan-400 px-2.5 py-1.5 text-xs font-semibold text-slate-950"
                      >
                        {savingTitle ? "..." : "Save"}
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingTitle(false)}
                        className="rounded-lg border border-slate-700 px-2 py-1.5 text-xs text-slate-300"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-2">
                      <p className="text-sm font-semibold text-white line-clamp-2">
                        {paperDetail.title}
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          setEditedTitle(paperDetail.title);
                          setEditingTitle(true);
                        }}
                        className="shrink-0 text-[11px] text-cyan-300 hover:underline"
                      >
                        Edit Title
                      </button>
                    </div>
                  )}
                  <p className="text-xs text-cyan-300">{paperDetail.current_stage}</p>
                </div>

                {Array.isArray(paperDetail.metadata?.raw_metadata?.warnings) &&
                  (paperDetail.metadata?.raw_metadata?.warnings as string[]).length > 0 && (
                    <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200 space-y-1">
                      {(paperDetail.metadata?.raw_metadata?.warnings as string[]).map((w, i) => (
                        <p key={i}>{w}</p>
                      ))}
                    </div>
                  )}

                {paperDetail.sections && paperDetail.sections.length > 0 && (
                  <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-3 space-y-1.5">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Detected Document Structure ({paperDetail.sections.length} sections)
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {paperDetail.sections.slice(0, 10).map((sec) => (
                        <span
                          key={sec.id}
                          className="rounded-md border border-slate-700/80 bg-midnight px-2 py-0.5 text-[10px] text-slate-300"
                        >
                          {sec.section_name} <span className="text-cyan-400">({sec.section_type})</span>
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Progress Bar */}
                <div>
                  <div className="flex justify-between text-xs text-slate-400 mb-1">
                    <span>Pipeline Progress</span>
                    <span className="font-mono text-cyan-300">{paperDetail.progress_pct}%</span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-cyan-400 to-violet-500 transition-all duration-500"
                      style={{ width: `${paperDetail.progress_pct}%` }}
                    />
                  </div>
                </div>

                {/* Stage Checklist */}
                <div className="space-y-2">
                  {PIPELINE_STAGES.map((stage, idx) => {
                    const currentIdx = PIPELINE_STAGES.findIndex((s) => s.key === paperDetail.status);
                    const done =
                      paperDetail.status === "completed" ||
                      (currentIdx >= 0 && idx < currentIdx);
                    const active = paperDetail.status === stage.key;
                    return (
                      <div
                        key={stage.key}
                        className={cn(
                          "flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs border",
                          done
                            ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                            : active
                            ? "border-cyan-400/40 bg-cyan-500/10 text-cyan-200"
                            : "border-slate-800/70 bg-navy-950/40 text-slate-500"
                        )}
                      >
                        {done ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
                        ) : active ? (
                          <Loader2 className="h-4 w-4 animate-spin text-cyan-300 shrink-0" />
                        ) : (
                          <span className="h-4 w-4 rounded-full border border-slate-700 shrink-0" />
                        )}
                        <span>{stage.label}</span>
                      </div>
                    );
                  })}
                </div>

                {paperDetail.error_message && (
                  <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
                    {paperDetail.error_message}
                  </div>
                )}
              </motion.div>
            )}
          </div>

          {paperDetail && (
            <div className="pt-4 border-t border-slate-800 flex flex-wrap gap-3">
              {isProcessing && (
                <button
                  type="button"
                  onClick={handleCancel}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-xs font-medium text-rose-200 hover:bg-rose-500/25"
                >
                  <StopCircle className="h-4 w-4" />
                  Cancel Analysis
                </button>
              )}

              {paperDetail.status === "completed" && (
                <>
                  <Link
                    href={`/papers/${paperDetail.id}`}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl bg-cyan-400 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-300"
                  >
                    View Analysis Dashboard
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                  <button
                    type="button"
                    disabled={downloadingPdf}
                    onClick={async () => {
                      setDownloadingPdf(true);
                      try {
                        await loomaApi.downloadPaperPdfReport(paperDetail.id, paperDetail.title);
                      } catch (err) {
                        setErrorMsg(err instanceof Error ? err.message : "Failed to extract PDF report.");
                      } finally {
                        setDownloadingPdf(false);
                      }
                    }}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-emerald-400/40 bg-emerald-500/15 px-4 py-2.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25"
                  >
                    {downloadingPdf ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <FileDown className="h-3.5 w-3.5" />
                    )}
                    Extract PDF Report
                  </button>
                  <Link
                    href={`/graph?paperId=${paperDetail.id}`}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-violet-400/40 bg-violet-500/15 px-4 py-2.5 text-xs font-medium text-violet-200 hover:bg-violet-500/25"
                  >
                    <Network className="h-3.5 w-3.5" />
                    Open Graph
                  </Link>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Extracted Structured PDF Report Preview during/after Analysis */}
      {paperDetail?.status === "completed" && reportSummary && (
        <div className="glass-panel-glow rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
            <div>
              <span className="text-[11px] font-mono uppercase tracking-wider text-emerald-300">
                Structured Intelligence Report Ready
              </span>
              <h2 className="text-xl font-bold text-white mt-0.5">{paperDetail.title}</h2>
            </div>
            <button
              type="button"
              disabled={downloadingPdf}
              onClick={async () => {
                setDownloadingPdf(true);
                try {
                  await loomaApi.downloadPaperPdfReport(paperDetail.id, paperDetail.title);
                } finally {
                  setDownloadingPdf(false);
                }
              }}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-emerald-400 to-cyan-400 px-4 py-2.5 text-xs font-semibold text-slate-950"
            >
              {downloadingPdf ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileDown className="h-4 w-4" />}
              Download Full PDF Report
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-1.5">
              <p className="text-slate-400 uppercase font-semibold text-[10px]">Domain &amp; Calibration</p>
              <p className="text-sm font-bold text-cyan-300">
                {reportCls ? `${reportCls.predicted_label} (${Math.round(reportCls.confidence * 100)}%)` : "—"}
              </p>
              <p className="text-slate-400">
                Entities: <strong className="text-white">{paperDetail.entity_count}</strong> • Relations:{" "}
                <strong className="text-white">{paperDetail.relation_count}</strong> • Sections:{" "}
                <strong className="text-white">{paperDetail.sections.length}</strong>
              </p>
            </div>
            <div className="md:col-span-2 rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-1.5">
              <p className="text-slate-400 uppercase font-semibold text-[10px]">Executive Summary (TL;DR)</p>
              <p className="text-xs text-slate-200 leading-relaxed">{reportSummary.short_summary}</p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="rounded-xl border border-slate-800 bg-navy-950/50 p-4 space-y-2">
              <p className="font-semibold text-emerald-300 uppercase text-[11px]">Key Contributions</p>
              {reportSummary.key_contributions.length > 0 ? (
                <ul className="list-disc pl-4 space-y-1 text-slate-300">
                  {reportSummary.key_contributions.map((c, idx) => (
                    <li key={idx}>{c.text}</li>
                  ))}
                </ul>
              ) : (
                <p className="text-slate-400 italic">No explicit contributions detected in the provided excerpt.</p>
              )}
            </div>
            <div className="rounded-xl border border-slate-800 bg-navy-950/50 p-4 space-y-2">
              <p className="font-semibold text-amber-300 uppercase text-[11px]">Supported Limitations</p>
              {reportSummary.limitations.length > 0 ? (
                <ul className="list-disc pl-4 space-y-1 text-slate-300">
                  {reportSummary.limitations.map((l, idx) => (
                    <li key={idx}>{l.text}</li>
                  ))}
                </ul>
              ) : (
                <p className="text-slate-400 italic">No explicit limitations identified in the provided text.</p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function WorkspacePage() {
  return (
    <ProtectedRoute>
      <WorkspaceContent />
    </ProtectedRoute>
  );
}
