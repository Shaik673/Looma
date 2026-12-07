"use client";

import { useEffect, useState } from "react";
import { BarChart3, Cpu, Database, Info, Loader2 } from "lucide-react";
import { loomaApi } from "@/lib/api";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import type { EvaluationDashboardResponse, ModelMetricsItem, ModelStatusItem } from "@/types/api";
import { ModelStatusBadge } from "@/components/StatusBadge";

function fmtMetric(val: number | null | undefined, isPct = true): string {
  if (val === null || val === undefined) return "Unavailable";
  if (isPct && val <= 1) return `${(val * 100).toFixed(2)}%`;
  return String(val);
}

function ModelsEvaluationContent() {
  const [statuses, setStatuses] = useState<ModelStatusItem[]>([]);
  const [metrics, setMetrics] = useState<ModelMetricsItem[]>([]);
  const [evalDash, setEvalDash] = useState<EvaluationDashboardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      loomaApi.getModelsStatus(),
      loomaApi.getModelsMetrics(),
      loomaApi.getEvaluationDashboard().catch(() => null),
    ])
      .then(([st, met, dash]) => {
        setStatuses(st);
        setMetrics(met);
        setEvalDash(dash);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load model status."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-20 flex justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      <div>
        <h1 className="text-3xl font-bold text-white flex items-center gap-2.5">
          <BarChart3 className="h-7 w-7 text-cyan-300" />
          Model Registry & Real Evaluation Metrics
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Transparent checkpoint availability, dataset provenance, hardware configuration, and verified test evaluation metrics.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Registry Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {statuses.map((st) => {
          const met = metrics.find((m) => m.model_key === st.model_key);
          const metricEntries = Object.entries(met?.metrics || {});
          return (
            <div key={st.model_key} className="glass-panel-glow rounded-2xl p-6 space-y-4 flex flex-col justify-between">
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <h2 className="text-lg font-bold text-white">{st.display_name}</h2>
                  <ModelStatusBadge status={st.status} />
                </div>

                <div className="space-y-1.5 text-xs text-slate-300">
                  <p className="flex items-center gap-2">
                    <Cpu className="h-3.5 w-3.5 text-cyan-300 shrink-0" />
                    <span className="font-mono">{st.base_checkpoint}</span>
                  </p>
                  <p className="flex items-center gap-2">
                    <Database className="h-3.5 w-3.5 text-violet-300 shrink-0" />
                    <span>{st.dataset_name}</span>
                  </p>
                  <p className="text-slate-400">
                    Active Device: <strong className="text-slate-200 uppercase">{st.active_device}</strong> • Version:{" "}
                    <span className="font-mono">{st.version}</span>
                  </p>
                </div>

                <div className="rounded-xl border border-slate-800 bg-navy-950/70 p-3 text-xs text-slate-300">
                  <p className="flex items-start gap-2">
                    <Info className="h-4 w-4 text-cyan-300 shrink-0 mt-0.5" />
                    <span>{st.status_note}</span>
                  </p>
                </div>
              </div>

              <div className="pt-4 border-t border-slate-800 space-y-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-200">Evaluation Metrics</span>
                  <span className="font-mono text-slate-400">
                    {met?.num_samples ? `${met.num_samples} ${met.split_name} samples` : "Not yet evaluated"}
                  </span>
                </div>

                {metricEntries.length > 0 ? (
                  <div className="grid grid-cols-2 gap-2">
                    {metricEntries.map(([k, v]) => (
                      <div key={k} className="rounded-xl border border-slate-800 bg-navy-950/60 p-2.5">
                        <p className="text-[10px] uppercase tracking-wider text-slate-400">
                          {k.replace(/_/g, " ")}
                        </p>
                        <p className="text-base font-bold font-mono text-cyan-300 mt-0.5">
                          {typeof v === "number" && v <= 1 ? `${(v * 100).toFixed(2)}%` : String(v)}
                        </p>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-slate-400 italic">{met?.note}</p>
                )}

                {st.training_config && (
                  <details className="text-xs text-slate-400">
                    <summary className="cursor-pointer hover:text-cyan-300">
                      Training Configuration
                    </summary>
                    <pre className="mt-2 rounded-lg bg-midnight p-2.5 overflow-x-auto text-[11px] font-mono text-slate-300">
                      {JSON.stringify(st.training_config, null, 2)}
                    </pre>
                  </details>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Scientific Pipeline Evaluation Dashboard */}
      {evalDash && (
        <div className="glass-panel rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white">
                Pipeline Quality, Calibration & Reasoning Evaluation
              </h2>
              <p className="text-xs text-slate-400">
                Measured from held-out validation/test splits and analyzed documents in local storage (unmeasured metrics remain marked Unavailable).
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Analyzed Summaries: {evalDash.sample_counts.analyzed_summaries ?? 0} • Entities: {evalDash.sample_counts.extracted_entities ?? 0} • Relations: {evalDash.sample_counts.extracted_relations ?? 0}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {/* Classification Calibration */}
            <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                Classification & Calibration
              </h3>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between"><span className="text-slate-400">Accuracy</span><span className="font-mono text-white">{fmtMetric(evalDash.classification.metrics?.accuracy)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Macro F1</span><span className="font-mono text-white">{fmtMetric(evalDash.classification.metrics?.macro_f1)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Temperature (T)</span><span className="font-mono text-cyan-300">{fmtMetric(evalDash.classification.calibration?.temperature, false)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Calibrated ECE</span><span className="font-mono text-emerald-300">{fmtMetric(evalDash.classification.calibration?.calibrated_ece, false)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Uncalibrated ECE</span><span className="font-mono text-slate-400">{fmtMetric(evalDash.classification.calibration?.uncalibrated_ece, false)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Calibrated Brier</span><span className="font-mono text-emerald-300">{fmtMetric(evalDash.classification.calibration?.calibrated_brier_score, false)}</span></div>
              </div>
            </div>

            {/* Summarization Quality */}
            <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-violet-300">
                Summarization & Grounding
              </h3>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between"><span className="text-slate-400">ROUGE-1 / ROUGE-L</span><span className="font-mono text-white">{fmtMetric(evalDash.summarization.metrics?.rouge1)} / {fmtMetric(evalDash.summarization.metrics?.rougeL)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Empty Output Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.summarization.runtime_quality?.empty_output_rate)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Degenerate Output Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.summarization.runtime_quality?.degenerate_output_rate)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Repetition Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.summarization.runtime_quality?.repetition_rate)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Grounding Coverage</span><span className="font-mono text-emerald-300">{fmtMetric(evalDash.summarization.runtime_quality?.grounding_coverage)}</span></div>
              </div>
            </div>

            {/* Entity & Relation Quality */}
            <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                Entity & Relation Extraction
              </h3>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between"><span className="text-slate-400">NER F1</span><span className="font-mono text-white">{fmtMetric(evalDash.entity_relation.metrics?.ner_f1)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Relation F1</span><span className="font-mono text-white">{fmtMetric(evalDash.entity_relation.metrics?.relation_f1)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">OtherSciTerm Noise Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.entity_relation.runtime_quality?.other_scientific_term_noise_rate)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Invalid Relation Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.entity_relation.runtime_quality?.invalid_relation_rate)}</span></div>
              </div>
            </div>

            {/* Scientific Reasoning */}
            <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-4 space-y-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                Scientific Reasoning
              </h3>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between"><span className="text-slate-400">Motivation vs Limitation Prec.</span><span className="font-mono text-emerald-300">{fmtMetric(evalDash.scientific_reasoning?.motivation_vs_limitation_precision)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Contribution Success Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.scientific_reasoning?.contribution_extraction_success_rate)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Unsupported Claim Rate</span><span className="font-mono text-white">{fmtMetric(evalDash.scientific_reasoning?.unsupported_claim_rate)}</span></div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Confusion Matrix if Classification has been evaluated */}
      {metrics.map((m) =>
        m.confusion_matrix ? (
          <div key={m.model_key} className="glass-panel rounded-2xl p-6 space-y-4">
            <h2 className="text-lg font-bold text-white">
              {m.display_name} — Confusion Matrix ({m.split_name} split)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-400 border-b border-slate-800">
                      True \ Pred
                    </th>
                    {m.confusion_matrix.labels.map((lbl) => (
                      <th key={lbl} className="p-2 text-center text-slate-300 border-b border-slate-800">
                        {lbl.slice(0, 12)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {m.confusion_matrix.matrix.map((row, rIdx) => (
                    <tr key={rIdx} className="border-b border-slate-800/50">
                      <td className="p-2 font-medium text-slate-300">
                        {m.confusion_matrix!.labels[rIdx]}
                      </td>
                      {row.map((val, cIdx) => (
                        <td
                          key={cIdx}
                          className={`p-2 text-center font-mono ${
                            rIdx === cIdx && val > 0
                              ? "bg-cyan-500/20 text-cyan-200 font-bold"
                              : val > 0
                              ? "text-amber-300"
                              : "text-slate-600"
                          }`}
                        >
                          {val}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null
      )}
    </div>
  );
}

export default function ModelsEvaluationPage() {
  return (
    <ProtectedRoute>
      <ModelsEvaluationContent />
    </ProtectedRoute>
  );
}
