"use client";

import { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Filter, Globe, Loader2, Network, Search } from "lucide-react";
import { loomaApi } from "@/lib/api";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import type { KnowledgeGraphResponse, PaperListItem } from "@/types/api";
import { KnowledgeGraphCanvas } from "@/components/KnowledgeGraphCanvas";

function GraphExplorerContent() {
  const searchParams = useSearchParams();
  const initialPaperId = searchParams.get("paperId") || "";

  const [scope, setScope] = useState<"paper" | "global">(initialPaperId ? "paper" : "global");
  const [selectedPaperId, setSelectedPaperId] = useState<string>(initialPaperId);
  const [papers, setPapers] = useState<PaperListItem[]>([]);

  const [entityType, setEntityType] = useState("");
  const [relationType, setRelationType] = useState("");
  const [domainFilter, setDomainFilter] = useState("");
  const [minEntityConf, setMinEntityConf] = useState(0);
  const [minRelConf, setMinRelConf] = useState(0);
  const [hideConcepts, setHideConcepts] = useState(false);
  const [searchText, setSearchText] = useState("");

  const [graph, setGraph] = useState<KnowledgeGraphResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loomaApi
      .listPapers({ status: "completed" })
      .then((list) => {
        setPapers(list);
        if (!selectedPaperId && list.length > 0 && scope === "paper") {
          setSelectedPaperId(list[0].id);
        }
      })
      .catch(() => {});
  }, [scope, selectedPaperId]);

  useEffect(() => {
    let active = true;
    async function fetchGraph() {
      setLoading(true);
      setError(null);
      try {
        let res: KnowledgeGraphResponse;
        if (scope === "paper" && selectedPaperId) {
          res = await loomaApi.getPaperGraph(selectedPaperId, {
            entity_type: entityType || undefined,
            relation_type: relationType || undefined,
            search: searchText || undefined,
            min_entity_confidence: minEntityConf > 0 ? minEntityConf : undefined,
            min_relation_confidence: minRelConf > 0 ? minRelConf : undefined,
            hide_concepts: hideConcepts,
            domain: domainFilter || undefined,
          });
        } else {
          res = await loomaApi.getGlobalGraph({
            entity_type: entityType || undefined,
            relation_type: relationType || undefined,
            search: searchText || undefined,
            min_entity_confidence: minEntityConf > 0 ? minEntityConf : undefined,
            min_relation_confidence: minRelConf > 0 ? minRelConf : undefined,
            hide_concepts: hideConcepts,
            domain: domainFilter || undefined,
          });
        }
        if (active) setGraph(res);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load Knowledge Graph.");
      } finally {
        if (active) setLoading(false);
      }
    }
    fetchGraph();
    return () => {
      active = false;
    };
  }, [scope, selectedPaperId, entityType, relationType, searchText, minEntityConf, minRelConf, hideConcepts, domainFilter]);

  return (
    <div className="mx-auto max-w-7xl px-4 pt-8 pb-12 sm:px-6 lg:px-8 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white flex items-center gap-2.5">
            <Network className="h-7 w-7 text-cyan-300" />
            Research Knowledge Graph Explorer
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Interactive evidence-grounded graph constructed from Model 2 entity and relation extractions.
          </p>
        </div>

        <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-navy-900 p-1">
          <button
            type="button"
            onClick={() => setScope("global")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-colors ${
              scope === "global"
                ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/30"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Globe className="h-3.5 w-3.5" />
            Multi-Paper Global
          </button>
          <button
            type="button"
            onClick={() => {
              setScope("paper");
              if (!selectedPaperId && papers.length > 0) setSelectedPaperId(papers[0].id);
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-colors ${
              scope === "paper"
                ? "bg-violet-500/20 text-violet-200 border border-violet-400/30"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Single Paper
          </button>
        </div>
      </div>

      {/* Filters Toolbar */}
      <div className="glass-panel rounded-2xl p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 items-center">
        <div className="relative">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            placeholder="Search entities (1-hop context)..."
            className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 pl-9 pr-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        {scope === "paper" && (
          <select
            value={selectedPaperId}
            onChange={(e) => setSelectedPaperId(e.target.value)}
            className="rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
          >
            <option value="">Select analyzed paper...</option>
            {papers.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title.slice(0, 55)}
              </option>
            ))}
          </select>
        )}

        <div className="flex items-center gap-2">
          <Filter className="h-3.5 w-3.5 text-slate-400 shrink-0" />
          <select
            value={entityType}
            onChange={(e) => setEntityType(e.target.value)}
            className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
          >
            <option value="">All Entity Types</option>
            {(graph?.entity_types || ["Paper", "Method", "Task", "Dataset", "Metric", "Concept", "Author"]).map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </div>

        <select
          value={relationType}
          onChange={(e) => setRelationType(e.target.value)}
          className="rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
        >
          <option value="">All Relation Types</option>
          {(graph?.relation_types || []).map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>

        {(graph?.domains?.length ?? 0) > 0 && (
          <select
            value={domainFilter}
            onChange={(e) => setDomainFilter(e.target.value)}
            className="rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
          >
            <option value="">All Domains</option>
            {(graph?.domains || []).map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        )}

        <div className="flex flex-col gap-1 text-[11px] text-slate-300">
          <div className="flex justify-between">
            <span>Min Entity Conf</span>
            <span className="font-mono text-cyan-300">{Math.round(minEntityConf * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.9}
            step={0.05}
            value={minEntityConf}
            onChange={(e) => setMinEntityConf(Number(e.target.value))}
            className="accent-cyan-400"
          />
        </div>

        <div className="flex flex-col gap-1 text-[11px] text-slate-300">
          <div className="flex justify-between">
            <span>Min Relation Conf</span>
            <span className="font-mono text-violet-300">{Math.round(minRelConf * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.9}
            step={0.05}
            value={minRelConf}
            onChange={(e) => setMinRelConf(Number(e.target.value))}
            className="accent-violet-400"
          />
        </div>

        <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={hideConcepts}
            onChange={(e) => setHideConcepts(e.target.checked)}
            className="rounded border-slate-600 bg-navy-950 text-cyan-400"
          />
          Hide Concept / OtherScientificTerm
        </label>

        <button
          type="button"
          onClick={() => {
            setEntityType("");
            setRelationType("");
            setDomainFilter("");
            setMinEntityConf(0);
            setMinRelConf(0);
            setHideConcepts(false);
            setSearchText("");
          }}
          className="rounded-xl border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:border-cyan-400 hover:text-white transition-colors"
        >
          Reset Filters
        </button>
      </div>

      {loading ? (
        <div className="glass-panel rounded-2xl h-[500px] flex flex-col items-center justify-center gap-3 text-slate-300">
          <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
          <span className="text-sm">Building Knowledge Graph view...</span>
        </div>
      ) : error ? (
        <div className="glass-panel rounded-2xl p-8 text-center text-rose-300 text-sm">{error}</div>
      ) : !graph || graph.node_count === 0 ? (
        <div className="glass-panel rounded-2xl p-12 text-center space-y-3">
          <Network className="mx-auto h-10 w-10 text-slate-500" />
          <h2 className="text-lg font-semibold text-white">No Knowledge Graph Nodes Yet</h2>
          <p className="text-sm text-slate-400 max-w-md mx-auto">
            Upload and analyze at least one research paper in the Workspace to construct an
            evidence-grounded Knowledge Graph.
          </p>
          <Link
            href="/workspace"
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2 text-xs font-semibold text-slate-950"
          >
            Go to Research Workspace
          </Link>
        </div>
      ) : (
        <KnowledgeGraphCanvas graph={graph} />
      )}
    </div>
  );
}

export default function GraphPage() {
  return (
    <ProtectedRoute>
      <Suspense
        fallback={
          <div className="mx-auto max-w-7xl px-4 py-20 text-center text-slate-400 text-sm">
            Loading Knowledge Graph Explorer...
          </div>
        }
      >
        <GraphExplorerContent />
      </Suspense>
    </ProtectedRoute>
  );
}
