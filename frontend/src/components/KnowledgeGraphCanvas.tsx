"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Download, ExternalLink, FileJson, Info, X } from "lucide-react";
import type { GraphEdgeData, GraphNodeData, KnowledgeGraphResponse } from "@/types/api";
import { cn, formatPct, NODE_TYPE_COLORS } from "@/lib/utils";

type ScientificFlowNodeData = {
  raw: GraphNodeData;
  highlighted: boolean;
  dimmed: boolean;
};

function ScientificNode({ data }: NodeProps<Node<ScientificFlowNodeData>>) {
  const { raw, highlighted, dimmed } = data;
  const theme = NODE_TYPE_COLORS[raw.node_type] || NODE_TYPE_COLORS.Concept;
  const isPaper = raw.node_type === "Paper";
  const domainBadge = isPaper ? (raw.metadata?.domain as string | undefined) : undefined;

  return (
    <div
      title={`${raw.node_type}: ${raw.label}`}
      className={cn(
        "rounded-xl border px-3 py-2 backdrop-blur-md transition-all shadow-lg",
        isPaper ? "w-[260px]" : "w-[195px]",
        theme.bg,
        theme.border,
        highlighted && "ring-2 ring-cyan-300 scale-[1.03] shadow-glow-cyan",
        dimmed && "opacity-25"
      )}
    >
      <Handle type="target" position={Position.Top} className="!bg-cyan-400 !w-2 !h-2" />
      <div className="flex items-center justify-between gap-1.5 text-[10px] font-mono uppercase tracking-wider">
        <span className={cn("truncate", theme.text)}>{raw.node_type}</span>
        <div className="flex items-center gap-1 shrink-0">
          {raw.mention_count > 1 && (
            <span className="rounded bg-white/10 px-1.5 py-0.5 text-[9px] text-slate-200">
              ×{raw.mention_count}
            </span>
          )}
          {raw.paper_ids.length > 1 && (
            <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-[9px] text-cyan-200">
              {raw.paper_ids.length}p
            </span>
          )}
        </div>
      </div>
      <p className={cn("mt-1 text-xs font-semibold text-white leading-snug", !isPaper && "line-clamp-2")}>
        {raw.label}
      </p>
      {domainBadge && (
        <p className="mt-1.5 inline-block rounded-md border border-indigo-400/30 bg-indigo-500/15 px-1.5 py-0.5 text-[10px] text-indigo-200">
          {domainBadge}
        </p>
      )}
      <Handle type="source" position={Position.Bottom} className="!bg-violet-400 !w-2 !h-2" />
    </div>
  );
}

const nodeTypes = { scientific: ScientificNode };

function computeCollisionFreeLayout(
  rawNodes: GraphNodeData[],
  rawEdges: GraphEdgeData[]
): Record<string, { x: number; y: number }> {
  const positions: Record<string, { x: number; y: number }> = {};
  if (rawNodes.length === 0) return positions;

  const papers = rawNodes.filter((n) => n.node_type === "Paper");
  const others = rawNodes.filter((n) => n.node_type !== "Paper");

  // 1. Place Paper nodes centrally with generous spacing
  papers.forEach((p, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(1, papers.length);
    const r = papers.length > 1 ? 320 : 0;
    positions[p.id] = { x: 600 + r * Math.cos(angle), y: 420 + r * Math.sin(angle) };
  });

  // 2. Group entity nodes by type in clean radial bands
  const sectorOrder = ["Author", "Method", "Task", "Dataset", "Metric", "Concept"];
  const byType: Record<string, GraphNodeData[]> = {};
  others.forEach((n) => {
    const t = n.node_type;
    if (!byType[t]) byType[t] = [];
    byType[t].push(n);
  });

  sectorOrder.forEach((secType, sIdx) => {
    const bucket = byType[secType] || [];
    const sectorAngleStart = (2 * Math.PI * sIdx) / sectorOrder.length;
    const sectorSpan = (2 * Math.PI) / sectorOrder.length;

    bucket.forEach((n, idx) => {
      const ring = Math.floor(idx / 6);
      const posInRing = idx % 6;
      const denom = Math.min(6, bucket.length - ring * 6);
      const frac = (posInRing + 0.5) / Math.max(1, denom);
      const angle = sectorAngleStart + frac * sectorSpan * 0.88;
      const radius = 340 + ring * 185;
      positions[n.id] = {
        x: 600 + radius * Math.cos(angle) * 1.35,
        y: 420 + radius * Math.sin(angle) * 1.05,
      };
    });
  });

  // Handle any unexpected node types
  others.forEach((n, idx) => {
    if (!positions[n.id]) {
      const angle = (2 * Math.PI * idx) / Math.max(1, others.length);
      positions[n.id] = { x: 600 + 520 * Math.cos(angle), y: 420 + 420 * Math.sin(angle) };
    }
  });

  // 3. Deterministic bounding-box repulsion pass to eliminate node card overlap
  const MIN_DX = 230;
  const MIN_DY = 108;
  const ids = rawNodes.map((n) => n.id);
  for (let iter = 0; iter < 45; iter++) {
    let moved = false;
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        const a = positions[ids[i]];
        const b = positions[ids[j]];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const overlapX = MIN_DX - Math.abs(dx);
        const overlapY = MIN_DY - Math.abs(dy);
        if (overlapX > 0 && overlapY > 0) {
          moved = true;
          if (overlapX < overlapY) {
            const push = (dx >= 0 ? 1 : -1) * (overlapX * 0.52);
            a.x -= push;
            b.x += push;
          } else {
            const push = (dy >= 0 ? 1 : -1) * (overlapY * 0.52);
            a.y -= push;
            b.y += push;
          }
        }
      }
    }
    if (!moved) break;
  }

  void rawEdges;
  return positions;
}

export function KnowledgeGraphCanvas({ graph }: { graph: KnowledgeGraphResponse }) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [selectedNode, setSelectedNode] = useState<GraphNodeData | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdgeData | null>(null);

  // Keep inspector synced when filters change
  useEffect(() => {
    if (selectedNode && !graph.nodes.some((n) => n.id === selectedNode.id)) {
      setSelectedNode(null);
    }
    if (selectedEdge && !graph.edges.some((e) => e.id === selectedEdge.id)) {
      setSelectedEdge(null);
    }
  }, [graph.nodes, graph.edges, selectedNode, selectedEdge]);

  const neighborIds = useMemo(() => {
    if (!selectedNode) return null;
    const set = new Set<string>([selectedNode.id]);
    graph.edges.forEach((e) => {
      if (e.source === selectedNode.id) set.add(e.target);
      if (e.target === selectedNode.id) set.add(e.source);
    });
    return set;
  }, [selectedNode, graph.edges]);

  const initialPositions = useMemo(
    () => computeCollisionFreeLayout(graph.nodes, graph.edges),
    [graph.nodes, graph.edges]
  );

  const flowNodes: Node<ScientificFlowNodeData>[] = useMemo(() => {
    return graph.nodes.map((n) => ({
      id: n.id,
      type: "scientific",
      position: initialPositions[n.id] || { x: 200, y: 200 },
      data: {
        raw: n,
        highlighted: selectedNode?.id === n.id,
        dimmed: neighborIds !== null && !neighborIds.has(n.id),
      },
    }));
  }, [graph.nodes, initialPositions, selectedNode, neighborIds]);

  const denseGraph = graph.edges.length > 18;

  const flowEdges: Edge[] = useMemo(() => {
    return graph.edges.map((e) => {
      const isConnected =
        selectedEdge?.id === e.id ||
        (selectedNode && (e.source === selectedNode.id || e.target === selectedNode.id));
      const isSemanticRel = !["discusses", "proposes", "authored"].includes(e.relation_type);
      const showLabel = isConnected || !denseGraph || isSemanticRel;
      return {
        id: e.id,
        source: e.source,
        target: e.target,
        label: showLabel ? e.relation_type.replace(/_/g, " ") : undefined,
        animated: Boolean(isConnected),
        style: {
          stroke: isConnected ? "#22D3EE" : isSemanticRel ? "#8B5CF6" : "#334155",
          strokeWidth: isConnected ? 2.5 : isSemanticRel ? 1.8 : 1.1,
          opacity: selectedNode && !isConnected ? 0.14 : isSemanticRel ? 0.92 : 0.65,
        },
        labelStyle: {
          fill: isConnected ? "#67E8F9" : "#cbd5e1",
          fontSize: 10,
          fontWeight: 600,
        },
        labelBgPadding: [6, 3] as [number, number],
        labelBgBorderRadius: 6,
        labelBgStyle: { fill: "#070c1a", fillOpacity: 0.9, stroke: "#1e293b", strokeWidth: 1 },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: isConnected ? "#22D3EE" : isSemanticRel ? "#8B5CF6" : "#475569",
        },
        data: { raw: e },
      };
    });
  }, [graph.edges, selectedNode, selectedEdge, denseGraph]);

  const [nodes, setNodes, onNodesChange] = useNodesState(flowNodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState(flowEdges);

  useEffect(() => {
    setNodes(flowNodes);
    setEdges(flowEdges);
  }, [flowNodes, flowEdges, setNodes, setEdges]);

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(graph, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `looma_graph_${graph.scope}_${graph.paper_id || "global"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportSvgSnapshot = () => {
    const xs = nodes.map((n) => n.position.x);
    const ys = nodes.map((n) => n.position.y);
    const minX = Math.min(...xs, 0) - 80;
    const minY = Math.min(...ys, 0) - 80;
    const maxX = Math.max(...xs, 800) + 260;
    const maxY = Math.max(...ys, 600) + 140;
    const posMap = new Map(nodes.map((n) => [n.id, n.position]));

    const edgeSvg = graph.edges
      .map((e) => {
        const s = posMap.get(e.source);
        const t = posMap.get(e.target);
        if (!s || !t) return "";
        return `<line x1="${s.x + 95}" y1="${s.y + 28}" x2="${t.x + 95}" y2="${t.y + 28}" stroke="#475569" stroke-width="1.4" />`;
      })
      .join("\n");

    const nodeSvg = nodes
      .map((n) => {
        const color = NODE_TYPE_COLORS[n.data.raw.node_type]?.hex || "#38BDF8";
        const safeLabel = n.data.raw.label.replace(/[<>&"]/g, "");
        return `<g transform="translate(${n.position.x}, ${n.position.y})">
          <rect width="195" height="56" rx="10" fill="#0c1426" stroke="${color}" stroke-width="1.5" />
          <text x="10" y="18" fill="${color}" font-size="10" font-family="monospace">${n.data.raw.node_type}</text>
          <text x="10" y="38" fill="#f8fafc" font-size="12" font-family="sans-serif">${safeLabel.slice(0, 25)}</text>
        </g>`;
      })
      .join("\n");

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${minX} ${minY} ${maxX - minX} ${maxY - minY}" style="background:#050812">
      ${edgeSvg}
      ${nodeSvg}
    </svg>`;
    const blob = new Blob([svg], { type: "image/svg+xml" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `looma_graph_${graph.scope}.svg`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4 pt-1">
      {/* Clean top action strip separated from React Flow canvas with comfortable padding */}
      <div className="glass-panel rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-5 text-xs text-slate-300">
          <span>
            Nodes: <strong className="text-white font-semibold">{graph.node_count}</strong>
          </span>
          <span>
            Edges: <strong className="text-white font-semibold">{graph.edge_count}</strong>
          </span>
          <span>
            Papers: <strong className="text-cyan-300 font-semibold">{graph.papers.length}</strong>
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={exportJson}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950/90 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400/50 transition-colors"
          >
            <FileJson className="h-3.5 w-3.5 text-cyan-300" />
            Export JSON
          </button>
          <button
            type="button"
            onClick={exportSvgSnapshot}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950/90 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-violet-400/50 transition-colors"
          >
            <Download className="h-3.5 w-3.5 text-violet-300" />
            Export SVG
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div
          ref={containerRef}
          className="lg:col-span-8 relative h-[600px] rounded-2xl border border-slate-800 bg-navy-950/90 overflow-hidden"
        >
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            nodeTypes={nodeTypes}
            fitView
            fitViewOptions={{ padding: 0.28 }}
            minZoom={0.2}
            maxZoom={2}
            onNodeClick={(_, node) => {
              setSelectedEdge(null);
              setSelectedNode(node.data.raw);
            }}
            onEdgeClick={(_, edge) => {
              setSelectedNode(null);
              const rawEdge = (edge.data as { raw?: GraphEdgeData })?.raw || null;
              setSelectedEdge(rawEdge);
            }}
            onPaneClick={() => {
              setSelectedNode(null);
              setSelectedEdge(null);
            }}
          >
            <Background color="#1e293b" gap={28} />
            <Controls className="!bg-navy-900 !border-slate-700 !text-slate-200" />
            <MiniMap
              nodeColor={(n) => {
                const t = (n.data as ScientificFlowNodeData)?.raw?.node_type;
                return NODE_TYPE_COLORS[t]?.hex || "#38BDF8";
              }}
              maskColor="rgba(5, 8, 18, 0.78)"
              className="!bg-navy-950 !border !border-slate-800"
            />
          </ReactFlow>
        </div>

        {/* Side Evidence & Provenance Inspector */}
        <div className="lg:col-span-4 glass-panel rounded-2xl p-5 space-y-4 h-[600px] overflow-y-auto">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Info className="h-4 w-4 text-cyan-300" />
              Node & Edge Evidence Inspector
            </h3>
            {(selectedNode || selectedEdge) && (
              <button
                type="button"
                onClick={() => {
                  setSelectedNode(null);
                  setSelectedEdge(null);
                }}
                className="text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          {selectedNode ? (
            <div className="space-y-4 text-xs">
              <div>
                <span className="font-mono uppercase text-[11px] text-cyan-300">
                  {selectedNode.node_type}
                </span>
                <h4 className="text-lg font-bold text-white mt-0.5">{selectedNode.label}</h4>
                <p className="text-slate-400 mt-1">
                  Mentions: <strong className="text-slate-200">{selectedNode.mention_count}</strong> •
                  Confidence:{" "}
                  <strong className="text-cyan-300 font-mono">
                    {formatPct(selectedNode.confidence)}
                  </strong>
                </p>
              </div>

              <div className="space-y-1.5">
                <p className="font-semibold text-slate-300">Paper Provenance</p>
                <div className="space-y-1.5">
                  {selectedNode.paper_ids.map((pid, idx) => (
                    <Link
                      key={pid}
                      href={`/papers/${pid}`}
                      className="flex items-center justify-between rounded-lg border border-slate-800 bg-navy-950/70 p-2.5 hover:border-cyan-400/40 text-slate-200"
                    >
                      <span className="line-clamp-1">{selectedNode.paper_titles[idx] || pid}</span>
                      <ExternalLink className="h-3.5 w-3.5 text-cyan-300 shrink-0 ml-2" />
                    </Link>
                  ))}
                </div>
              </div>

              {selectedNode.source_sentences.length > 0 && (
                <div className="space-y-1.5">
                  <p className="font-semibold text-slate-300">Supporting Source Sentences</p>
                  {selectedNode.source_sentences.map((sent, i) => (
                    <p
                      key={i}
                      className="rounded-lg border border-slate-800 bg-navy-950/60 p-2.5 text-slate-300 leading-relaxed"
                    >
                      “{sent}”
                    </p>
                  ))}
                </div>
              )}
            </div>
          ) : selectedEdge ? (
            <div className="space-y-4 text-xs">
              <div>
                <span className="font-mono uppercase text-[11px] text-violet-300">
                  Relationship Evidence
                </span>
                <h4 className="text-base font-bold text-white mt-1">
                  {selectedEdge.relation_type.replace(/_/g, " ")}
                </h4>
                <p className="text-slate-400 mt-1">
                  Confidence:{" "}
                  <strong className="text-cyan-300 font-mono">
                    {formatPct(selectedEdge.confidence)}
                  </strong>{" "}
                  • Page {selectedEdge.page_number ?? 1}
                </p>
              </div>

              <div className="rounded-xl border border-violet-500/30 bg-violet-500/10 p-3.5 space-y-1.5">
                <p className="font-semibold text-violet-200">Source Sentence</p>
                <p className="text-slate-100 leading-relaxed">“{selectedEdge.source_sentence}”</p>
              </div>

              <div>
                <p className="font-semibold text-slate-300 mb-1.5">Originating Paper</p>
                <Link
                  href={`/papers/${selectedEdge.paper_id}`}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-navy-950/70 p-2.5 hover:border-cyan-400/40 text-slate-200"
                >
                  <span className="line-clamp-1">{selectedEdge.paper_title}</span>
                  <ExternalLink className="h-3.5 w-3.5 text-cyan-300 shrink-0 ml-2" />
                </Link>
              </div>
            </div>
          ) : (
            <div className="space-y-4 text-xs text-slate-400">
              <p>
                Click any <strong className="text-slate-200">node</strong> to highlight its connected
                scientific neighborhood and inspect originating papers, or click any{" "}
                <strong className="text-slate-200">edge</strong> to read the exact source sentence
                supporting that relationship.
              </p>
              <div className="space-y-2 pt-2 border-t border-slate-800">
                <p className="font-semibold text-slate-300">Entity Color Legend</p>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(NODE_TYPE_COLORS).map(([label, style]) => (
                    <span
                      key={label}
                      className={cn("rounded-full border px-2.5 py-0.5 text-[11px]", style.bg, style.border, style.text)}
                    >
                      {label}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
