import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { KnowledgeGraphCanvas } from "@/components/KnowledgeGraphCanvas";
import type { KnowledgeGraphResponse } from "@/types/api";

vi.mock("next/link", () => ({
  default: ({ children, href }: { children: React.ReactNode; href: string }) => (
    <a href={href}>{children}</a>
  ),
}));

vi.mock("@xyflow/react", () => ({
  ReactFlow: ({
    nodes,
    onNodeClick,
  }: {
    nodes: Array<{ id: string; data: { raw: unknown } }>;
    onNodeClick?: (e: unknown, n: unknown) => void;
  }) => (
    <div data-testid="react-flow-mock">
      {nodes.map((n) => (
        <button key={n.id} type="button" onClick={() => onNodeClick?.({}, n)}>
          {(n.data.raw as { label: string }).label}
        </button>
      ))}
    </div>
  ),
  Background: () => null,
  Controls: () => null,
  MiniMap: () => null,
  Handle: () => null,
  Position: { Top: "top", Bottom: "bottom" },
  MarkerType: { ArrowClosed: "arrowclosed" },
  useNodesState: (init: unknown) => [init, vi.fn(), vi.fn()],
  useEdgesState: (init: unknown) => [init, vi.fn(), vi.fn()],
}));

describe("KnowledgeGraphCanvas", () => {
  it("renders nodes and displays provenance on node selection", () => {
    const mockGraph: KnowledgeGraphResponse = {
      scope: "paper",
      paper_id: "p1",
      node_count: 2,
      edge_count: 1,
      entity_types: ["Paper", "Method"],
      relation_types: ["proposes"],
      papers: [{ id: "p1", title: "SciBERT Paper" }],
      nodes: [
        {
          id: "paper::p1",
          label: "SciBERT Paper",
          normalized_label: "scibert paper",
          node_type: "Paper",
          confidence: 1,
          paper_ids: ["p1"],
          paper_titles: ["SciBERT Paper"],
          mention_count: 1,
          source_sentences: [],
          page_numbers: [1],
          metadata: {},
        },
        {
          id: "method::scibert",
          label: "SciBERT",
          normalized_label: "scibert",
          node_type: "Method",
          confidence: 0.94,
          paper_ids: ["p1"],
          paper_titles: ["SciBERT Paper"],
          mention_count: 3,
          source_sentences: ["We introduce SciBERT for scientific NLP."],
          page_numbers: [1],
          metadata: {},
        },
      ],
      edges: [
        {
          id: "e1",
          source: "paper::p1",
          target: "method::scibert",
          relation_type: "proposes",
          confidence: 0.94,
          source_sentence: "We introduce SciBERT for scientific NLP.",
          paper_id: "p1",
          paper_title: "SciBERT Paper",
          page_number: 1,
        },
      ],
    };

    render(<KnowledgeGraphCanvas graph={mockGraph} />);
    const scibertBtn = screen.getByRole("button", { name: "SciBERT" });
    fireEvent.click(scibertBtn);

    expect(screen.getByText(/We introduce SciBERT for scientific NLP/i)).toBeInTheDocument();
  });
});
