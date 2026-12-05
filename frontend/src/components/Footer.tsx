import Link from "next/link";

export function Footer() {
  return (
    <footer className="border-t border-slate-800/70 bg-navy-950/80 py-8 mt-16">
      <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
        <div>
          <p className="text-sm font-semibold text-slate-200">
            Looma — ResearchLens Academic NLP Platform
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Built with SciBERT, T5-small, PyMuPDF, FastAPI, NetworkX, React Flow, and Three.js.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-400">
          <Link href="/workspace" className="hover:text-cyan-300 transition-colors">
            Upload Paper
          </Link>
          <Link href="/graph" className="hover:text-cyan-300 transition-colors">
            Knowledge Graph
          </Link>
          <Link href="/models" className="hover:text-cyan-300 transition-colors">
            Model Transparency
          </Link>
          <Link href="/library" className="hover:text-cyan-300 transition-colors">
            Library
          </Link>
        </div>
      </div>
    </footer>
  );
}
