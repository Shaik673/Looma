"use client";

import Link from "next/link";
import { useAuth } from "@/context/AuthContext";

export function Footer() {
  const { user } = useAuth();

  return (
    <footer className="border-t border-slate-800/70 bg-navy-950/90 py-12 mt-16">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-8 sm:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-3 lg:col-span-2">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400/20 to-violet-500/25 border border-cyan-400/35">
                <span className="h-2.5 w-2.5 rounded-full bg-cyan-300" />
              </div>
              <span className="text-base font-bold text-white">Looma</span>
            </div>
            <p className="text-xs text-slate-400 max-w-md leading-relaxed">
              Evidence-grounded scientific literature intelligence platform. Built with SciBERT,
              T5 / FLAN-T5 / LED, PyMuPDF, FastAPI, NetworkX, React Flow, and Three.js.
            </p>
            <p className="text-[11px] text-slate-500">
              © {new Date().getFullYear()} Looma Scientific Intelligence. MIT License.
            </p>
          </div>

          <div className="space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Platform
            </h3>
            <ul className="space-y-2 text-xs text-slate-400">
              {user ? (
                <>
                  <li><Link href="/dashboard" className="hover:text-cyan-300 transition-colors">Live Dashboard</Link></li>
                  <li><Link href="/workspace" className="hover:text-cyan-300 transition-colors">Research Workspace</Link></li>
                  <li><Link href="/graph" className="hover:text-cyan-300 transition-colors">Knowledge Graph Explorer</Link></li>
                  <li><Link href="/library" className="hover:text-cyan-300 transition-colors">Paper Library</Link></li>
                  <li><Link href="/models" className="hover:text-cyan-300 transition-colors">Model Evaluation</Link></li>
                </>
              ) : (
                <>
                  <li><Link href="/" className="hover:text-cyan-300 transition-colors">Overview</Link></li>
                  <li><Link href="/signup" className="hover:text-cyan-300 transition-colors">Create Account</Link></li>
                  <li><Link href="/login" className="hover:text-cyan-300 transition-colors">Sign In</Link></li>
                  <li><Link href="/forgot-password" className="hover:text-cyan-300 transition-colors">Reset Password</Link></li>
                </>
              )}
            </ul>
          </div>

          <div className="space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Resources &amp; Code
            </h3>
            <ul className="space-y-2 text-xs text-slate-400">
              <li>
                <a
                  href="https://github.com/Shaik673/Looma"
                  target="_blank"
                  rel="noreferrer"
                  className="hover:text-cyan-300 transition-colors"
                >
                  GitHub Repository
                </a>
              </li>
              <li>
                <a
                  href="http://127.0.0.1:8000/docs"
                  target="_blank"
                  rel="noreferrer"
                  className="hover:text-cyan-300 transition-colors"
                >
                  FastAPI OpenAPI Docs
                </a>
              </li>
              {user && (
                <li>
                  <Link href="/profile" className="hover:text-cyan-300 transition-colors">
                    Researcher Profile (24h Session)
                  </Link>
                </li>
              )}
            </ul>
          </div>
        </div>
      </div>
    </footer>
  );
}
