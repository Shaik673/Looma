"use client";

import { Suspense, useEffect } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { motion } from "framer-motion";
import {
  ArrowRight,
  BrainCircuit,
  Cpu,
  Database,
  FileSearch,
  GitBranch,
  Layers,
  Lock,
  Network,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useAuth } from "@/context/AuthContext";

const HeroNetwork3D = dynamic(
  () => import("@/components/HeroNetwork3D").then((m) => m.HeroNetwork3D),
  {
    ssr: false,
    loading: () => (
      <div className="h-[360px] sm:h-[430px] w-full rounded-2xl border border-cyan-400/20 bg-navy-950/60 flex items-center justify-center text-sm text-slate-400">
        Initializing 3D Knowledge Lattice...
      </div>
    ),
  }
);

const MODELS = [
  {
    id: "Model 1",
    title: "Domain Classification",
    checkpoint: "allenai/scibert_scivocab_uncased",
    dataset: "arXiv Categories Taxonomy",
    desc: "Predicts primary research domain, confidence scores, top-3 categories, and full probability distribution from title and abstract.",
    metrics: "Accuracy • Macro Precision/Recall/F1 • Confusion Matrix",
    accent: "from-cyan-500/20 to-sky-500/10 border-cyan-400/30",
  },
  {
    id: "Model 2",
    title: "Entity & Relation Extraction",
    checkpoint: "allenai/scibert_scivocab_uncased",
    dataset: "SciERC (UW / AllenAI)",
    desc: "Two-stage SciBERT NER (BIO spans) + Entity-Marker Relation Classifier extracting Methods, Tasks, Metrics, Datasets, and typed relations.",
    metrics: "Entity P/R/F1 (seqeval) • Relation P/R/F1",
    accent: "from-violet-500/20 to-indigo-500/10 border-violet-400/30",
  },
  {
    id: "Model 3",
    title: "Section-Aware Summarization",
    checkpoint: "google-t5/t5-small",
    dataset: "SciTLDR (Apache-2.0)",
    desc: "Token-aware section chunking + abstract-first T5 summarization producing TL;DR, detailed synthesis, contributions, and supported limitations.",
    metrics: "ROUGE-1 • ROUGE-2 • ROUGE-L",
    accent: "from-emerald-500/20 to-teal-500/10 border-emerald-400/30",
  },
];

function AuthGateBanner() {
  const searchParams = useSearchParams();
  const authRequired = searchParams.get("authRequired") === "1";
  if (!authRequired) return null;
  return (
    <motion.div
      initial={{ opacity: 0, y: -10 }}
      animate={{ opacity: 1, y: 0 }}
      className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200 flex items-center justify-between gap-3"
    >
      <span className="flex items-center gap-2">
        <Lock className="h-4 w-4 text-amber-300 shrink-0" />
        Please sign in or create an account to access the Research Dashboard, Workspace, and Knowledge Graph.
      </span>
      <Link href="/login" className="shrink-0 font-semibold text-cyan-300 hover:underline">
        Sign In →
      </Link>
    </motion.div>
  );
}

export default function LandingPage() {
  const { user, loading } = useAuth();
  const router = useRouter();

  // Remove Overview page for authenticated users — redirect straight to Dashboard
  useEffect(() => {
    if (!loading && user) {
      router.replace("/dashboard");
    }
  }, [loading, user, router]);

  if (loading || user) {
    return null;
  }

  return (
    <div className="relative mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8 space-y-24 overflow-hidden">
      {/* Animated Motion 3D Aura Orbs & Floating Lattice Badges */}
      <motion.div
        aria-hidden
        animate={{ x: [0, 35, 0], y: [0, -25, 0], scale: [1, 1.08, 1], opacity: [0.22, 0.38, 0.22] }}
        transition={{ duration: 9, repeat: Infinity, ease: "easeInOut" }}
        className="pointer-events-none absolute -top-24 -left-24 h-80 w-80 rounded-full bg-cyan-500/20 blur-3xl"
      />
      <motion.div
        aria-hidden
        animate={{ x: [0, -30, 0], y: [0, 28, 0], scale: [1, 1.12, 1], opacity: [0.18, 0.35, 0.18] }}
        transition={{ duration: 11, repeat: Infinity, ease: "easeInOut" }}
        className="pointer-events-none absolute top-40 -right-24 h-96 w-96 rounded-full bg-violet-500/20 blur-3xl"
      />
      <motion.div
        aria-hidden
        animate={{ rotate: 360 }}
        transition={{ duration: 28, repeat: Infinity, ease: "linear" }}
        className="pointer-events-none absolute top-20 right-16 hidden lg:block h-72 w-72 rounded-full border border-dashed border-cyan-400/20"
      />
      <motion.div
        aria-hidden
        animate={{ rotate: -360 }}
        transition={{ duration: 36, repeat: Infinity, ease: "linear" }}
        className="pointer-events-none absolute top-12 right-8 hidden lg:block h-88 w-88 rounded-full border border-violet-400/15"
      />

      <Suspense fallback={null}>
        <AuthGateBanner />
      </Suspense>

      {/* Hero Section */}
      <section className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12 pt-4">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45 }}
          className="lg:col-span-6 space-y-6"
        >
          <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3.5 py-1 text-xs font-medium text-cyan-200">
            <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
            ResearchLens — Academic NLP & Knowledge Graph Engine
          </div>

          <h1 className="text-4xl font-bold tracking-tight sm:text-5xl lg:text-6xl leading-[1.08]">
            Turn Unstructured Papers into{" "}
            <span className="gradient-text">Verifiable Research Intelligence</span>
          </h1>

          <p className="text-base sm:text-lg text-slate-300 leading-relaxed max-w-2xl">
            Looma ingests scientific PDFs, extracts structured sections with page-level
            traceability, runs three pretrained & fine-tuned transformer NLP models, and
            constructs an interactive, source-grounded Research Knowledge Graph.
          </p>

          <div className="flex flex-wrap items-center gap-4 pt-2">
            {user ? (
              <>
                <Link
                  href="/dashboard"
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-6 py-3 text-sm font-semibold text-slate-950 shadow-glow-cyan hover:brightness-110 transition-all"
                >
                  Open Live Dashboard
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  href="/workspace"
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-navy-900/70 px-5 py-3 text-sm font-medium text-slate-200 hover:border-cyan-400/50 hover:text-cyan-200 transition-all"
                >
                  <Network className="h-4 w-4 text-cyan-300" />
                  Launch Workspace
                </Link>
              </>
            ) : (
              <>
                <Link
                  href="/signup"
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-6 py-3 text-sm font-semibold text-slate-950 shadow-glow-cyan hover:brightness-110 transition-all"
                >
                  Get Started Free
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  href="/login"
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-navy-900/70 px-5 py-3 text-sm font-medium text-slate-200 hover:border-cyan-400/50 hover:text-cyan-200 transition-all"
                >
                  <Lock className="h-4 w-4 text-cyan-300" />
                  Sign In (Google / GitHub / LinkedIn)
                </Link>
              </>
            )}
          </div>

          <div className="grid grid-cols-3 gap-4 pt-4 border-t border-slate-800/70">
            <div>
              <p className="text-xl font-bold text-white">3 Models</p>
              <p className="text-xs text-slate-400">SciBERT + T5-Small</p>
            </div>
            <div>
              <p className="text-xl font-bold text-cyan-300">100%</p>
              <p className="text-xs text-slate-400">Evidence-Grounded Edges</p>
            </div>
            <div>
              <p className="text-xl font-bold text-violet-300">Multi-Paper</p>
              <p className="text-xs text-slate-400">Cross-Paper Graph Merge</p>
            </div>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, scale: 0.94, rotateY: -6 }}
          animate={{ opacity: 1, scale: 1, rotateY: 0 }}
          transition={{ duration: 0.6, delay: 0.1 }}
          whileHover={{ scale: 1.015 }}
          style={{ perspective: 1200 }}
          className="lg:col-span-6 relative"
        >
          <HeroNetwork3D />
          <motion.div
            animate={{ y: [0, -8, 0] }}
            transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}
            className="hidden sm:flex items-center gap-2 rounded-xl border border-cyan-400/30 bg-midnight/85 backdrop-blur-md px-3.5 py-2 text-xs text-cyan-200 shadow-glow-cyan absolute -bottom-3 left-6"
          >
            <span className="h-2 w-2 rounded-full bg-cyan-400 animate-ping" />
            <span>3D Interactive Knowledge Lattice • SciBERT + T5</span>
          </motion.div>
          <motion.div
            animate={{ y: [0, 8, 0] }}
            transition={{ duration: 5, repeat: Infinity, ease: "easeInOut" }}
            className="hidden sm:flex items-center gap-2 rounded-xl border border-violet-400/30 bg-midnight/85 backdrop-blur-md px-3.5 py-2 text-xs text-violet-200 absolute top-4 right-4"
          >
            <span>Temp-Scaled Calibration • ECE 0.097</span>
          </motion.div>
        </motion.div>
      </section>

      {/* Core Feature Cards */}
      <section className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-white">End-to-End Scientific Pipeline</h2>
            <p className="text-sm text-slate-400 mt-1">
              From raw academic PDF ingestion to interactive multi-paper graph exploration.
            </p>
          </div>
          <Link href="/models" className="text-sm font-medium text-cyan-300 hover:underline">
            View Model Evaluation & Status →
          </Link>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-4">
          {[
            {
              icon: FileSearch,
              title: "PyMuPDF Section Parser",
              desc: "Page-numbered extraction, scanned-PDF detection, header/footer cleanup, DOI/year parsing, and section segmentation.",
            },
            {
              icon: BrainCircuit,
              title: "Three Transformer Pipelines",
              desc: "Independent SciBERT classification, SciERC NER + relation extraction, and section-aware T5 summarization.",
            },
            {
              icon: GitBranch,
              title: "Evidence-Backed Graph",
              desc: "Every node and edge preserves its source sentence, page number, confidence score, and originating paper.",
            },
            {
              icon: ShieldCheck,
              title: "Transparent & Honest AI",
              desc: "Clearly separates model-generated claims from source sentences and distinguishes fine-tuned vs pretrained status.",
            },
          ].map((feat, idx) => {
            const Icon = feat.icon;
            return (
              <motion.div
                key={feat.title}
                initial={{ opacity: 0, y: 18 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.35, delay: idx * 0.08 }}
                whileHover={{ y: -6, rotateX: 3, rotateY: -3, scale: 1.02 }}
                style={{ perspective: 900 }}
                className="glass-panel rounded-2xl p-5 hover:border-cyan-400/40 transition-colors cursor-default"
              >
                <div className="mb-3 inline-flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/10 border border-cyan-400/25 text-cyan-300">
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="text-base font-semibold text-white">{feat.title}</h3>
                <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">{feat.desc}</p>
              </motion.div>
            );
          })}
        </div>
      </section>

      {/* Three-Model Architecture */}
      <section className="space-y-6">
        <div>
          <h2 className="text-2xl font-bold text-white">Three-Model NLP Architecture</h2>
          <p className="text-sm text-slate-400 mt-1">
            Each pipeline maintains its own dataset preparation, training script, evaluation metrics, and saved checkpoint.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {MODELS.map((m, idx) => (
            <motion.div
              key={m.id}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 0.4, delay: idx * 0.1 }}
              whileHover={{ y: -6, rotateX: 2.5, rotateY: 2.5, scale: 1.015 }}
              style={{ perspective: 1000 }}
              className={`rounded-2xl border bg-gradient-to-br p-6 ${m.accent} backdrop-blur-md flex flex-col justify-between`}
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono uppercase tracking-wider text-cyan-300">
                    {m.id}
                  </span>
                  <Cpu className="h-4 w-4 text-slate-300" />
                </div>
                <h3 className="text-xl font-bold text-white">{m.title}</h3>
                <p className="text-xs font-mono text-slate-300 bg-midnight/60 rounded-lg px-2.5 py-1.5 border border-slate-700/60">
                  Base: {m.checkpoint}
                </p>
                <p className="text-sm text-slate-300 leading-relaxed">{m.desc}</p>
              </div>

              <div className="mt-5 pt-4 border-t border-slate-700/50 space-y-1.5 text-xs">
                <div className="flex items-center gap-2 text-slate-300">
                  <Database className="h-3.5 w-3.5 text-cyan-300 shrink-0" />
                  <span>Dataset: {m.dataset}</span>
                </div>
                <div className="flex items-center gap-2 text-slate-400">
                  <Layers className="h-3.5 w-3.5 text-violet-300 shrink-0" />
                  <span>{m.metrics}</span>
                </div>
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* Knowledge Graph Preview + Dataset Transparency CTA */}
      <section className="glass-panel-glow rounded-3xl p-8 sm:p-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        <div className="lg:col-span-7 space-y-4">
          <span className="text-xs font-mono uppercase tracking-wider text-violet-300">
            Academic Integrity & Reproducibility
          </span>
          <h2 className="text-2xl sm:text-3xl font-bold text-white">
            Zero Fabricated Metrics. Zero Mock Graph Nodes.
          </h2>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            Every Knowledge Graph in Looma is built exclusively from extracted scientific
            entities and relations of uploaded papers. Every model page reports real checkpoint
            availability (<code className="text-cyan-300">fine_tuned</code> vs{" "}
            <code className="text-amber-300">pretrained_dev</code>) and verified evaluation metrics.
          </p>
        </div>
        <div className="lg:col-span-5 flex flex-col sm:flex-row lg:flex-col gap-3 justify-end">
          <Link
            href="/workspace"
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-cyan-400 px-5 py-3 text-sm font-semibold text-slate-950 hover:bg-cyan-300 transition-colors"
          >
            Analyze a Research Paper
            <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            href="/models"
            className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-700 bg-navy-900/80 px-5 py-3 text-sm font-medium text-slate-200 hover:border-violet-400/50 transition-colors"
          >
            Inspect Model Metrics & Checkpoints
          </Link>
        </div>
      </section>
    </div>
  );
}
