import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

export function formatPct(val?: number | null): string {
  if (val === null || val === undefined) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

export const NODE_TYPE_COLORS: Record<string, { bg: string; border: string; text: string; hex: string }> = {
  Paper: { bg: "bg-indigo-500/15", border: "border-indigo-400/50", text: "text-indigo-300", hex: "#818CF8" },
  Method: { bg: "bg-cyan-500/15", border: "border-cyan-400/50", text: "text-cyan-300", hex: "#22D3EE" },
  Task: { bg: "bg-violet-500/15", border: "border-violet-400/50", text: "text-violet-300", hex: "#A78BFA" },
  Dataset: { bg: "bg-emerald-500/15", border: "border-emerald-400/50", text: "text-emerald-300", hex: "#34D399" },
  Metric: { bg: "bg-amber-500/15", border: "border-amber-400/50", text: "text-amber-300", hex: "#FBBF24" },
  Concept: { bg: "bg-sky-500/15", border: "border-sky-400/50", text: "text-sky-300", hex: "#38BDF8" },
  Author: { bg: "bg-pink-500/15", border: "border-pink-400/50", text: "text-pink-300", hex: "#F472B6" },
};
