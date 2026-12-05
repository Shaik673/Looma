import { cn } from "@/lib/utils";

export function ModelStatusBadge({ status }: { status?: string | null }) {
  if (status === "fine_tuned") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
        Fine-Tuned Checkpoint
      </span>
    );
  }
  if (status === "pretrained_dev") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/35 bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-200">
        <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
        Pretrained Dev Fallback
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/35 bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-300">
      <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
      Unavailable
    </span>
  );
}

export function PaperStatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    completed: "border-emerald-500/30 bg-emerald-500/15 text-emerald-300",
    failed: "border-rose-500/30 bg-rose-500/15 text-rose-300",
    cancelled: "border-slate-600/40 bg-slate-700/30 text-slate-300",
    uploaded: "border-sky-500/30 bg-sky-500/15 text-sky-300",
  };
  const cls =
    styles[status] || "border-cyan-500/30 bg-cyan-500/15 text-cyan-200 animate-pulse";

  return (
    <span className={cn("inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium capitalize", cls)}>
      {status.replace(/_/g, " ")}
    </span>
  );
}
