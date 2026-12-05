"use client";

import { useState } from "react";
import { Loader2 } from "lucide-react";
import { loomaApi } from "@/lib/api";

export function SocialAuthButtons({ onError }: { onError: (msg: string) => void }) {
  const [busyProvider, setBusyProvider] = useState<string | null>(null);

  const handleOAuth = async (provider: "google" | "github" | "linkedin") => {
    setBusyProvider(provider);
    try {
      const redirectUri = `${window.location.origin}/login?provider=${provider}`;
      const res = await loomaApi.getOAuthUrl(provider, redirectUri);
      if (!res.configured || !res.url) {
        onError(
          res.detail ||
            `${provider.charAt(0).toUpperCase() + provider.slice(1)} OAuth is not configured yet.`
        );
        return;
      }
      window.location.href = res.url;
    } catch (err) {
      onError(err instanceof Error ? err.message : "OAuth initialization failed.");
    } finally {
      setBusyProvider(null);
    }
  };

  return (
    <div className="space-y-3">
      <div className="relative flex items-center justify-center">
        <span className="h-px w-full bg-slate-800" />
        <span className="bg-navy-950 px-3 text-[11px] uppercase tracking-wider text-slate-400 shrink-0">
          Or continue with
        </span>
        <span className="h-px w-full bg-slate-800" />
      </div>

      <div className="grid grid-cols-3 gap-2.5">
        <button
          type="button"
          disabled={busyProvider !== null}
          onClick={() => handleOAuth("google")}
          className="flex items-center justify-center gap-2 rounded-xl border border-slate-700/80 bg-navy-950/80 px-3 py-2.5 text-xs font-medium text-slate-200 hover:border-cyan-400/60 hover:text-white transition-all"
        >
          {busyProvider === "google" ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <svg className="h-4 w-4" viewBox="0 0 24 24">
              <path fill="#EA4335" d="M12 10.2v3.9h5.4c-.2 1.3-1.5 3.9-5.4 3.9-3.2 0-5.9-2.7-5.9-6s2.7-6 5.9-6c1.9 0 3.1.8 3.8 1.5l2.6-2.5C16.7 3.4 14.6 2.5 12 2.5 6.8 2.5 2.5 6.8 2.5 12s4.3 9.5 9.5 9.5c5.5 0 9.1-3.9 9.1-9.3 0-.6-.1-1.1-.2-1.6H12z" />
            </svg>
          )}
          Google
        </button>

        <button
          type="button"
          disabled={busyProvider !== null}
          onClick={() => handleOAuth("linkedin")}
          className="flex items-center justify-center gap-2 rounded-xl border border-slate-700/80 bg-navy-950/80 px-3 py-2.5 text-xs font-medium text-slate-200 hover:border-cyan-400/60 hover:text-white transition-all"
        >
          {busyProvider === "linkedin" ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <svg className="h-4 w-4" viewBox="0 0 24 24" fill="#0A66C2">
              <path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77z" />
            </svg>
          )}
          LinkedIn
        </button>

        <button
          type="button"
          disabled={busyProvider !== null}
          onClick={() => handleOAuth("github")}
          className="flex items-center justify-center gap-2 rounded-xl border border-slate-700/80 bg-navy-950/80 px-3 py-2.5 text-xs font-medium text-slate-200 hover:border-cyan-400/60 hover:text-white transition-all"
        >
          {busyProvider === "github" ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <svg className="h-4 w-4 fill-current" viewBox="0 0 24 24">
              <path d="M12 2C6.48 2 2 6.58 2 12.26c0 4.54 2.87 8.39 6.84 9.75.5.09.68-.22.68-.49 0-.24-.01-1.05-.01-1.9-2.78.62-3.37-1.21-3.37-1.21-.45-1.18-1.11-1.49-1.11-1.49-.91-.64.07-.63.07-.63 1 .07 1.53 1.06 1.53 1.06.89 1.57 2.34 1.12 2.91.85.09-.66.35-1.12.63-1.38-2.22-.26-4.56-1.14-4.56-5.08 0-1.12.39-2.04 1.03-2.76-.1-.26-.45-1.31.1-2.72 0 0 .84-.27 2.75 1.05A9.3 9.3 0 0 1 12 6.84c.85 0 1.71.12 2.51.35 1.91-1.32 2.75-1.05 2.75-1.05.55 1.41.2 2.46.1 2.72.64.72 1.03 1.64 1.03 2.76 0 3.95-2.34 4.82-4.57 5.07.36.32.68.94.68 1.9 0 1.37-.01 2.47-.01 2.81 0 .27.18.59.69.49A10.27 10.27 0 0 0 22 12.26C22 6.58 17.52 2 12 2z" />
            </svg>
          )}
          GitHub
        </button>
      </div>
    </div>
  );
}
