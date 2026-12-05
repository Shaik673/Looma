"use client";

import { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { motion } from "framer-motion";
import { AlertCircle, CheckCircle2, Loader2, Lock, Mail, Sparkles } from "lucide-react";
import { loomaApi } from "@/lib/api";
import { useAuth } from "@/context/AuthContext";
import { SocialAuthButtons } from "@/components/SocialAuthButtons";

function LoginContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { user, setSession } = useAuth();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (user) {
      router.replace("/dashboard");
    }
  }, [user, router]);

  // Handle email verification token from Brevo link
  useEffect(() => {
    const verifyTok = searchParams.get("verifyToken");
    if (!verifyTok) return;
    loomaApi
      .verifyEmail(verifyTok)
      .then((res) => setNotice(`Email verified (${res.email}). You can now sign in.`))
      .catch((err) => setError(err instanceof Error ? err.message : "Verification failed."));
  }, [searchParams]);

  // Handle OAuth callback (?provider=google|github|linkedin&code=...)
  useEffect(() => {
    const provider = searchParams.get("provider");
    const code = searchParams.get("code");
    if (!provider || !code) return;
    setSubmitting(true);
    const redirectUri = `${window.location.origin}/login?provider=${provider}`;
    loomaApi
      .oauthCallback(provider, code, redirectUri)
      .then((res) => {
        setSession(res.access_token, res.user, res.expires_at);
        router.replace("/dashboard");
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Social login failed.");
        setSubmitting(false);
      });
  }, [searchParams, setSession, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const res = await loomaApi.login({ email, password });
      setSession(res.access_token, res.user, res.expires_at);
      router.push("/dashboard");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid email or password.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-md px-4 py-14">
      <motion.div
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
        className="glass-panel-glow rounded-2xl p-7 space-y-6"
      >
        <div className="space-y-2 text-center">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3 py-1 text-[11px] text-cyan-200">
            <Sparkles className="h-3.5 w-3.5" />
            24-Hour Authenticated Session
          </div>
          <h1 className="text-2xl font-bold text-white">Sign in to Looma</h1>
          <p className="text-xs text-slate-400">
            Access your Research Dashboard, NLP Workspace, and Knowledge Graph Explorer.
          </p>
        </div>

        {notice && (
          <div className="flex items-start gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{notice}</span>
          </div>
        )}

        {error && (
          <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">Email Address</label>
            <div className="relative">
              <Mail className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@university.edu"
                className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 pl-9 pr-3 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-slate-300">Password</label>
              <Link href="/forgot-password" className="text-[11px] text-cyan-300 hover:underline">
                Forgot password?
              </Link>
            </div>
            <div className="relative">
              <Lock className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 pl-9 pr-3 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-glow-cyan hover:brightness-110 disabled:opacity-50"
          >
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
            {submitting ? "Signing in..." : "Sign In"}
          </button>
        </form>

        <SocialAuthButtons onError={setError} />

        <p className="text-center text-xs text-slate-400">
          Don&apos;t have an account?{" "}
          <Link href="/signup" className="text-cyan-300 font-medium hover:underline">
            Create an account
          </Link>
        </p>
      </motion.div>
    </div>
  );
}

export default function LoginPage() {
  return (
    <Suspense fallback={<div className="py-20 text-center text-sm text-slate-400">Loading...</div>}>
      <LoginContent />
    </Suspense>
  );
}
