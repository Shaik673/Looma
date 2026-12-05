"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { AlertCircle, CheckCircle2, Loader2, Lock, Mail, Sparkles, User } from "lucide-react";
import { loomaApi } from "@/lib/api";
import { useAuth } from "@/context/AuthContext";
import { SocialAuthButtons } from "@/components/SocialAuthButtons";

export default function SignupPage() {
  const router = useRouter();
  const { user, setSession } = useAuth();

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [emailNotice, setEmailNotice] = useState<{ msg: string; previewUrl?: string } | null>(null);

  useEffect(() => {
    if (user && !emailNotice) {
      router.replace("/dashboard");
    }
  }, [user, emailNotice, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const res = await loomaApi.signup({
        full_name: fullName,
        email,
        password,
      });
      setSession(res.access_token, res.user, res.expires_at);

      // Dispatch verification email via Nodemailer + Brevo
      const mailRes = await loomaApi.sendTransactionalEmail({
        type: "verify",
        to: res.user.email,
        name: res.user.full_name,
        token: res.verification_token,
      });

      if (mailRes.sent) {
        setEmailNotice({ msg: `Verification email sent via Brevo to ${res.user.email}.` });
      } else {
        setEmailNotice({
          msg: "Account created! Brevo SMTP is not configured locally, so you can verify immediately via this link or head straight to your dashboard.",
          previewUrl: mailRes.previewUrl,
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Signup failed.");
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
          <div className="inline-flex items-center gap-1.5 rounded-full border border-violet-400/30 bg-violet-500/10 px-3 py-1 text-[11px] text-violet-200">
            <Sparkles className="h-3.5 w-3.5" />
            ResearchLens Account
          </div>
          <h1 className="text-2xl font-bold text-white">Create your account</h1>
          <p className="text-xs text-slate-400">
            Start analyzing scientific papers, building Knowledge Graphs, and tracking live analytics.
          </p>
        </div>

        {error && (
          <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {emailNotice ? (
          <div className="space-y-4">
            <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 text-xs text-emerald-200 space-y-2">
              <p className="flex items-center gap-2 font-semibold">
                <CheckCircle2 className="h-4 w-4" />
                Welcome to Looma!
              </p>
              <p>{emailNotice.msg}</p>
              {emailNotice.previewUrl && (
                <a href={emailNotice.previewUrl} className="block text-cyan-300 underline break-all">
                  Click here to verify your email
                </a>
              )}
            </div>
            <button
              type="button"
              onClick={() => router.push("/dashboard")}
              className="w-full rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2.5 text-sm font-semibold text-slate-950"
            >
              Continue to Dashboard
            </button>
          </div>
        ) : (
          <>
            <form onSubmit={handleSubmit} className="space-y-4">
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-slate-300">Full Name</label>
                <div className="relative">
                  <User className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    required
                    minLength={2}
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Dr. Aisha Patel"
                    className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 pl-9 pr-3 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                  />
                </div>
              </div>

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
                <label className="text-xs font-medium text-slate-300">Password (min 8 characters)</label>
                <div className="relative">
                  <Lock className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="password"
                    required
                    minLength={8}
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
                {submitting ? "Creating account..." : "Create Account"}
              </button>
            </form>

            <SocialAuthButtons onError={setError} />

            <p className="text-center text-xs text-slate-400">
              Already have an account?{" "}
              <Link href="/login" className="text-cyan-300 font-medium hover:underline">
                Sign in
              </Link>
            </p>
          </>
        )}
      </motion.div>
    </div>
  );
}
