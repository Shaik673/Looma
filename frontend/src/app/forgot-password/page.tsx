"use client";

import { Suspense, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { motion } from "framer-motion";
import { AlertCircle, CheckCircle2, KeyRound, Loader2, Lock, Mail } from "lucide-react";
import { loomaApi } from "@/lib/api";

function ForgotPasswordContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const resetToken = searchParams.get("resetToken");

  const [email, setEmail] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ msg: string; previewUrl?: string } | null>(null);

  const handleRequestReset = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const res = await loomaApi.forgotPassword(email);
      if (res.reset_token && res.email) {
        const mailRes = await loomaApi.sendTransactionalEmail({
          type: "reset",
          to: res.email,
          name: res.full_name,
          token: res.reset_token,
        });
        if (mailRes.sent) {
          setNotice({ msg: `Password reset email sent via Brevo to ${res.email}.` });
        } else {
          setNotice({
            msg: "Reset token generated. Brevo SMTP is not configured locally; use this link to reset your password:",
            previewUrl: mailRes.previewUrl,
          });
        }
      } else {
        setNotice({ msg: "If an account exists for that email, a reset link has been sent." });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to request password reset.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleConfirmReset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resetToken) return;
    setError(null);
    setSubmitting(true);
    try {
      await loomaApi.resetPassword(resetToken, newPassword);
      setNotice({ msg: "Your password has been updated. Redirecting to login..." });
      setTimeout(() => router.push("/login"), 1400);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reset password.");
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
          <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
            <KeyRound className="h-5 w-5" />
          </div>
          <h1 className="text-2xl font-bold text-white">
            {resetToken ? "Set a new password" : "Forgot your password?"}
          </h1>
          <p className="text-xs text-slate-400">
            {resetToken
              ? "Choose a strong new password (at least 8 characters)."
              : "Enter your email and we will send a reset link via Brevo + Nodemailer."}
          </p>
        </div>

        {error && (
          <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {notice ? (
          <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 text-xs text-emerald-200 space-y-2">
            <p className="flex items-center gap-2 font-semibold">
              <CheckCircle2 className="h-4 w-4" />
              {notice.msg}
            </p>
            {notice.previewUrl && (
              <a href={notice.previewUrl} className="block text-cyan-300 underline break-all">
                Reset Password Link
              </a>
            )}
          </div>
        ) : resetToken ? (
          <form onSubmit={handleConfirmReset} className="space-y-4">
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">New Password</label>
              <div className="relative">
                <Lock className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="password"
                  required
                  minLength={8}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 pl-9 pr-3 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                />
              </div>
            </div>
            <button
              type="submit"
              disabled={submitting}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2.5 text-sm font-semibold text-slate-950"
            >
              {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
              Update Password
            </button>
          </form>
        ) : (
          <form onSubmit={handleRequestReset} className="space-y-4">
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
            <button
              type="submit"
              disabled={submitting}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2.5 text-sm font-semibold text-slate-950"
            >
              {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
              Send Reset Link
            </button>
          </form>
        )}

        <p className="text-center text-xs text-slate-400">
          Remembered your password?{" "}
          <Link href="/login" className="text-cyan-300 font-medium hover:underline">
            Back to Sign in
          </Link>
        </p>
      </motion.div>
    </div>
  );
}

export default function ForgotPasswordPage() {
  return (
    <Suspense fallback={<div className="py-20 text-center text-sm text-slate-400">Loading...</div>}>
      <ForgotPasswordContent />
    </Suspense>
  );
}
