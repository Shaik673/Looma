"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  BadgeCheck,
  Building2,
  CheckCircle2,
  Clock,
  FileText,
  GitBranch,
  KeyRound,
  Layers,
  Loader2,
  LogOut,
  Mail,
  Shield,
  User,
} from "lucide-react";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import { useAuth } from "@/context/AuthContext";
import { loomaApi } from "@/lib/api";

function ProfileContent() {
  const { user, sessionExpiresAt, refreshUser, logout } = useAuth();
  const [fullName, setFullName] = useState(user?.full_name || "");
  const [organization, setOrganization] = useState(user?.organization || "");
  const [roleTitle, setRoleTitle] = useState(user?.role_title || "");
  const [bio, setBio] = useState(user?.bio || "");

  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [saving, setSaving] = useState(false);
  const [pwSaving, setPwSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [remaining, setRemaining] = useState<string>("");

  useEffect(() => {
    if (user) {
      setFullName(user.full_name || "");
      setOrganization(user.organization || "");
      setRoleTitle(user.role_title || "");
      setBio(user.bio || "");
    }
  }, [user]);

  useEffect(() => {
    if (!sessionExpiresAt) return;
    const updateCountdown = () => {
      const diffMs = Math.max(0, new Date(sessionExpiresAt).getTime() - Date.now());
      const hrs = Math.floor(diffMs / 3600000);
      const mins = Math.floor((diffMs % 3600000) / 60000);
      setRemaining(`${hrs}h ${mins}m remaining (24h max)`);
    };
    updateCountdown();
    const t = setInterval(updateCountdown, 30000);
    return () => clearInterval(t);
  }, [sessionExpiresAt]);

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setMsg(null);
    setErr(null);
    try {
      await loomaApi.updateProfile({
        full_name: fullName,
        organization,
        role_title: roleTitle,
        bio,
      });
      await refreshUser();
      setMsg("Profile updated successfully.");
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Failed to update profile.");
    } finally {
      setSaving(false);
    }
  };

  const handleChangePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setPwSaving(true);
    setMsg(null);
    setErr(null);
    try {
      await loomaApi.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      setCurrentPassword("");
      setNewPassword("");
      setMsg("Password updated.");
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Failed to change password.");
    } finally {
      setPwSaving(false);
    }
  };

  const handleResendVerify = async () => {
    setMsg(null);
    setErr(null);
    try {
      const res = await loomaApi.resendVerification();
      const mailRes = await loomaApi.sendTransactionalEmail({
        type: "verify",
        to: res.email,
        name: res.full_name,
        token: res.verification_token,
      });
      setMsg(
        mailRes.sent
          ? `Verification email sent via Brevo to ${res.email}.`
          : `Verification link ready: ${mailRes.previewUrl}`
      );
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Could not send verification email.");
    }
  };

  if (!user) return null;

  return (
    <div className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      {/* Header Banner */}
      <motion.div
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass-panel-glow rounded-2xl p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-6"
      >
        <div className="flex items-center gap-4">
          <div className="h-16 w-16 rounded-2xl bg-gradient-to-br from-cyan-400/25 via-indigo-500/25 to-violet-500/30 border border-cyan-400/40 flex items-center justify-center text-2xl font-bold text-cyan-200 overflow-hidden">
            {user.avatar_url ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={user.avatar_url} alt={user.full_name} className="h-full w-full object-cover" />
            ) : (
              user.full_name.charAt(0).toUpperCase()
            )}
          </div>
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-2xl font-bold text-white">{user.full_name}</h1>
              {user.is_verified ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                  <BadgeCheck className="h-3.5 w-3.5" />
                  Verified
                </span>
              ) : (
                <button
                  type="button"
                  onClick={handleResendVerify}
                  className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-medium text-amber-200 hover:bg-amber-500/25"
                >
                  <Mail className="h-3 w-3" />
                  Verify Email
                </button>
              )}
            </div>
            <p className="text-xs text-slate-400">{user.email}</p>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-300 pt-0.5">
              <span className="inline-flex items-center gap-1 text-cyan-300">
                <Clock className="h-3.5 w-3.5" />
                Session: {remaining || "Active (24h max)"}
              </span>
              <span className="inline-flex items-center gap-1 text-slate-400">
                <Shield className="h-3.5 w-3.5" />
                Providers: {(user.auth_providers || ["credentials"]).join(", ")}
              </span>
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={logout}
          className="inline-flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs font-medium text-rose-200 hover:bg-rose-500/20 self-start sm:self-center"
        >
          <LogOut className="h-4 w-4" />
          Sign Out
        </button>
      </motion.div>

      {/* Stats */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {[
          { label: "Papers Analyzed", val: user.stats?.papers_analyzed ?? 0, icon: FileText, color: "text-cyan-300" },
          { label: "Entities Extracted", val: user.stats?.entities_extracted ?? 0, icon: Layers, color: "text-violet-300" },
          { label: "Graph Relations", val: user.stats?.relations_mapped ?? 0, icon: GitBranch, color: "text-emerald-300" },
        ].map((st) => {
          const Icon = st.icon;
          return (
            <div key={st.label} className="glass-panel rounded-2xl p-5 flex items-center justify-between">
              <div>
                <p className="text-xs text-slate-400">{st.label}</p>
                <p className="text-2xl font-bold font-mono text-white mt-1">{st.val}</p>
              </div>
              <Icon className={`h-7 w-7 ${st.color}`} />
            </div>
          );
        })}
      </div>

      {msg && (
        <div className="flex items-start gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3.5 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
          <span className="break-all">{msg}</span>
        </div>
      )}
      {err && (
        <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{err}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Edit Profile */}
        <form onSubmit={handleSaveProfile} className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <User className="h-4 w-4 text-cyan-300" />
            Researcher Profile
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label className="text-xs text-slate-300">Full Name</label>
              <input
                type="text"
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              />
            </div>
            <div className="space-y-1.5">
              <label className="text-xs text-slate-300 flex items-center gap-1">
                <Building2 className="h-3.5 w-3.5 text-slate-400" />
                Organization / Lab
              </label>
              <input
                type="text"
                value={organization}
                onChange={(e) => setOrganization(e.target.value)}
                placeholder="e.g., AI Systems Lab"
                className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              />
            </div>
          </div>
          <div className="space-y-1.5">
            <label className="text-xs text-slate-300">Role / Research Focus</label>
            <input
              type="text"
              value={roleTitle}
              onChange={(e) => setRoleTitle(e.target.value)}
              placeholder="e.g., NLP Researcher / PhD Candidate"
              className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <div className="space-y-1.5">
            <label className="text-xs text-slate-300">Bio</label>
            <textarea
              rows={3}
              value={bio}
              onChange={(e) => setBio(e.target.value)}
              placeholder="Briefly describe your research interests..."
              className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300"
          >
            {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Save Profile
          </button>
        </form>

        {/* Security / Password */}
        <form onSubmit={handleChangePassword} className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-violet-300" />
            Security & Password
          </h2>
          <div className="space-y-1.5">
            <label className="text-xs text-slate-300">Current Password</label>
            <input
              type="password"
              required
              value={currentPassword}
              onChange={(e) => setCurrentPassword(e.target.value)}
              className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <div className="space-y-1.5">
            <label className="text-xs text-slate-300">New Password (min 8 chars)</label>
            <input
              type="password"
              required
              minLength={8}
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              className="w-full rounded-xl border border-slate-700/80 bg-navy-950/70 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={pwSaving}
            className="inline-flex items-center gap-2 rounded-xl border border-violet-400/40 bg-violet-500/20 px-5 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-500/30"
          >
            {pwSaving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Update Password
          </button>
        </form>
      </div>
    </div>
  );
}

export default function ProfilePage() {
  return (
    <ProtectedRoute>
      <ProfileContent />
    </ProtectedRoute>
  );
}
