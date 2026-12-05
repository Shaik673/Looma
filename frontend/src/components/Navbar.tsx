"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  FileUp,
  LayoutDashboard,
  LogIn,
  LogOut,
  Menu,
  Network,
  Sparkles,
  User,
  X,
} from "lucide-react";
import { loomaApi } from "@/lib/api";
import { useAuth } from "@/context/AuthContext";
import { cn } from "@/lib/utils";

const PROTECTED_NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/workspace", label: "Workspace", icon: FileUp },
  { href: "/graph", label: "Knowledge Graph", icon: Network },
  { href: "/library", label: "Library", icon: BookOpen },
  { href: "/models", label: "Model Eval", icon: BarChart3 },
];

export function Navbar() {
  const pathname = usePathname();
  const { user, logout } = useAuth();
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [device, setDevice] = useState<string>("cpu");
  const [mobileOpen, setMobileOpen] = useState(false);

  const navItems = user
    ? [{ href: "/", label: "Overview", icon: Sparkles }, ...PROTECTED_NAV_ITEMS]
    : [{ href: "/", label: "Overview", icon: Sparkles }];

  useEffect(() => {
    let active = true;
    loomaApi
      .getHealth()
      .then((h) => {
        if (active) {
          setBackendOnline(h.status === "ok");
          setDevice(h.torch_device);
        }
      })
      .catch(() => {
        if (active) setBackendOnline(false);
      });
    return () => {
      active = false;
    };
  }, [pathname]);

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800/70 bg-midnight/80 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-3 group">
          <div className="relative flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400/20 via-indigo-500/20 to-violet-500/25 border border-cyan-400/35 shadow-glow-cyan">
            <svg viewBox="0 0 24 24" className="h-5 w-5 text-cyan-300" fill="none" stroke="currentColor" strokeWidth="1.8">
              <circle cx="6" cy="7" r="2.2" />
              <circle cx="18" cy="7" r="2.2" />
              <circle cx="12" cy="18" r="2.4" />
              <path d="M8 8.2L10.8 16M16 8.2L13.2 16M8.2 7h7.6" strokeLinecap="round" />
            </svg>
          </div>
          <div>
            <span className="text-base font-semibold tracking-tight text-white">
              Looma
            </span>
            <span className="hidden sm:block text-[11px] text-slate-400 leading-none mt-0.5">
              ResearchLens NLP Platform
            </span>
          </div>
        </Link>

        <nav className="hidden md:flex items-center gap-1 rounded-full border border-slate-800/80 bg-navy-900/70 p-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname === item.href || pathname.startsWith(`${item.href}/`);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "flex items-center gap-2 rounded-full px-3.5 py-1.5 text-sm font-medium transition-all",
                  active
                    ? "bg-gradient-to-r from-cyan-500/20 to-violet-500/20 text-cyan-200 border border-cyan-400/30 shadow-sm"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/50"
                )}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-3">
          <div
            className={cn(
              "hidden sm:flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium",
              backendOnline === true
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : backendOnline === false
                ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                : "border-slate-700 bg-slate-800/50 text-slate-400"
            )}
          >
            <Activity className="h-3.5 w-3.5" />
            <span>
              {backendOnline === true
                ? `API Online (${device.toUpperCase()})`
                : backendOnline === false
                ? "API Offline"
                : "Connecting..."}
            </span>
          </div>

          {user ? (
            <div className="hidden sm:flex items-center gap-2">
              <Link
                href="/profile"
                className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"
              >
                <User className="h-3.5 w-3.5" />
                <span>{user.full_name.split(" ")[0]}</span>
              </Link>
              <button
                type="button"
                onClick={logout}
                className="inline-flex items-center gap-1 rounded-full border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:border-rose-400/50 hover:text-rose-200"
                title="Sign out"
              >
                <LogOut className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : (
            <div className="hidden sm:flex items-center gap-2">
              <Link
                href="/login"
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 px-3.5 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400/50"
              >
                <LogIn className="h-3.5 w-3.5" />
                Sign In
              </Link>
              <Link
                href="/signup"
                className="inline-flex items-center gap-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-indigo-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950"
              >
                Get Started
              </Link>
            </div>
          )}

          <button
            type="button"
            aria-label="Toggle navigation menu"
            onClick={() => setMobileOpen((v) => !v)}
            className="md:hidden rounded-lg border border-slate-800 bg-navy-900 p-2 text-slate-300 hover:text-white"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <div className="md:hidden border-t border-slate-800/70 bg-navy-950/95 px-4 py-3 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={cn(
                  "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium",
                  active
                    ? "bg-cyan-500/15 text-cyan-200 border border-cyan-500/30"
                    : "text-slate-300 hover:bg-slate-800/60"
                )}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </div>
      )}
    </header>
  );
}
