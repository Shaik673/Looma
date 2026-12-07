"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { loomaApi } from "@/lib/api";

export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  avatar_url?: string | null;
  bio?: string | null;
  organization?: string | null;
  role_title?: string | null;
  is_verified: boolean;
  auth_providers: string[];
  created_at?: string | null;
  session_expires_at?: string | null;
  max_session_seconds?: number;
  stats?: {
    papers_analyzed: number;
    entities_extracted: number;
    relations_mapped: number;
  };
}

interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  sessionExpiresAt: string | null;
  setSession: (token: string, user: AuthUser, expiresAt: string) => void;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | undefined>(undefined);

const TOKEN_KEY = "looma_session_token";
const EXPIRY_KEY = "looma_session_expires";

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [sessionExpiresAt, setSessionExpiresAt] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const router = useRouter();

  const clearSession = useCallback(() => {
    if (typeof window !== "undefined") {
      localStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(EXPIRY_KEY);
      document.cookie = "looma_session=; path=/; max-age=0";
    }
    setUser(null);
    setSessionExpiresAt(null);
  }, []);

  const setSession = useCallback((token: string, nextUser: AuthUser, expiresAt: string) => {
    if (typeof window !== "undefined") {
      localStorage.setItem(TOKEN_KEY, token);
      localStorage.setItem(EXPIRY_KEY, expiresAt);
      // Max 1 day (86400s) cookie
      document.cookie = `looma_session=1; path=/; max-age=86400; SameSite=Lax`;
    }
    setUser(nextUser);
    setSessionExpiresAt(expiresAt);
  }, []);

  const refreshUser = useCallback(async () => {
    if (typeof window === "undefined") return;
    const tok = localStorage.getItem(TOKEN_KEY);
    const exp = localStorage.getItem(EXPIRY_KEY);
    if (!tok) {
      setUser(null);
      setSessionExpiresAt(null);
      setLoading(false);
      return;
    }
    if (exp && new Date(exp).getTime() <= Date.now()) {
      clearSession();
      setLoading(false);
      return;
    }
    try {
      const me = await loomaApi.getMe();
      setUser(me);
      setSessionExpiresAt(me.session_expires_at || exp);
      document.cookie = `looma_session=1; path=/; max-age=86400; SameSite=Lax`;
    } catch {
      clearSession();
    } finally {
      setLoading(false);
    }
  }, [clearSession]);

  useEffect(() => {
    refreshUser();
  }, [refreshUser]);

  // Periodically enforce 24h max session expiration
  useEffect(() => {
    if (!sessionExpiresAt) return;
    const check = setInterval(() => {
      if (new Date(sessionExpiresAt).getTime() <= Date.now()) {
        clearSession();
        router.replace("/");
      }
    }, 30_000);
    return () => clearInterval(check);
  }, [sessionExpiresAt, clearSession, router]);

  const logout = useCallback(async () => {
    try {
      await loomaApi.logout();
    } catch {
      // ignore
    }
    clearSession();
    router.replace("/");
  }, [clearSession, router]);

  return (
    <AuthContext.Provider value={{ user, loading, sessionExpiresAt, setSession, logout, refreshUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within AuthProvider");
  return ctx;
}
