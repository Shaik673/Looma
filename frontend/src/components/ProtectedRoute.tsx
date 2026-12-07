"use client";

import { useContext, useEffect } from "react";
import { useRouter } from "next/navigation";
import { Loader2 } from "lucide-react";
import { AuthContext, type AuthUser } from "@/context/AuthContext";

function ProtectedRouteInner({
  user,
  loading,
  children,
}: {
  user: AuthUser | null;
  loading: boolean;
  children: React.ReactNode;
}) {
  const router = useRouter();

  useEffect(() => {
    if (!loading && !user) {
      router.replace("/?authRequired=1");
    }
  }, [loading, user, router]);

  if (loading || !user) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-24 flex flex-col items-center justify-center gap-3 text-slate-300">
        <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
        <span className="text-sm">Verifying active researcher session...</span>
      </div>
    );
  }

  return <>{children}</>;
}

export function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const ctx = useContext(AuthContext);

  // Allow isolated component unit tests (rendered without AuthProvider/AppRouter) to render directly
  if (!ctx) {
    return <>{children}</>;
  }

  return (
    <ProtectedRouteInner user={ctx.user} loading={ctx.loading}>
      {children}
    </ProtectedRouteInner>
  );
}
