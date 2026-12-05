import type {
  ClassificationResult,
  EntitiesRelationsResponse,
  EvaluationDashboardResponse,
  HealthResponse,
  KnowledgeGraphResponse,
  ModelMetricsItem,
  ModelStatusItem,
  PaperDetail,
  PaperListItem,
  SummaryResult,
} from "@/types/api";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000/api/v1";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const token =
    typeof window !== "undefined" ? localStorage.getItem("looma_session_token") : null;
  const headers = new Headers(init?.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || errBody.message || detail;
    } catch {
      // ignore non-json body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const loomaApi = {
  getHealth: () => apiFetch<HealthResponse>("/health"),

  uploadFile: async (file: File, title?: string) => {
    const formData = new FormData();
    formData.append("file", file);
    if (title?.trim()) formData.append("title", title.trim());
    return apiFetch<{ paper_id: string; title: string; status: string; message: string }>(
      "/papers/upload",
      { method: "POST", body: formData }
    );
  },

  uploadText: (text: string, title?: string) =>
    apiFetch<{ paper_id: string; title: string; status: string; message: string }>(
      "/papers/upload-text",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, title: title?.trim() || undefined }),
      }
    ),

  analyzePaper: (paperId: string, forceReanalyze = false) =>
    apiFetch<{ paper_id: string; status: string; message: string }>("/papers/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paper_id: paperId, force_reanalyze: forceReanalyze }),
    }),

  cancelAnalysis: (paperId: string) =>
    apiFetch<{ paper_id: string; status: string; message: string }>(
      `/papers/${paperId}/cancel`,
      { method: "POST" }
    ),

  listPapers: (params?: { search?: string; category?: string; status?: string }) => {
    const qs = new URLSearchParams();
    if (params?.search) qs.set("search", params.search);
    if (params?.category) qs.set("category", params.category);
    if (params?.status) qs.set("status", params.status);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<PaperListItem[]>(`/papers${suffix}`);
  },

  getPaper: (paperId: string) => apiFetch<PaperDetail>(`/papers/${paperId}`),

  deletePaper: (paperId: string) =>
    apiFetch<{ deleted: boolean; paper_id: string }>(`/papers/${paperId}`, {
      method: "DELETE",
    }),

  getClassification: (paperId: string) =>
    apiFetch<ClassificationResult>(`/papers/${paperId}/classification`),

  getEntities: (paperId: string) =>
    apiFetch<EntitiesRelationsResponse>(`/papers/${paperId}/entities`),

  getSummary: (paperId: string) =>
    apiFetch<SummaryResult>(`/papers/${paperId}/summary`),

  updatePaperTitle: (paperId: string, title: string) =>
    apiFetch<{ paper_id: string; title: string; title_source: string }>(
      `/papers/${paperId}/title`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      }
    ),

  getPaperGraph: (
    paperId: string,
    filters?: {
      entity_type?: string;
      relation_type?: string;
      search?: string;
      min_entity_confidence?: number;
      min_relation_confidence?: number;
      hide_concepts?: boolean;
      domain?: string;
    }
  ) => {
    const qs = new URLSearchParams();
    if (filters?.entity_type) qs.set("entity_type", filters.entity_type);
    if (filters?.relation_type) qs.set("relation_type", filters.relation_type);
    if (filters?.search) qs.set("search", filters.search);
    if (filters?.min_entity_confidence !== undefined && filters.min_entity_confidence > 0)
      qs.set("min_entity_confidence", String(filters.min_entity_confidence));
    if (filters?.min_relation_confidence !== undefined && filters.min_relation_confidence > 0)
      qs.set("min_relation_confidence", String(filters.min_relation_confidence));
    if (filters?.hide_concepts) qs.set("hide_concepts", "true");
    if (filters?.domain) qs.set("domain", filters.domain);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<KnowledgeGraphResponse>(`/papers/${paperId}/graph${suffix}`);
  },

  getGlobalGraph: (filters?: {
    paper_ids?: string[];
    entity_type?: string;
    relation_type?: string;
    search?: string;
    min_entity_confidence?: number;
    min_relation_confidence?: number;
    hide_concepts?: boolean;
    domain?: string;
  }) => {
    const qs = new URLSearchParams();
    if (filters?.paper_ids?.length) qs.set("paper_ids", filters.paper_ids.join(","));
    if (filters?.entity_type) qs.set("entity_type", filters.entity_type);
    if (filters?.relation_type) qs.set("relation_type", filters.relation_type);
    if (filters?.search) qs.set("search", filters.search);
    if (filters?.min_entity_confidence !== undefined && filters.min_entity_confidence > 0)
      qs.set("min_entity_confidence", String(filters.min_entity_confidence));
    if (filters?.min_relation_confidence !== undefined && filters.min_relation_confidence > 0)
      qs.set("min_relation_confidence", String(filters.min_relation_confidence));
    if (filters?.hide_concepts) qs.set("hide_concepts", "true");
    if (filters?.domain) qs.set("domain", filters.domain);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<KnowledgeGraphResponse>(`/graph/global${suffix}`);
  },

  getModelsStatus: () => apiFetch<ModelStatusItem[]>("/models/status"),
  getModelsMetrics: () => apiFetch<ModelMetricsItem[]>("/models/metrics"),
  getEvaluationDashboard: () => apiFetch<EvaluationDashboardResponse>("/models/evaluation-dashboard"),

  // Auth & Profile
  signup: (payload: { email: string; full_name: string; password: string }) =>
    apiFetch<{
      access_token: string;
      expires_at: string;
      verification_token: string;
      user: any;
    }>("/auth/signup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  login: (payload: { email: string; password: string }) =>
    apiFetch<{
      access_token: string;
      expires_at: string;
      user: any;
    }>("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  logout: () => apiFetch<{ logged_out: boolean }>("/auth/logout", { method: "POST" }),
  getMe: () => apiFetch<any>("/auth/me"),
  updateProfile: (payload: {
    full_name?: string;
    organization?: string;
    role_title?: string;
    bio?: string;
    avatar_url?: string;
  }) =>
    apiFetch<any>("/auth/profile", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  changePassword: (payload: { current_password: string; new_password: string }) =>
    apiFetch<{ updated: boolean }>("/auth/change-password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  verifyEmail: (token: string) =>
    apiFetch<{ verified: boolean; email: string }>("/auth/verify-email", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    }),

  resendVerification: () =>
    apiFetch<{ email: string; full_name: string; verification_token: string }>(
      "/auth/resend-verification",
      { method: "POST" }
    ),

  forgotPassword: (email: string) =>
    apiFetch<{
      requested: boolean;
      email?: string;
      full_name?: string;
      reset_token?: string | null;
    }>("/auth/forgot-password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    }),

  resetPassword: (token: string, new_password: string) =>
    apiFetch<{ reset: boolean }>("/auth/reset-password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token, new_password }),
    }),

  getOAuthUrl: (provider: "google" | "github" | "linkedin", redirectUri: string) =>
    apiFetch<{ configured: boolean; provider: string; url?: string; detail?: string }>(
      `/auth/oauth/${provider}/url?redirect_uri=${encodeURIComponent(redirectUri)}`
    ),

  oauthCallback: (provider: string, code: string, redirectUri: string) =>
    apiFetch<{ access_token: string; expires_at: string; user: any }>(
      `/auth/oauth/${provider}/callback`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code, redirect_uri: redirectUri }),
      }
    ),

  sendTransactionalEmail: async (payload: {
    type: "verify" | "reset";
    to: string;
    name?: string;
    token: string;
  }) => {
    const res = await fetch("/api/email/send", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...payload,
        origin: typeof window !== "undefined" ? window.location.origin : undefined,
      }),
    });
    return res.json() as Promise<{
      sent: boolean;
      provider?: string;
      message?: string;
      previewUrl?: string;
      error?: string;
    }>;
  },

  // Dynamic Dashboard
  getDashboardAnalytics: () => apiFetch<any>("/dashboard/analytics"),

  downloadPaperPdfReport: async (paperId: string, title?: string) => {
    const token =
      typeof window !== "undefined" ? localStorage.getItem("looma_session_token") : null;
    const headers = new Headers();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const res = await fetch(`${API_BASE}/papers/${paperId}/report`, { headers });
    if (!res.ok) {
      throw new Error("Failed to generate PDF report.");
    }
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const slug = (title || "Looma-Report").replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 48);
    a.download = `Looma-${slug}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(url);
  },
};
