/** Typed client for the recommender API. Same origin in production; proxied in dev. */

export interface SlateItem {
  product_id: string;
  position: number;
  title: string | null;
  clothing_type: string | null;
  department: string | null;
  image_url: string | null;
}

export interface Slate {
  recommendation_id: string;
  round: number;
  items: SlateItem[];
}

export interface RankingResponse {
  round_count: number;
  duplicate: boolean;
  next_slate: Slate | null;
}

export interface ProgressRound {
  round: number;
  recommendation_id: string;
  kendall_tau: number;
  pairwise_accuracy: number;
}

export interface Progress {
  user_id: string;
  rounds: ProgressRound[];
}

export interface UserSummary {
  user_id: string;
  round_count: number;
  diagnostics: { preference_norm: number; updated_at: string | null };
}

export interface TopPicks {
  current: CatalogItem[];
  earlier: CatalogItem[] | null;
}

export interface CatalogItem {
  product_id: string;
  title: string | null;
  clothing_type: string | null;
  department: string | null;
  image_url: string | null;
}

export interface CatalogPoint {
  product_id: string;
  x: number;
  y: number;
  department: string | null;
  clothing_type: string | null;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Non-JSON error body: keep the status text.
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const api = {
  createUser: () => request<{ user_id: string }>("/api/v1/users", { method: "POST" }),
  createSlate: (userId: string, department?: string) =>
    request<Slate>(`/api/v1/users/${encodeURIComponent(userId)}/slates`, {
      method: "POST",
      body: JSON.stringify(department ? { department } : {}),
    }),
  submitRanking: (
    recommendationId: string,
    body: { user_id: string; ranked_product_ids: string[]; next_slate: boolean },
  ) =>
    request<RankingResponse>(`/api/v1/slates/${encodeURIComponent(recommendationId)}/ranking`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  user: (userId: string) => request<UserSummary>(`/api/v1/users/${encodeURIComponent(userId)}`),
  topPicks: (userId: string) => request<TopPicks>(`/api/v1/users/${encodeURIComponent(userId)}/top-picks`),
  progress: (userId: string) => request<Progress>(`/api/v1/users/${encodeURIComponent(userId)}/progress`),
  catalogMap: () => request<{ items: CatalogPoint[] }>("/api/v1/catalog/map"),
};
