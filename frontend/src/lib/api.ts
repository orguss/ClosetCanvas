/** Typed client for the local session API. Same origin in production; proxied in dev. */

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

export type SessionState = "active" | "settled" | "stopped";

export interface RankingResponse {
  state: SessionState;
  no_change: boolean;
  round_count: number;
  stop_reason: string | null;
  duplicate: boolean;
}

export interface SessionCreated {
  session_id: string;
  state: SessionState;
  round_count: number;
}

export interface SessionStatus {
  session_id: string;
  state: SessionState;
  round_count: number;
  consecutive_no_change: number;
  stop_reason: string | null;
  pending_slate: Slate | null;
}

export interface AppConfig {
  sim_enabled: boolean;
  slate_size: number;
  round_cap: number;
  no_change_to_settle: number;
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

const sessionPath = (sessionId: string) => `/api/v1/sessions/${encodeURIComponent(sessionId)}`;

export const api = {
  config: () => request<AppConfig>("/api/v1/config"),
  createSession: () => request<SessionCreated>("/api/v1/sessions", { method: "POST" }),
  session: (sessionId: string) => request<SessionStatus>(sessionPath(sessionId)),
  createSlate: (sessionId: string) =>
    request<Slate>(`${sessionPath(sessionId)}/slates`, { method: "POST", body: "{}" }),
  submitRanking: (sessionId: string, recommendationId: string, rankedProductIds: string[]) =>
    request<RankingResponse>(
      `${sessionPath(sessionId)}/slates/${encodeURIComponent(recommendationId)}/ranking`,
      {
        method: "POST",
        body: JSON.stringify({ ranked_product_ids: rankedProductIds }),
      },
    ),
  picks: (sessionId: string) => request<{ items: SlateItem[] }>(`${sessionPath(sessionId)}/picks`),
  stop: (sessionId: string, surveyScore: number | null) =>
    request<{ state: string }>(`${sessionPath(sessionId)}/stop`, {
      method: "POST",
      body: JSON.stringify({ survey_score: surveyScore }),
    }),
};
