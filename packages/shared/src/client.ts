import createClient, { type Middleware } from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type Job = Schemas["JobOut"];
export type Project = Schemas["ProjectOut"];
export type Artifact = Schemas["ArtifactOut"];
export type Observation = Schemas["ObservationOut"];
export type Metric = Schemas["MetricOut"];

export interface TokenStore {
  getAccessToken(): string | null;
  getRefreshToken(): string | null;
  setTokens(accessToken: string, refreshToken: string): void;
  clear(): void;
}

export class ApiError extends Error {
  constructor(public status: number, public detail: unknown) {
    super(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
}

// Typed client generated from the FastAPI OpenAPI schema; refreshes the access token once on 401
export function createYorClient(baseUrl: string, tokens: TokenStore) {
  const client = createClient<paths>({ baseUrl });
  let refreshing: Promise<boolean> | null = null;

  async function refresh(): Promise<boolean> {
    const refreshToken = tokens.getRefreshToken();
    if (!refreshToken) return false;
    const response = await fetch(`${baseUrl}/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refreshToken }),
    });
    if (!response.ok) {
      tokens.clear();
      return false;
    }
    const body = await response.json();
    tokens.setTokens(body.accessToken, body.refreshToken);
    return true;
  }

  const auth: Middleware = {
    async onRequest({ request }) {
      const token = tokens.getAccessToken();
      if (token) request.headers.set("Authorization", `Bearer ${token}`);
      return request;
    },
    async onResponse({ request, response }) {
      if (response.status !== 401 || request.url.includes("/auth/")) return response;
      refreshing = refreshing ?? refresh().finally(() => (refreshing = null));
      if (!(await refreshing)) return response;
      const retry = new Request(request, { headers: new Headers(request.headers) });
      retry.headers.set("Authorization", `Bearer ${tokens.getAccessToken()}`);
      return fetch(retry);
    },
  };
  client.use(auth);
  return client;
}

export type YorClient = ReturnType<typeof createYorClient>;

export function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): T {
  if (result.error !== undefined || result.data === undefined) {
    const detail = (result.error as { detail?: unknown } | undefined)?.detail ?? result.error;
    throw new ApiError(result.response.status, detail ?? result.response.statusText);
  }
  return result.data;
}
