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

// Explains why a request never reached the API, instead of the browser's bare "Failed to fetch"
export function describeUnreachableApi(baseUrl: string): string {
  if (!baseUrl) return "No YOR API server is configured for this site. Enter the URL of your YOR API server.";
  const pageOrigin = typeof window !== "undefined" && window.location ? window.location.origin : null;
  if (pageOrigin?.startsWith("https://") && baseUrl.startsWith("http://")) {
    return `The API server ${baseUrl} uses plain HTTP, which browsers block on an HTTPS page. Serve the API over HTTPS.`;
  }
  const origin = pageOrigin ? ` and that YOR_CORSORIGINS on the server includes ${pageOrigin}` : "";
  return `Could not reach the YOR API at ${baseUrl}. Check that the server is running and reachable from this device${origin}.`;
}

// Typed client generated from the FastAPI OpenAPI schema; refreshes the access token once on 401
export function createYorClient(baseUrl: string, tokens: TokenStore) {
  const guardedFetch = async (input: Request) => {
    if (!baseUrl) throw new ApiError(0, describeUnreachableApi(baseUrl));
    try {
      return await fetch(input);
    } catch (caught) {
      if (caught instanceof TypeError) throw new ApiError(0, describeUnreachableApi(baseUrl));
      throw caught;
    }
  };
  const client = createClient<paths>({ baseUrl, fetch: guardedFetch });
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
      return guardedFetch(retry);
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
