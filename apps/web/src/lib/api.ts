"use client";

import { createYorClient, unwrap, type TokenStore } from "@yor/shared";

export const apiBaseUrl = (typeof window !== "undefined" && window.localStorage.getItem("yor.apiUrl")) || process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const tokenStore: TokenStore = {
  getAccessToken: () => (typeof window === "undefined" ? null : window.localStorage.getItem("yor.access")),
  getRefreshToken: () => (typeof window === "undefined" ? null : window.localStorage.getItem("yor.refresh")),
  setTokens(accessToken, refreshToken) {
    window.localStorage.setItem("yor.access", accessToken);
    window.localStorage.setItem("yor.refresh", refreshToken);
  },
  clear() {
    window.localStorage.removeItem("yor.access");
    window.localStorage.removeItem("yor.refresh");
  },
};

export const api = createYorClient(apiBaseUrl, tokenStore);

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(value < 10 && unit > 0 ? 1 : 0)} ${units[unit]}`;
}

export function formatSeconds(seconds: number | null | undefined): string {
  if (seconds == null) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return `${Math.floor(seconds / 60)} m ${Math.round(seconds % 60)} s`;
}

// Reads a JSON artifact through the authenticated job file endpoint (refresh-aware client)
export async function fetchJobJson<T>(jobId: string, path: string): Promise<T> {
  return unwrap(await api.GET("/reconstructions/{jobId}/files/{path}", { params: { path: { jobId, path } } })) as T;
}
