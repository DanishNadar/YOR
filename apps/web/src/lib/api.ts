"use client";

import { createYorClient, unwrap, type TokenStore } from "@yor/shared";

// A production build without NEXT_PUBLIC_API_URL has no default: localhost would point at the visitor's own machine
export const hostedApiUrl = process.env.NEXT_PUBLIC_API_URL ?? "";
const buildApiUrl = hostedApiUrl || (process.env.NODE_ENV === "development" ? "http://localhost:8000" : "");

export const apiBaseUrl = (typeof window !== "undefined" && window.localStorage.getItem("yor.apiUrl")) || buildApiUrl;

export function normalizeApiUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

// Stores an API URL override for this browser; an empty value falls back to the build-time URL
export function saveApiUrl(url: string) {
  const normalized = normalizeApiUrl(url);
  if (normalized && normalized !== buildApiUrl) window.localStorage.setItem("yor.apiUrl", normalized);
  else window.localStorage.removeItem("yor.apiUrl");
}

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
