import { createYorClient, type TokenStore, type YorClient } from "@yor/shared";
import Constants from "expo-constants";
import * as SecureStore from "expo-secure-store";

// Tokens live in the platform keystore; an in-memory mirror satisfies the synchronous TokenStore interface
const memory: { access: string | null; refresh: string | null; apiUrl: string } = {
  access: null,
  refresh: null,
  apiUrl: (Constants.expoConfig?.extra?.apiUrl as string | undefined) ?? "http://10.0.2.2:8000",
};

export const tokenStore: TokenStore = {
  getAccessToken: () => memory.access,
  getRefreshToken: () => memory.refresh,
  setTokens(accessToken, refreshToken) {
    memory.access = accessToken;
    memory.refresh = refreshToken;
    SecureStore.setItemAsync("yor.access", accessToken);
    SecureStore.setItemAsync("yor.refresh", refreshToken);
  },
  clear() {
    memory.access = null;
    memory.refresh = null;
    SecureStore.deleteItemAsync("yor.access");
    SecureStore.deleteItemAsync("yor.refresh");
  },
};

let client: YorClient = createYorClient(memory.apiUrl, tokenStore);

export function api(): YorClient {
  return client;
}

export function apiBaseUrl(): string {
  return memory.apiUrl;
}

export async function restoreSession(): Promise<boolean> {
  memory.access = await SecureStore.getItemAsync("yor.access");
  memory.refresh = await SecureStore.getItemAsync("yor.refresh");
  const storedUrl = await SecureStore.getItemAsync("yor.apiUrl");
  if (storedUrl) setApiUrl(storedUrl, false);
  return !!memory.access;
}

export function setApiUrl(url: string, persist = true) {
  memory.apiUrl = url.replace(/\/$/, "");
  client = createYorClient(memory.apiUrl, tokenStore);
  if (persist) SecureStore.setItemAsync("yor.apiUrl", memory.apiUrl);
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}
