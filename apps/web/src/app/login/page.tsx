"use client";

import { createYorClient, unwrap } from "@yor/shared";
import { useEffect, useState, type FormEvent } from "react";
import { apiBaseUrl, normalizeApiUrl, saveApiUrl, tokenStore } from "@/lib/api";

export default function LoginPage() {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [server, setServer] = useState("");
  // Read after mount: the page is prerendered without access to localStorage
  useEffect(() => setServer(apiBaseUrl), []);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      // A fresh client so an edited server URL applies to this request
      const api = createYorClient(normalizeApiUrl(server), tokenStore);
      if (mode === "register") unwrap(await api.POST("/auth/register", { body: { email, password, displayName: displayName || null } }));
      const tokens = unwrap(await api.POST("/auth/login", { body: { email, password } }));
      tokenStore.setTokens(tokens.accessToken, tokens.refreshToken);
      saveApiUrl(server);
      // Full reload so every page's client is rebuilt with the saved server URL
      window.location.replace("/");
    } catch (caught) {
      setError((caught as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center">
      <form onSubmit={submit} className="panel w-80 p-6">
        <div className="mono mb-1 text-sm font-semibold tracking-wider">YOR</div>
        <div className="muted mb-5 text-[12px]">{mode === "login" ? "Sign in to your workspace" : "Create an account"}</div>
        <label className="muted mb-1 block text-[12px]">API server</label>
        <input className="input mono mb-3" type="url" placeholder="https://api.example.org" value={server} onChange={(e) => setServer(e.target.value)} required />
        <label className="muted mb-1 block text-[12px]">Email</label>
        <input className="input mb-3" type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        {mode === "register" && (
          <>
            <label className="muted mb-1 block text-[12px]">Display name</label>
            <input className="input mb-3" value={displayName} onChange={(e) => setDisplayName(e.target.value)} />
          </>
        )}
        <label className="muted mb-1 block text-[12px]">Password</label>
        <input className="input mb-4" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} minLength={mode === "register" ? 10 : undefined} value={password} onChange={(e) => setPassword(e.target.value)} required />
        {error && <div className="mb-3 text-[12px]" style={{ color: "var(--color-danger)" }}>{error}</div>}
        <button className="btn btn-primary w-full justify-center" disabled={busy}>
          {busy ? "Working…" : mode === "login" ? "Sign in" : "Register and sign in"}
        </button>
        <button type="button" className="muted mt-3 w-full text-[12px] underline" onClick={() => setMode(mode === "login" ? "register" : "login")}>
          {mode === "login" ? "Create an account" : "I already have an account"}
        </button>
      </form>
    </div>
  );
}
