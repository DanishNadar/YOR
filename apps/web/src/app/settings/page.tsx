"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { ServerChoice } from "@/components/server-choice";
import { PageHeader } from "@/components/shell";
import { api, apiBaseUrl, saveApiUrl, tokenStore } from "@/lib/api";

export default function SettingsPage() {
  const router = useRouter();
  const [apiUrl, setApiUrl] = useState(apiBaseUrl);
  const me = useQuery({ queryKey: ["me"], queryFn: async () => unwrap(await api.GET("/auth/me")) });
  const consent = useMutation({
    mutationFn: async (trainingConsent: boolean) => unwrap(await api.PATCH("/auth/me/consent", { body: { trainingConsent } })),
    onSuccess: () => me.refetch(),
  });
  const deleteAccount = useMutation({
    mutationFn: async () => {
      await api.DELETE("/auth/me");
      tokenStore.clear();
    },
    onSuccess: () => router.replace("/login"),
  });

  async function logout() {
    const refreshToken = tokenStore.getRefreshToken();
    if (refreshToken) await api.POST("/auth/logout", { body: { refreshToken } });
    tokenStore.clear();
    router.replace("/login");
  }

  function saveServer() {
    saveApiUrl(apiUrl);
    window.location.reload();
  }

  return (
    <div>
      <PageHeader title="Settings" />
      <div className="flex max-w-2xl flex-col gap-4 p-6">
        <div className="panel">
          <div className="panel-header">Account</div>
          <div className="p-3 text-[13px]">
            {me.data && (
              <div className="mb-3">
                <div>{me.data.displayName ?? me.data.email}</div>
                <div className="muted text-[12px]">{me.data.email} · since {new Date(me.data.createdAt).toLocaleDateString()}</div>
              </div>
            )}
            <button className="btn" onClick={logout}>Sign out</button>
          </div>
        </div>
        <div className="panel">
          <div className="panel-header">Privacy</div>
          <div className="flex flex-col gap-3 p-3 text-[13px]">
            <label className="flex items-start gap-2">
              <input type="checkbox" className="mt-1" checked={me.data?.trainingConsent ?? false} disabled={!me.data || consent.isPending} onChange={(e) => consent.mutate(e.target.checked)} />
              <span>
                Allow my uploads to be used for model training
                <span className="muted block text-[12px]">Off by default. Observations are never used for training and are never sent to external services without this explicit consent. Facial processing is for geometric reconstruction only, not identity recognition.</span>
              </span>
            </label>
            <div>
              <button className="btn" style={{ color: "var(--color-danger)" }} disabled={deleteAccount.isPending} onClick={() => confirm("Permanently delete your account, all projects, observations and reconstructions?") && deleteAccount.mutate()}>
                Delete account and all data
              </button>
            </div>
          </div>
        </div>
        <div className="panel">
          <div className="panel-header">Server</div>
          <div className="p-3">
            <ServerChoice value={apiUrl} onChange={setApiUrl} />
            <div className="muted mb-2 text-[12px]">Your account and projects live on the server you sign in to; switching servers signs you in there separately.</div>
            <button className="btn" onClick={saveServer} disabled={!apiUrl.trim()}>Save</button>
          </div>
        </div>
      </div>
    </div>
  );
}
