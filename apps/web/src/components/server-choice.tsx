"use client";

import { hostedApiUrl } from "@/lib/api";

// Hosted API or a server the user runs themselves (docs/local-server.md); value is the URL to use
export function ServerChoice({ value, onChange }: { value: string; onChange: (url: string) => void }) {
  const ownServer = !hostedApiUrl || value !== hostedApiUrl;
  return (
    <div className="mb-3">
      <label className="muted mb-1 block text-[12px]">Server</label>
      <div className="mb-2 flex gap-3 text-[12px]">
        {hostedApiUrl && (
          <label className="flex items-center gap-1">
            <input type="radio" checked={!ownServer} onChange={() => onChange(hostedApiUrl)} />
            Hosted
          </label>
        )}
        <label className="flex items-center gap-1">
          <input type="radio" checked={ownServer} onChange={() => onChange(ownServer ? value : "")} />
          My own server
        </label>
      </div>
      {ownServer ? (
        <input className="input mono" type="url" placeholder="http://localhost:8000" value={value} onChange={(e) => onChange(e.target.value)} required />
      ) : (
        <div className="muted mono text-[12px]">{hostedApiUrl}</div>
      )}
    </div>
  );
}
