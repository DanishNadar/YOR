"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { useTheme } from "./providers";

const navigation = [
  { href: "/", label: "Dashboard" },
  { href: "/new", label: "New Reconstruction" },
  { href: "/projects", label: "Projects" },
  { href: "/research", label: "Research" },
  { href: "/models", label: "Model Registry" },
  { href: "/settings", label: "Settings" },
];

export function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const { theme, toggle } = useTheme();
  if (pathname === "/login") return <>{children}</>;
  return (
    <div className="flex h-screen overflow-hidden">
      <aside className="flex w-52 shrink-0 flex-col border-r" style={{ borderColor: "var(--border)", background: "var(--surface-1)" }}>
        <div className="px-4 py-4">
          <div className="mono text-sm font-semibold tracking-wider">YOR</div>
          <div className="muted text-[11px]">Your Only Reconstruction</div>
        </div>
        <nav className="flex flex-1 flex-col gap-0.5 px-2">
          {navigation.map((item) => {
            const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link key={item.href} href={item.href} className="rounded px-3 py-1.5 text-[13px]" style={{ background: active ? "var(--surface-3)" : undefined, color: active ? "var(--text)" : "var(--text-muted)" }}>
                {item.label}
              </Link>
            );
          })}
        </nav>
        <button className="btn m-3 justify-center" onClick={toggle}>
          {theme === "dark" ? "Light theme" : "Dark theme"}
        </button>
      </aside>
      <main className="flex-1 overflow-auto">{children}</main>
    </div>
  );
}

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: ReactNode }) {
  return (
    <div className="flex items-end justify-between border-b px-6 py-4" style={{ borderColor: "var(--border)" }}>
      <div>
        <h1 className="text-lg font-semibold">{title}</h1>
        {subtitle && <p className="muted text-[13px]">{subtitle}</p>}
      </div>
      <div className="flex gap-2">{actions}</div>
    </div>
  );
}

export function StatusTag({ status }: { status: string }) {
  const colors: Record<string, string> = { completed: "var(--color-ok)", running: "var(--color-accent)", queued: "var(--text-muted)", failed: "var(--color-danger)", cancelled: "var(--color-amber)" };
  return (
    <span className="tag" style={{ color: colors[status] ?? "var(--text-muted)", borderColor: colors[status] ?? "var(--border)" }}>
      {status}
    </span>
  );
}
