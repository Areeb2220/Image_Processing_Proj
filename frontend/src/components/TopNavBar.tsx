"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { List, Moon, Sun, X } from "@phosphor-icons/react";
import { getHealth } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Overview", match: (p: string) => p === "/" },
  { href: "/viewer", label: "Diagnostic Viewer", match: (p: string) => p.startsWith("/viewer") },
  { href: "/reports", label: "Reports", match: (p: string) => p.startsWith("/reports") },
  { href: "/evaluation", label: "Validation", match: (p: string) => p.startsWith("/evaluation") },
];

function BrandAperture() {
  return (
    <svg
      width="30"
      height="30"
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect width="32" height="32" rx="8" fill="#0B1220" />
      <circle cx="16" cy="16" r="8.5" stroke="#38BDF8" strokeWidth="1.5" strokeOpacity="0.45" />
      <path d="M9 16H12.5L14.2 11.5L17.4 20.5L19.4 16H23" stroke="#FFFFFF" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="24" cy="8" r="2" fill="#14B8A6" />
    </svg>
  );
}

export function TopNavBar() {
  const pathname = usePathname();
  const [menuOpen, setMenuOpen] = useState(false);
  const [theme, setTheme] = useState<"porcelain" | "darkroom">("porcelain");
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    const saved = document.documentElement.getAttribute("data-theme");
    if (saved === "darkroom") setTheme("darkroom");

    let active = true;
    getHealth()
      .then((h) => {
        if (active) setOnline(h.status === "ok");
      })
      .catch(() => {
        if (active) setOnline(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const toggleTheme = () => {
    const next = theme === "porcelain" ? "darkroom" : "porcelain";
    setTheme(next);
    try {
      localStorage.setItem("rscan-theme", next);
    } catch {
      /* ignore */
    }
    if (next === "darkroom") {
      document.documentElement.setAttribute("data-theme", "darkroom");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
  };

  return (
    <header className="sticky top-0 z-40 h-16 w-full border-b border-[var(--border-hairline)] bg-[var(--bg-glass)] backdrop-blur-xl no-print">
      <div className="max-w-[1460px] mx-auto h-full px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
        {/* Brand mark */}
        <Link href="/" className="flex items-center gap-2.5 group shrink-0">
          <BrandAperture />
          <div className="leading-none">
            <div className="font-display text-[15px] font-bold tracking-[-0.02em] text-[var(--ink-primary)]">
              R-SCAN <span className="text-[var(--accent-primary)]">AI</span>
            </div>
            <div className="text-[10.5px] text-[var(--ink-muted)] mt-0.5 hidden sm:block">
              Renal &amp; Spinal Imaging
            </div>
          </div>
        </Link>

        {/* Centered Pill Navigation (Desktop) */}
        <nav
          aria-label="Primary navigation"
          className="hidden md:flex items-center gap-1 p-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/80"
        >
          {NAV_ITEMS.map((item) => {
            const active = item.match(pathname);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`px-4 py-1.5 rounded-full text-[13px] font-medium transition-all ${
                  active
                    ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm border border-[var(--border-hairline)]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        {/* Right Controls */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div
            className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11.5px] font-medium text-[var(--ink-secondary)]"
            title="Live FastAPI AI Backend Status"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                online === null
                  ? "bg-slate-400"
                  : online
                  ? "bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.6)]"
                  : "bg-rose-500"
              }`}
            />
            <span>{online === null ? "Syncing" : online ? "Engines Ready" : "Offline"}</span>
          </div>

          <button
            type="button"
            onClick={toggleTheme}
            className="h-9 px-3 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] text-[12px] font-medium text-[var(--ink-primary)] flex items-center gap-1.5 transition-colors"
            aria-label={theme === "porcelain" ? "Switch to Darkroom reading mode" : "Switch to Porcelain studio mode"}
          >
            {theme === "porcelain" ? (
              <>
                <Moon size={14} weight="bold" aria-hidden="true" />
                <span className="hidden lg:inline">Darkroom</span>
              </>
            ) : (
              <>
                <Sun size={14} weight="bold" className="text-amber-400" aria-hidden="true" />
                <span className="hidden lg:inline">Porcelain</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            className="md:hidden h-9 w-9 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] flex items-center justify-center text-[var(--ink-primary)]"
            aria-label="Toggle navigation menu"
          >
            {menuOpen ? <X size={17} /> : <List size={17} />}
          </button>
        </div>
      </div>

      {/* Mobile Dropdown Sheet */}
      {menuOpen && (
        <div className="md:hidden border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3 space-y-1 shadow-xl">
          {NAV_ITEMS.map((item) => {
            const active = item.match(pathname);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMenuOpen(false)}
                className={`block px-3.5 py-2.5 rounded-xl text-[14px] font-medium ${
                  active
                    ? "bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </div>
      )}
    </header>
  );
}
