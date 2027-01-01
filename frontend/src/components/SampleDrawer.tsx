"use client";

import { useState } from "react";
import { CheckCircle, Images, X } from "@phosphor-icons/react";
import type { ModuleType, SampleItem } from "@/lib/types";

interface Props {
  module: ModuleType;
  samples: SampleItem[];
  loadingId: string | null;
  onSelect: (sample: SampleItem) => void;
  onClose: () => void;
}

export function SampleDrawer({ module, samples, loadingId, onSelect, onClose }: Props) {
  const [filter, setFilter] = useState<string>("all");
  const sources = Array.from(new Set(samples.map((s) => s.source)));
  const visible = filter === "all" ? samples : samples.filter((s) => s.source === filter);

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="fixed inset-0 bg-black/50 backdrop-blur-[2px]" onClick={onClose} />
      <div className="relative w-full max-w-md bg-[var(--bg-surface)] border-l border-[var(--border-hairline)] h-full flex flex-col shadow-2xl">
        <div className="px-5 py-4 border-b border-[var(--border-hairline)] flex items-center justify-between">
          <div>
            <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)] flex items-center gap-2">
              <Images size={18} className="text-[var(--accent-primary)]" aria-hidden="true" />
              {module === "kidney" ? "Kidney CT library" : "Spine MRI library"}
            </h2>
            <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
              Select a curated scan to run live inference immediately.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-full border border-[var(--border-hairline)] flex items-center justify-center text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            aria-label="Close sample library"
          >
            <X size={15} />
          </button>
        </div>

        {sources.length > 1 && (
          <div className="px-5 py-2.5 border-b border-[var(--border-hairline)] flex items-center gap-1.5 overflow-x-auto bg-[var(--bg-subtle)]/50">
            {["all", ...sources].map((src) => (
              <button
                key={src}
                type="button"
                onClick={() => setFilter(src)}
                className={`px-3 py-1 rounded-full text-[11.5px] font-medium whitespace-nowrap border transition-colors ${
                  filter === src
                    ? "bg-[var(--bg-surface)] border-[var(--accent-primary)]/50 text-[var(--ink-primary)] shadow-sm"
                    : "border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {src === "all" ? `All (${samples.length})` : src}
              </button>
            ))}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
          {visible.map((s) => {
            const isLoading = loadingId === s.id;
            return (
              <button
                key={s.id}
                type="button"
                disabled={Boolean(loadingId)}
                onClick={() => onSelect(s)}
                className="w-full text-left flex gap-3.5 p-2.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--accent-primary)]/60 hover:shadow-md transition-all group disabled:opacity-60"
              >
                <div className="w-20 h-20 rounded-xl bg-[#06080C] border border-black/20 overflow-hidden shrink-0">
                  <img
                    src={s.image_url}
                    alt={s.title}
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                  />
                </div>
                <div className="min-w-0 flex-1 flex flex-col justify-between py-0.5">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[var(--ink-primary)] truncate">
                        {s.title}
                      </span>
                      {s.has_ground_truth_mask && (
                        <span className="shrink-0 text-[10px] font-mono px-1.5 py-0.5 rounded-full bg-[var(--status-normal-soft)] text-[var(--status-normal)] flex items-center gap-0.5">
                          <CheckCircle size={10} weight="fill" aria-hidden="true" />
                          GT
                        </span>
                      )}
                    </div>
                    <p className="text-[11.5px] text-[var(--ink-secondary)] line-clamp-2 mt-0.5 leading-snug">
                      {s.description}
                    </p>
                  </div>
                  <div className="flex items-center justify-between mt-1.5 text-[10.5px] font-mono text-[var(--ink-muted)]">
                    <span>{s.source}</span>
                    <span className="text-[var(--accent-primary)] font-sans font-semibold text-[11px]">
                      {isLoading ? "Running..." : "Analyze"}
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
