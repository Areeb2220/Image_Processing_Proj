"use client";

import { useState } from "react";
import { FilePdf } from "@phosphor-icons/react";
import { getPdfReportUrl, severityBadgeClass } from "@/lib/api";
import type { SpineMeasurements, StudyRecord } from "@/lib/types";
import { ClinicalDisclaimer } from "./ClinicalDisclaimer";
import { ConfidenceRing } from "./ConfidenceRing";

const DOT_COLOR: Record<string, string> = {
  normal: "bg-emerald-500",
  mild: "bg-sky-500",
  moderate: "bg-amber-500",
  severe: "bg-rose-500",
};

export function SpineFindingsPanel({ study }: { study: StudyRecord }) {
  const m = study.measurements as SpineMeasurements;
  const discs = m.discs || [];
  const [selectedLevel, setSelectedLevel] = useState<string>(
    m.most_affected_level || discs[0]?.level || "L4-L5"
  );
  const active = discs.find((d) => d.level === selectedLevel) || discs[0];

  return (
    <div className="space-y-3.5">
      {/* Primary Summary */}
      <div className="studio-card rounded-2xl p-5">
        <div className="flex items-center gap-4">
          <ConfidenceRing
            value={study.confidence * 100}
            label="CONF"
            size={68}
            color={study.severity === "severe" ? "var(--status-severe)" : "var(--accent-spine)"}
          />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 mb-1">
              <span className="text-[11px] font-medium text-[var(--accent-spine)]">
                Lumbar Spine {m.sequence || "T2"} MRI
              </span>
              <span className={`px-2 py-0.5 rounded-full border text-[10px] font-mono uppercase ${severityBadgeClass(study.severity)}`}>
                {study.severity}
              </span>
            </div>
            <h2 className="font-display text-[17px] font-semibold text-[var(--ink-primary)] leading-snug">
              {study.summary_label}
            </h2>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2.5 mt-4 pt-4 border-t border-[var(--border-hairline)]">
          <div>
            <div className="text-[11px] text-[var(--ink-muted)]">Peak level</div>
            <div className="font-mono text-[14.5px] font-semibold text-[var(--accent-spine)] mt-0.5">
              {m.most_affected_level}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--ink-muted)]">Pfirrmann</div>
            <div className="font-mono text-[14.5px] font-semibold text-[var(--ink-primary)] tabular-nums mt-0.5">
              Grade {m.peak_pfirrmann_grade}/5
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--ink-muted)]">Min canal AP</div>
            <div className="font-mono text-[14.5px] font-semibold text-[var(--ink-primary)] tabular-nums mt-0.5">
              {m.min_canal_ap_mm?.toFixed(1)} mm
            </div>
          </div>
        </div>
      </div>

      {/* Vertical Anatomical Spinal Column Selector */}
      <div className="studio-card rounded-2xl p-4">
        <div className="text-[12px] font-semibold text-[var(--ink-primary)] mb-3">
          Lumbar disc column (select level)
        </div>
        <div className="relative pl-5 space-y-1.5">
          {/* Vertical axis line representing spinal canal */}
          <div className="absolute left-[7px] top-3 bottom-3 w-[2px] bg-[var(--border-strong)] rounded-full" />
          {discs.map((d) => {
            const isActive = d.level === active?.level;
            return (
              <button
                key={d.level}
                type="button"
                onClick={() => setSelectedLevel(d.level)}
                className={`relative w-full text-left px-3 py-2.5 rounded-xl border flex items-center justify-between gap-2 transition-all ${
                  isActive
                    ? "bg-[var(--accent-spine-soft)] border-[var(--accent-spine)]/50 shadow-sm"
                    : "bg-[var(--bg-subtle)]/50 border-[var(--border-hairline)] hover:border-[var(--border-strong)]"
                }`}
              >
                <span
                  className={`absolute -left-[17px] top-1/2 -translate-y-1/2 w-3 h-3 rounded-full ring-2 ring-[var(--bg-surface)] ${
                    DOT_COLOR[d.severity] || "bg-slate-400"
                  }`}
                />
                <div className="flex items-center gap-2.5 min-w-0">
                  <span className="font-mono text-[12px] font-bold text-[var(--ink-primary)] w-12 shrink-0">
                    {d.level}
                  </span>
                  <span className="text-[11.5px] text-[var(--ink-secondary)] truncate">
                    {d.flags.length ? d.flags.join(", ") : "Preserved disc"}
                  </span>
                </div>
                <div className="flex items-center gap-1 shrink-0">
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--ink-primary)]">
                    P{d.pfirrmann_grade}
                  </span>
                  <span className={`font-mono text-[10px] px-1.5 py-0.5 rounded border ${severityBadgeClass(d.severity)}`}>
                    L{d.lee_stenosis_grade}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Selected Level Morphometrics */}
      {active && (
        <div className="studio-card rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="font-display text-[14px] font-semibold text-[var(--ink-primary)]">
              {active.level} measurements
            </span>
            <span className="text-[10.5px] font-mono text-[var(--ink-muted)]">
              {active.lee_label}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            {[
              { k: "Disc height", v: `${active.disc_height_mm.toFixed(1)} mm` },
              { k: "Canal AP diameter", v: `${active.canal_ap_mm.toFixed(1)} mm` },
              { k: "Posterior protrusion", v: `${active.posterior_protrusion_mm.toFixed(1)} mm` },
              { k: "T2 hydration index", v: `${(active.t2_signal_norm * 100).toFixed(0)}%` },
            ].map((item) => (
              <div key={item.k} className="rounded-xl bg-[var(--bg-subtle)]/70 border border-[var(--border-hairline)] p-2.5">
                <div className="text-[10.5px] text-[var(--ink-muted)]">{item.k}</div>
                <div className="font-mono text-[13.5px] font-semibold text-[var(--ink-primary)] tabular-nums mt-0.5">
                  {item.v}
                </div>
              </div>
            ))}
          </div>
          {active.flags.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {active.flags.map((flag) => (
                <span
                  key={flag}
                  className="text-[10.5px] font-medium px-2.5 py-0.5 rounded-full bg-[var(--status-moderate-soft)] text-[var(--status-moderate)] border border-[var(--status-moderate)]/30"
                >
                  {flag}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      <a
        href={getPdfReportUrl(study.id)}
        target="_blank"
        rel="noopener noreferrer"
        className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-xl bg-[var(--accent-primary)] hover:bg-[var(--accent-primary-hover)] text-white font-semibold text-[13px] shadow-sm transition-colors"
      >
        <FilePdf size={17} weight="bold" aria-hidden="true" />
        <span>Download PDF Report</span>
      </a>

      <ClinicalDisclaimer compact />
    </div>
  );
}
