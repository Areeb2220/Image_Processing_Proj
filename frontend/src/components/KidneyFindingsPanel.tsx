"use client";

import { CheckCircle, Crosshair, FilePdf, Ruler } from "@phosphor-icons/react";
import { getPdfReportUrl, severityBadgeClass } from "@/lib/api";
import type { KidneyMeasurements, StudyRecord } from "@/lib/types";
import { ClinicalDisclaimer } from "./ClinicalDisclaimer";
import { ConfidenceRing } from "./ConfidenceRing";

export function KidneyFindingsPanel({ study }: { study: StudyRecord }) {
  const m = study.measurements as KidneyMeasurements;
  const probs = m.class_probabilities || {};
  const gt = m.ground_truth_validation;

  return (
    <div className="space-y-3.5">
      {/* Primary result summary */}
      <div className="studio-card rounded-2xl p-5">
        <div className="flex items-center gap-4">
          <ConfidenceRing
            value={study.confidence * 100}
            label="CONF"
            size={68}
            color={study.severity === "severe" ? "var(--status-severe)" : study.severity === "normal" ? "var(--status-normal)" : "var(--accent-renal)"}
          />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 mb-1">
              <span className="text-[11px] font-medium text-[var(--accent-renal)]">Renal CT analysis</span>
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
            <div className="text-[11px] text-[var(--ink-muted)]">Max diameter</div>
            <div className="font-mono text-[15px] font-semibold text-[var(--ink-primary)] tabular-nums mt-0.5">
              {m.max_diameter_mm > 0 ? `${m.max_diameter_mm.toFixed(1)} mm` : "—"}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--ink-muted)]">Total area</div>
            <div className="font-mono text-[15px] font-semibold text-[var(--ink-primary)] tabular-nums mt-0.5">
              {m.total_area_mm2 > 0 ? `${m.total_area_mm2.toFixed(0)} mm²` : "—"}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--ink-muted)]">Regions</div>
            <div className="font-mono text-[15px] font-semibold text-[var(--ink-primary)] tabular-nums mt-0.5">
              {m.num_regions}
            </div>
          </div>
        </div>

        <div className="mt-3 text-[12px] text-[var(--ink-secondary)] flex items-center gap-1.5">
          <Crosshair size={14} className="text-[var(--accent-renal)] shrink-0" aria-hidden="true" />
          <span>{m.primary_location || "Localizing"}</span>
        </div>
        {m.active_segmentation_pathway && (
          <div className="mt-1.5 text-[10.5px] font-mono text-[var(--ink-muted)]">
            {m.active_segmentation_pathway}
          </div>
        )}
      </div>

      {/* Live GT validation */}
      {gt && (
        <div className="rounded-2xl border border-emerald-500/30 bg-[var(--status-normal-soft)] p-4">
          <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-[var(--status-normal)]">
            <CheckCircle size={15} weight="fill" aria-hidden="true" />
            <span>Verified against {study.source_dataset} ground truth</span>
          </div>
          <div className="grid grid-cols-3 gap-2 mt-3">
            <div className="bg-[var(--bg-surface)] rounded-xl p-2.5 text-center border border-[var(--border-hairline)]">
              <div className="text-[10px] font-mono text-[var(--ink-muted)]">Dice</div>
              <div className="font-mono text-[14px] font-bold text-[var(--status-normal)] tabular-nums">
                {(gt.dice_score * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[var(--bg-surface)] rounded-xl p-2.5 text-center border border-[var(--border-hairline)]">
              <div className="text-[10px] font-mono text-[var(--ink-muted)]">IoU</div>
              <div className="font-mono text-[14px] font-bold text-[var(--status-normal)] tabular-nums">
                {(gt.iou_score * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[var(--bg-surface)] rounded-xl p-2.5 text-center border border-[var(--border-hairline)]">
              <div className="text-[10px] font-mono text-[var(--ink-muted)]">Size err</div>
              <div className="font-mono text-[14px] font-bold text-[var(--status-normal)] tabular-nums">
                {gt.diameter_error_mm.toFixed(2)} mm
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Class probabilities */}
      <div className="studio-card rounded-2xl p-4 space-y-2.5">
        <div className="text-[12px] font-semibold text-[var(--ink-primary)]">
          Classification probabilities
        </div>
        {Object.entries(probs).map(([cls, p]) => {
          const pct = Math.max(0, Math.min(100, p * 100));
          const barColor =
            cls === "Normal" ? "bg-emerald-500" : cls === "Stone" ? "bg-rose-500" : "bg-amber-500";
          return (
            <div key={cls}>
              <div className="flex justify-between text-[12px] mb-1">
                <span className="text-[var(--ink-secondary)]">{cls}</span>
                <span className="font-mono text-[var(--ink-primary)] tabular-nums">{pct.toFixed(1)}%</span>
              </div>
              <div className="h-2 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                <div className={`h-full ${barColor} rounded-full transition-all duration-500`} style={{ width: `${pct}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Segmented regions */}
      {m.regions && m.regions.length > 0 && (
        <div className="studio-card rounded-2xl p-4">
          <div className="text-[12px] font-semibold text-[var(--ink-primary)] mb-2.5 flex items-center gap-1.5">
            <Ruler size={14} className="text-[var(--accent-renal)]" aria-hidden="true" />
            <span>Detected regions ({m.regions.length})</span>
          </div>
          <div className="space-y-2">
            {m.regions.slice(0, 5).map((r) => (
              <div
                key={r.id}
                className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 px-3 py-2.5 flex items-center justify-between gap-2"
              >
                <div className="min-w-0">
                  <div className="text-[12px] font-semibold text-[var(--ink-primary)] truncate">
                    {r.id} · {r.laterality}
                  </div>
                  <div className="font-mono text-[10.5px] text-[var(--ink-muted)] mt-0.5 tabular-nums">
                    {r.area_mm2.toFixed(1)} mm² · ~{r.estimated_hu.toFixed(0)} HU
                  </div>
                </div>
                <div className="text-right shrink-0">
                  <div className="font-mono text-[12.5px] font-bold text-[var(--accent-renal)] tabular-nums">
                    {r.max_diameter_mm.toFixed(1)} mm
                  </div>
                  <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                    {(r.confidence * 100).toFixed(0)}% conf
                  </div>
                </div>
              </div>
            ))}
          </div>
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
