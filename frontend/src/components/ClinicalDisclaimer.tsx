import { ShieldWarning } from "@phosphor-icons/react";

export function ClinicalDisclaimer({ compact = false }: { compact?: boolean }) {
  return (
    <div
      className={`rounded-2xl border border-[var(--status-severe)]/25 bg-[var(--status-severe-soft)] text-[var(--ink-primary)] flex items-start gap-2.5 ${
        compact ? "px-3.5 py-2.5 text-[11px]" : "px-4 py-3 text-[12px]"
      }`}
      role="note"
    >
      <ShieldWarning
        size={17}
        weight="fill"
        className="text-[var(--status-severe)] shrink-0 mt-0.5"
        aria-hidden="true"
      />
      <p className="leading-relaxed text-[var(--ink-secondary)]">
        <span className="font-semibold text-[var(--ink-primary)]">Research decision-support only.</span>{" "}
        Automated detections, segmentation overlays, and severity grades are produced for academic evaluation and are not a clinical diagnosis. Independent radiologist confirmation is required.
      </p>
    </div>
  );
}
