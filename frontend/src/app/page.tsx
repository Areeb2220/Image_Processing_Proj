"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import gsap from "gsap";
import { ArrowUpRight, FilePdf, Scan, Stack } from "@phosphor-icons/react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getDashboardSummary, getPdfReportUrl, getSamples, severityBadgeClass } from "@/lib/api";
import type { DashboardSummary, SampleItem } from "@/lib/types";
import { ClinicalDisclaimer } from "@/components/ClinicalDisclaimer";
import { HeroDiagnosticShowcase } from "@/components/HeroDiagnosticShowcase";
import { SpotlightCard } from "@/components/SpotlightCard";

export default function DashboardPage() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [samples, setSamples] = useState<{ kidney: SampleItem[]; spine: SampleItem[] }>({
    kidney: [],
    spine: [],
  });
  const [error, setError] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    getDashboardSummary()
      .then((d) => setData(d))
      .catch((e: Error) => setError(e.message));
    getSamples()
      .then((s) => setSamples(s))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!rootRef.current) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const ctx = gsap.context(() => {
      gsap.from(".hero-enter", {
        y: 16,
        opacity: 0,
        duration: 0.55,
        stagger: 0.08,
        ease: "power3.out",
        clearProps: "transform,opacity",
      });
    }, rootRef);
    return () => ctx.revert();
  }, []);

  const kidneyThumbs = samples.kidney.slice(0, 3);
  const spineThumbs = samples.spine.slice(0, 3);

  return (
    <div ref={rootRef} className="max-w-[1460px] mx-auto px-4 sm:px-6 lg:px-8 py-8 lg:py-10 space-y-12">
      {/* ── Asymmetric 12-Col Hero Stage ── */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-center">
        <div className="lg:col-span-5 space-y-6 hero-enter">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[12px] font-medium text-[var(--ink-secondary)] shadow-sm">
            <span className="w-2 h-2 rounded-full bg-[var(--accent-renal)]" />
            <span>Dual-pipeline radiology workstation</span>
          </div>

          <h1 className="font-display text-[36px] sm:text-[44px] lg:text-[48px] font-bold tracking-[-0.035em] leading-[1.06] text-[var(--ink-primary)]">
            Precision renal and spinal imaging intelligence
          </h1>

          <p className="text-[15.5px] leading-relaxed text-[var(--ink-secondary)] max-w-lg">
            Upload CT scans or sagittal lumbar MRIs for isolated lesion segmentation, calibrated millimeter measurements, disc-level grading, and instant clinical PDF reports.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              href="/viewer?module=kidney"
              className="h-11 px-5 rounded-full bg-[var(--accent-primary)] hover:bg-[var(--accent-primary-hover)] text-white font-semibold text-[13.5px] inline-flex items-center gap-2 shadow-sm transition-colors"
            >
              <Scan size={16} weight="bold" aria-hidden="true" />
              <span>Analyze Kidney CT</span>
            </Link>
            <Link
              href="/viewer?module=spine"
              className="h-11 px-5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-subtle)] text-[var(--ink-primary)] font-semibold text-[13.5px] inline-flex items-center gap-2 transition-colors"
            >
              <Stack size={16} weight="bold" aria-hidden="true" />
              <span>Analyze Spine MRI</span>
            </Link>
          </div>

          {/* Architectural hairline validation ledger (no box soup) */}
          <dl className="grid grid-cols-3 gap-4 pt-6 border-t border-[var(--border-hairline)]">
            <div>
              <dt className="text-[11.5px] text-[var(--ink-muted)]">Renal CT accuracy</dt>
              <dd className="font-display text-[22px] font-bold tracking-tight text-[var(--ink-primary)] tabular-nums mt-0.5">
                {data?.models.kidney.classifier_accuracy != null
                  ? `${(data.models.kidney.classifier_accuracy * 100).toFixed(1)}%`
                  : "99.3%"}
              </dd>
            </div>
            <div>
              <dt className="text-[11.5px] text-[var(--ink-muted)]">Stone Dice (CV)</dt>
              <dd className="font-display text-[22px] font-bold tracking-tight text-[var(--accent-renal)] tabular-nums mt-0.5">
                {data?.models.kidney.segmenter_dice != null
                  ? `${(data.models.kidney.segmenter_dice * 100).toFixed(1)}%`
                  : "85.9%"}
              </dd>
            </div>
            <div>
              <dt className="text-[11.5px] text-[var(--ink-muted)]">Stenosis κw</dt>
              <dd className="font-display text-[22px] font-bold tracking-tight text-[var(--accent-spine)] tabular-nums mt-0.5">
                {data?.models.spine.lee_kappa != null
                  ? data.models.spine.lee_kappa.toFixed(2)
                  : "0.94"}
              </dd>
            </div>
          </dl>
        </div>

        <div className="lg:col-span-7 hero-enter">
          <HeroDiagnosticShowcase studies={data?.recent_studies || []} />
        </div>
      </section>

      {error && (
        <div className="rounded-2xl border border-[var(--status-severe)]/30 bg-[var(--status-severe-soft)] p-4 text-[13px] text-[var(--ink-primary)]">
          Could not reach the FastAPI backend ({error}). Start it with <code className="font-mono">./start.sh</code> and refresh.
        </div>
      )}

      {/* ── Visual Modality Studio Cards (Real Clickable Scan Strips) ── */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Renal CT Card */}
        <SpotlightCard className="rounded-3xl p-6 sm:p-7 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--accent-renal-soft)] text-[var(--accent-renal)] text-[12px] font-semibold">
                Kidney CT Studio
              </span>
              <span className="text-[11.5px] font-mono text-[var(--ink-muted)] tabular-nums">
                {data?.totals.kidney_scans ?? 0} saved scans
              </span>
            </div>

            <h2 className="font-display text-[22px] font-bold tracking-[-0.02em] text-[var(--ink-primary)] mt-4">
              Stone and carcinoma segmentation
            </h2>
            <p className="text-[13.5px] text-[var(--ink-secondary)] mt-1.5 leading-relaxed">
              De-overlaid grayscale classification paired with a full-512px KSSD2025 stone detector and CoordConv Attention U-Net for renal masses.
            </p>

            {/* Real Clickable Sample Thumbnails */}
            <div className="mt-5">
              <div className="text-[11.5px] font-medium text-[var(--ink-muted)] mb-2.5">
                Launch a validated CT case instantly
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                {kidneyThumbs.map((s) => (
                  <Link
                    key={s.id}
                    href={`/viewer?module=kidney&sample=${encodeURIComponent(s.id)}`}
                    className="group relative rounded-2xl overflow-hidden bg-[#06080C] aspect-[4/3] border border-black/15"
                  >
                    <img
                      src={s.image_url}
                      alt={s.title}
                      className="w-full h-full object-cover opacity-90 group-hover:scale-105 group-hover:opacity-100 transition-all duration-300"
                    />
                    <div className="absolute inset-x-0 bottom-0 p-2 bg-gradient-to-t from-black/85 to-transparent">
                      <div className="text-[10.5px] font-medium text-white truncate">
                        {s.ground_truth_label}
                      </div>
                      <div className="text-[9.5px] font-mono text-teal-300">{s.source}</div>
                    </div>
                  </Link>
                ))}
              </div>
            </div>
          </div>

          <div className="mt-6 pt-4 border-t border-[var(--border-hairline)] flex items-center justify-between text-[13px]">
            <span className="text-[var(--ink-muted)] font-mono text-[11.5px]">DICOM · NIfTI · PNG/JPG</span>
            <Link
              href="/viewer?module=kidney"
              className="font-semibold text-[var(--accent-renal)] hover:underline underline-offset-4 inline-flex items-center gap-1"
            >
              Open CT viewer
              <ArrowUpRight size={15} weight="bold" aria-hidden="true" />
            </Link>
          </div>
        </SpotlightCard>

        {/* Spine MRI Card */}
        <SpotlightCard className="rounded-3xl p-6 sm:p-7 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--accent-spine-soft)] text-[var(--accent-spine)] text-[12px] font-semibold">
                Spine MRI Studio
              </span>
              <span className="text-[11.5px] font-mono text-[var(--ink-muted)] tabular-nums">
                {data?.totals.spine_scans ?? 0} saved scans
              </span>
            </div>

            <h2 className="font-display text-[22px] font-bold tracking-[-0.02em] text-[var(--ink-primary)] mt-4">
              Lumbar disc and stenosis grading
            </h2>
            <p className="text-[13.5px] text-[var(--ink-secondary)] mt-1.5 leading-relaxed">
              Automatically snaps L1-L2 through L5-S1 disc gaps on sagittal MRI, measuring canal narrowing, Pfirrmann hydration, and Lee stenosis grades.
            </p>

            {/* Real Clickable Sample Thumbnails */}
            <div className="mt-5">
              <div className="text-[11.5px] font-medium text-[var(--ink-muted)] mb-2.5">
                Launch a lumbar MRI case instantly
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                {spineThumbs.map((s) => (
                  <Link
                    key={s.id}
                    href={`/viewer?module=spine&sample=${encodeURIComponent(s.id)}`}
                    className="group relative rounded-2xl overflow-hidden bg-[#06080C] aspect-[4/3] border border-black/15"
                  >
                    <img
                      src={s.image_url}
                      alt={s.title}
                      className="w-full h-full object-cover opacity-90 group-hover:scale-105 group-hover:opacity-100 transition-all duration-300"
                    />
                    <div className="absolute inset-x-0 bottom-0 p-2 bg-gradient-to-t from-black/85 to-transparent">
                      <div className="text-[10.5px] font-medium text-white truncate">
                        {s.ground_truth_label}
                      </div>
                      <div className="text-[9.5px] font-mono text-sky-300">Sagittal T2</div>
                    </div>
                  </Link>
                ))}
              </div>
            </div>
          </div>

          <div className="mt-6 pt-4 border-t border-[var(--border-hairline)] flex items-center justify-between text-[13px]">
            <span className="text-[var(--ink-muted)] font-mono text-[11.5px]">
              {data?.models.spine.cohort_discs ?? 1520} SPIDER discs
            </span>
            <Link
              href="/viewer?module=spine"
              className="font-semibold text-[var(--accent-spine)] hover:underline underline-offset-4 inline-flex items-center gap-1"
            >
              Open MRI viewer
              <ArrowUpRight size={15} weight="bold" aria-hidden="true" />
            </Link>
          </div>
        </SpotlightCard>
      </section>

      {/* ── Visual Worklist + Severity Breakdown ── */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-8 studio-card rounded-3xl overflow-hidden">
          <div className="px-6 py-4 border-b border-[var(--border-hairline)] flex items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-[17px] font-semibold text-[var(--ink-primary)]">
                Recent diagnostic studies
              </h2>
              <p className="text-[12.5px] text-[var(--ink-muted)]">
                {data?.totals.total_scans ?? 0} persisted analyses with instant inspection and PDF export
              </p>
            </div>
            <Link
              href="/reports"
              className="text-[12.5px] font-semibold text-[var(--accent-primary)] hover:underline underline-offset-4 shrink-0"
            >
              View all reports
            </Link>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-[13px]">
              <thead className="bg-[var(--bg-subtle)]/70 text-[var(--ink-muted)] text-[11.5px] font-medium border-b border-[var(--border-hairline)]">
                <tr>
                  <th className="py-3 pl-6 pr-3">Scan</th>
                  <th className="py-3 px-3">Finding</th>
                  <th className="py-3 px-3">Severity</th>
                  <th className="py-3 px-3">Confidence</th>
                  <th className="py-3 pl-3 pr-6 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {(data?.recent_studies || []).map((st) => (
                  <tr key={st.id} className="hover:bg-[var(--bg-subtle)]/50 transition-colors">
                    <td className="py-3 pl-6 pr-3">
                      <div className="flex items-center gap-3">
                        <div className="w-11 h-11 rounded-xl bg-[#06080C] overflow-hidden shrink-0 border border-black/15">
                          <img
                            src={st.original_url}
                            alt={st.id}
                            className="w-full h-full object-cover"
                          />
                        </div>
                        <div className="leading-tight">
                          <div className="font-mono text-[12px] font-semibold text-[var(--ink-primary)]">
                            {st.id}
                          </div>
                          <div className="text-[11px] text-[var(--ink-muted)] mt-0.5">
                            {st.module === "kidney" ? "Kidney CT" : "Spine MRI"}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-3 font-medium text-[var(--ink-primary)] max-w-[260px] truncate">
                      {st.summary_label}
                    </td>
                    <td className="py-3 px-3 whitespace-nowrap">
                      <span className={`px-2.5 py-0.5 rounded-full border text-[10.5px] font-mono uppercase ${severityBadgeClass(st.severity)}`}>
                        {st.severity}
                      </span>
                    </td>
                    <td className="py-3 px-3 font-mono text-[12px] text-[var(--ink-secondary)] tabular-nums">
                      {(st.confidence * 100).toFixed(0)}%
                    </td>
                    <td className="py-3 pl-3 pr-6 text-right whitespace-nowrap space-x-3">
                      <Link
                        href={`/viewer?study=${st.id}`}
                        className="text-[12.5px] font-medium text-[var(--ink-primary)] hover:text-[var(--accent-primary)]"
                      >
                        Inspect
                      </Link>
                      <a
                        href={getPdfReportUrl(st.id)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-[12.5px] font-semibold text-[var(--accent-primary)] hover:underline underline-offset-4"
                      >
                        <FilePdf size={14} weight="bold" aria-hidden="true" />
                        PDF
                      </a>
                    </td>
                  </tr>
                ))}
                {data && data.recent_studies.length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-12 text-center text-[var(--ink-muted)]">
                      No studies yet. Select a sample above or upload a scan in the Diagnostic Viewer.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-4 studio-card rounded-3xl p-6 flex flex-col">
          <h2 className="font-display text-[17px] font-semibold text-[var(--ink-primary)]">
            Severity profile
          </h2>
          <p className="text-[12.5px] text-[var(--ink-muted)] mt-0.5 mb-5">
            Distribution across {data?.totals.total_scans ?? 0} analyzed cases
          </p>
          <div className="h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data?.severity_distribution || []}
                margin={{ top: 8, right: 4, left: -24, bottom: 0 }}
              >
                <XAxis
                  dataKey="name"
                  tick={{ fill: "var(--chart-tick)", fontSize: 11.5 }}
                  axisLine={{ stroke: "var(--chart-grid)" }}
                  tickLine={false}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fill: "var(--chart-tick)", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: "var(--bg-subtle)" }}
                  contentStyle={{
                    backgroundColor: "var(--chart-tooltip-bg)",
                    borderColor: "var(--chart-tooltip-border)",
                    borderRadius: "12px",
                    fontSize: 12,
                    color: "var(--chart-tooltip-ink)",
                  }}
                />
                <Bar dataKey="count" radius={[8, 8, 2, 2]}>
                  {(data?.severity_distribution || []).map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <Link
            href="/evaluation"
            className="mt-5 pt-4 border-t border-[var(--border-hairline)] text-[13px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] flex items-center justify-between"
          >
            <span>Open validation &amp; papers</span>
            <ArrowUpRight size={15} aria-hidden="true" />
          </Link>
        </div>
      </section>

      <ClinicalDisclaimer />
    </div>
  );
}
