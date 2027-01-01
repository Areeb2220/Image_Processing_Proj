"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { FilePdf, Printer, Trash } from "@phosphor-icons/react";
import { deleteStudy, getPdfReportUrl, listStudies, severityBadgeClass } from "@/lib/api";
import type { StudyRecord } from "@/lib/types";
import { ClinicalDisclaimer } from "@/components/ClinicalDisclaimer";

export default function ReportsPage() {
  const [studies, setStudies] = useState<StudyRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    listStudies()
      .then((list) => {
        setStudies(list);
        if (list.length > 0) setSelectedId(list[0].id);
      })
      .finally(() => setLoading(false));
  }, []);

  const active = studies.find((s) => s.id === selectedId) || studies[0] || null;

  const onDelete = async (id: string) => {
    await deleteStudy(id);
    const remaining = studies.filter((s) => s.id !== id);
    setStudies(remaining);
    setSelectedId(remaining[0]?.id || null);
  };

  return (
    <div className="max-w-[1460px] mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-[var(--border-hairline)] pb-5 no-print">
        <div>
          <h1 className="font-display text-[30px] font-bold tracking-[-0.03em] text-[var(--ink-primary)]">
            Clinical reports
          </h1>
          <p className="text-[13.5px] text-[var(--ink-secondary)] mt-1">
            Review formatted study reports with paired optical scan plates, measurements, and downloadable PDF output.
          </p>
        </div>
        {active && (
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => window.print()}
              className="h-10 px-4 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-subtle)] text-[13px] font-medium text-[var(--ink-primary)] inline-flex items-center gap-1.5"
            >
              <Printer size={15} aria-hidden="true" />
              Print
            </button>
            <a
              href={getPdfReportUrl(active.id)}
              target="_blank"
              rel="noopener noreferrer"
              className="h-10 px-5 rounded-full bg-[var(--accent-primary)] hover:bg-[var(--accent-primary-hover)] text-white font-semibold text-[13px] inline-flex items-center gap-1.5 shadow-sm"
            >
              <FilePdf size={16} weight="bold" aria-hidden="true" />
              Download PDF
            </a>
          </div>
        )}
      </header>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Archive rail with obsidian scan thumbnails */}
        <aside className="xl:col-span-4 studio-card rounded-3xl overflow-hidden no-print">
          <div className="px-5 py-3.5 border-b border-[var(--border-hairline)] text-[12px] font-semibold text-[var(--ink-primary)]">
            Saved studies ({studies.length})
          </div>
          <div className="divide-y divide-[var(--border-hairline)] max-h-[720px] overflow-y-auto">
            {studies.map((st) => {
              const isSel = st.id === active?.id;
              return (
                <div
                  key={st.id}
                  onClick={() => setSelectedId(st.id)}
                  className={`p-3.5 cursor-pointer transition-colors flex items-center gap-3 ${
                    isSel
                      ? "bg-[var(--accent-primary-soft)]"
                      : "hover:bg-[var(--bg-subtle)]/60"
                  }`}
                >
                  <div className="w-12 h-12 rounded-xl bg-[#06080C] overflow-hidden shrink-0 border border-black/15">
                    <img src={st.original_url} alt={st.id} className="w-full h-full object-cover" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[11px] text-[var(--ink-muted)]">{st.id}</span>
                      <span className={`px-2 py-0.5 rounded-full border text-[9.5px] font-mono uppercase ${severityBadgeClass(st.severity)}`}>
                        {st.severity}
                      </span>
                    </div>
                    <div className="text-[13px] font-semibold text-[var(--ink-primary)] truncate mt-0.5">
                      {st.summary_label}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(st.id);
                    }}
                    className="p-2 text-[var(--ink-muted)] hover:text-[var(--status-severe)] rounded-full"
                    aria-label={`Delete study ${st.id}`}
                  >
                    <Trash size={14} />
                  </button>
                </div>
              );
            })}
            {!loading && studies.length === 0 && (
              <div className="p-8 text-center text-[13px] text-[var(--ink-muted)]">
                No studies archived.{" "}
                <Link href="/viewer" className="text-[var(--accent-primary)] font-medium underline">
                  Run your first scan
                </Link>
                .
              </div>
            )}
          </div>
        </aside>

        {/* Editorial Report Document Plate */}
        <div className="xl:col-span-8">
          {active ? (
            <article className="studio-card rounded-3xl p-6 sm:p-8 space-y-6">
              <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-[var(--border-hairline)]">
                <div>
                  <div className={`text-[12px] font-semibold ${active.module === "kidney" ? "text-[var(--accent-renal)]" : "text-[var(--accent-spine)]"}`}>
                    R-SCAN AI · {active.module === "kidney" ? "Renal CT Report" : "Lumbar Spine MRI Report"}
                  </div>
                  <h2 className="font-display text-[24px] font-bold tracking-[-0.02em] text-[var(--ink-primary)] mt-1">
                    {active.summary_label}
                  </h2>
                </div>
                <div className="text-right font-mono text-[11.5px] text-[var(--ink-muted)]">
                  <div className="text-[var(--ink-primary)] font-bold">{active.id}</div>
                  <div>{active.created_at.slice(0, 19).replace("T", " ")} UTC</div>
                </div>
              </div>

              <dl className="grid grid-cols-2 md:grid-cols-4 gap-4 pb-5 border-b border-[var(--border-hairline)] text-[12.5px]">
                <div>
                  <dt className="text-[11px] text-[var(--ink-muted)]">Patient ID</dt>
                  <dd className="font-mono font-semibold text-[var(--ink-primary)] mt-0.5">{active.patient_id}</dd>
                </div>
                <div>
                  <dt className="text-[11px] text-[var(--ink-muted)]">Age / Sex</dt>
                  <dd className="font-mono font-semibold text-[var(--ink-primary)] mt-0.5">
                    {active.patient_age} / {active.patient_sex}
                  </dd>
                </div>
                <div>
                  <dt className="text-[11px] text-[var(--ink-muted)]">Modality</dt>
                  <dd className="font-medium text-[var(--ink-primary)] mt-0.5 truncate">{active.modality}</dd>
                </div>
                <div>
                  <dt className="text-[11px] text-[var(--ink-muted)]">Calibration</dt>
                  <dd className="font-mono font-semibold text-[var(--ink-primary)] mt-0.5 tabular-nums">
                    {active.pixel_spacing_mm?.toFixed(3)} mm/px
                  </dd>
                </div>
              </dl>

              {/* Jet-black optical plates */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <figure className="obsidian-lightbox rounded-2xl p-3 text-center">
                  <img
                    src={active.original_url}
                    alt="Original scan"
                    className="max-h-[290px] w-auto mx-auto object-contain rounded-lg"
                  />
                  <figcaption className="text-[11px] font-mono text-slate-400 mt-2.5">
                    Original input scan
                  </figcaption>
                </figure>
                <figure className="obsidian-lightbox rounded-2xl p-3 text-center">
                  <div className="relative inline-block">
                    <img
                      src={active.original_url}
                      alt="AI overlay base"
                      className="max-h-[290px] w-auto mx-auto object-contain block rounded-lg"
                    />
                    {active.overlay_url && (
                      <img
                        src={active.overlay_url}
                        alt="AI overlay mask"
                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                      />
                    )}
                  </div>
                  <figcaption className="text-[11px] font-mono text-sky-300 mt-2.5">
                    AI segmentation and localization overlay
                  </figcaption>
                </figure>
              </div>

              <div>
                <h3 className="font-display text-[15px] font-semibold text-[var(--ink-primary)] mb-3">
                  Findings and quantitative measurements
                </h3>
                <div className="overflow-x-auto rounded-2xl border border-[var(--border-hairline)]">
                  <table className="w-full text-left text-[12.5px]">
                    <thead className="bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-[11px] font-medium">
                      <tr>
                        <th className="py-2.5 px-3.5">Region</th>
                        <th className="py-2.5 px-3">Finding</th>
                        <th className="py-2.5 px-3">Severity</th>
                        <th className="py-2.5 px-3">Conf.</th>
                        <th className="py-2.5 px-3.5">Detail</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-hairline)]">
                      {active.findings.map((f, i) => (
                        <tr key={i}>
                          <td className="py-2.5 px-3.5 font-mono text-[11.5px] font-semibold text-[var(--ink-primary)] whitespace-nowrap">
                            {f.label}
                          </td>
                          <td className="py-2.5 px-3 text-[var(--ink-primary)]">{f.title}</td>
                          <td className="py-2.5 px-3">
                            <span className={`px-2 py-0.5 rounded-full border text-[9.5px] font-mono uppercase ${severityBadgeClass(f.severity)}`}>
                              {f.severity}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 font-mono text-[var(--ink-secondary)] tabular-nums">
                            {(f.confidence * 100).toFixed(0)}%
                          </td>
                          <td className="py-2.5 px-3.5 text-[var(--ink-secondary)] text-[11.5px]">{f.detail}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="text-[11.5px] font-mono text-[var(--ink-muted)] bg-[var(--bg-subtle)] border border-[var(--border-hairline)] rounded-xl px-4 py-2.5">
                Model: <span className="text-[var(--ink-primary)]">{active.model_version}</span> · Source:{" "}
                <span className="text-[var(--ink-primary)]">{active.source_dataset}</span> · Calibration:{" "}
                <span className="text-[var(--ink-primary)]">{active.calibration_source}</span>
              </div>

              <ClinicalDisclaimer />
            </article>
          ) : (
            <div className="studio-card rounded-3xl p-14 text-center text-[var(--ink-muted)]">
              Select an archived study to preview its formatted report.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
