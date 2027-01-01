"use client";

import { useEffect, useState } from "react";
import { BookOpen, Code, Database } from "@phosphor-icons/react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getEvaluationMetrics } from "@/lib/api";

/* eslint-disable @typescript-eslint/no-explicit-any */
export default function EvaluationPage() {
  const [data, setData] = useState<any>(null);
  const [tab, setTab] = useState<"kidney" | "spine" | "papers" | "datasets">("kidney");

  useEffect(() => {
    getEvaluationMetrics()
      .then((d) => setData(d))
      .catch(() => {});
  }, []);

  const kCls = data?.kidney_pipeline?.classifier;
  const kSeg = data?.kidney_pipeline?.segmentation;
  const kssd = data?.kssd2025_reference;
  const spine = data?.spine_pipeline;
  const spider = data?.spider_cohort;
  const papers: any[] = data?.literature_benchmarks || [];
  const datasets: any[] = data?.dataset_registry || [];

  const pfData = spider?.pfirrmann_distribution
    ? Object.entries(spider.pfirrmann_distribution).map(([name, count]) => ({ name, count }))
    : [];

  const pathData = spider?.pathology_prevalence
    ? Object.entries(spider.pathology_prevalence).map(([name, v]: [string, any]) => ({
        name: name.replace("Endplate Defect", "EP Def.").replace("Disc ", ""),
        pct: v.pct,
      }))
    : [];

  const spineTasks = spine?.tasks
    ? Object.entries(spine.tasks).map(([name, v]: [string, any]) => ({ name, ...v }))
    : [];

  return (
    <div className="max-w-[1460px] mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      <header className="border-b border-[var(--border-hairline)] pb-5 flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-bold tracking-[-0.03em] text-[var(--ink-primary)]">
            Model validation and benchmarks
          </h1>
          <p className="text-[13.5px] text-[var(--ink-secondary)] mt-1 max-w-2xl">
            Held-out test metrics across both pipelines, KSSD2025 reference curves, SPIDER cohort distributions, and synthesized peer-reviewed literature.
          </p>
        </div>
        <div className="inline-flex rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1 self-start overflow-x-auto">
          {[
            { id: "kidney", label: "Kidney CT" },
            { id: "spine", label: "Spine MRI" },
            { id: "papers", label: "Papers (4)" },
            { id: "datasets", label: "Datasets & Colab" },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id as any)}
              className={`px-4 py-1.5 rounded-full text-[12.5px] font-medium whitespace-nowrap transition-all ${
                tab === t.id
                  ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm border border-[var(--border-hairline)]"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </header>

      {/* KIDNEY TAB */}
      {tab === "kidney" && (
        <div className="space-y-6">
          <div className="studio-card rounded-3xl p-6 grid grid-cols-2 lg:grid-cols-5 gap-6">
            {[
              { l: "Classifier accuracy", v: kCls ? `${(kCls.accuracy * 100).toFixed(2)}%` : "—" },
              { l: "Macro F1 score", v: kCls ? `${(kCls.f1_macro * 100).toFixed(2)}%` : "—" },
              { l: "Stone Dice (5-fold)", v: kSeg?.kssd2025_subset ? `${(kSeg.kssd2025_subset.dice * 100).toFixed(1)}%` : "—" },
              { l: "Stone median Dice", v: kSeg?.kssd2025_subset?.dice_median ? `${(kSeg.kssd2025_subset.dice_median * 100).toFixed(1)}%` : "—" },
              { l: "Diameter MAE", v: kSeg?.kssd2025_subset ? `${kSeg.kssd2025_subset.diameter_mae_mm} mm` : "—" },
            ].map((x) => (
              <div key={x.l}>
                <div className="text-[11.5px] text-[var(--ink-muted)]">{x.l}</div>
                <div className="font-display text-[26px] font-bold tracking-tight text-[var(--ink-primary)] mt-1 tabular-nums">
                  {x.v}
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="studio-card rounded-3xl p-6">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)]">
                RenalClassifierNet accuracy curve
              </h2>
              <p className="text-[12px] text-[var(--ink-muted)] mb-4">
                De-overlaid grayscale RenSeg-KidneyCT (zero RGB leakage verified).
              </p>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={kCls?.history || []}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <YAxis domain={[0.5, 1]} tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--chart-tooltip-bg)",
                        borderColor: "var(--chart-tooltip-border)",
                        borderRadius: "12px",
                        fontSize: 12,
                        color: "var(--chart-tooltip-ink)",
                      }}
                    />
                    <Line type="monotone" dataKey="train_acc" name="Train Acc" stroke="#94A3B8" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="val_acc" name="Val Acc" stroke="#0D9488" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="studio-card rounded-3xl p-6">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)]">
                AttentionUNet2D tumor segmentation
              </h2>
              <p className="text-[12px] text-[var(--ink-muted)] mb-4">
                CoordConv 3-channel input with Tversky and Focal-BCE loss.
              </p>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={kSeg?.tumor_segmentation?.history || []}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--chart-tooltip-bg)",
                        borderColor: "var(--chart-tooltip-border)",
                        borderRadius: "12px",
                        fontSize: 12,
                        color: "var(--chart-tooltip-ink)",
                      }}
                    />
                    <Line type="monotone" dataKey="val_dice" name="Test Dice" stroke="#D97706" strokeWidth={2.5} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="val_iou" name="Test IoU" stroke="#2563EB" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="studio-card rounded-3xl p-6">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)] mb-4">
                Held-out test confusion matrix (n = {kCls?.split?.test ?? 0})
              </h2>
              {kCls?.confusion_matrix ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-center font-mono text-[13px] border-separate border-spacing-1.5">
                    <thead>
                      <tr className="text-[var(--ink-muted)] text-[11px]">
                        <th className="p-2 text-left font-sans font-medium">Actual \ Predicted</th>
                        {kCls.classes.map((c: string) => (
                          <th key={c} className="p-2">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {kCls.confusion_matrix.map((row: number[], ri: number) => (
                        <tr key={ri}>
                          <td className="p-2 text-left text-[var(--ink-primary)] font-semibold font-sans text-[12.5px]">
                            {kCls.classes[ri]}
                          </td>
                          {row.map((val: number, ci: number) => (
                            <td
                              key={ci}
                              className={`p-3.5 rounded-xl tabular-nums ${
                                ri === ci
                                  ? "bg-[var(--accent-renal)] text-white font-bold shadow-sm"
                                  : val > 0
                                  ? "bg-[var(--status-severe-soft)] text-[var(--status-severe)] font-semibold"
                                  : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                              }`}
                            >
                              {val}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-[var(--ink-muted)] text-[12.5px]">Loading matrix...</div>
              )}
            </div>

            <div className="studio-card rounded-3xl p-6">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)]">
                KSSD2025 FlexUNet reference loss (30 epochs)
              </h2>
              <p className="text-[12px] text-[var(--ink-muted)] mb-4">
                Extracted from the official 512×512 KSSD2025 benchmark archive.
              </p>
              <div className="h-[200px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={kssd?.training_curves || []}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <YAxis tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--chart-tooltip-bg)",
                        borderColor: "var(--chart-tooltip-border)",
                        borderRadius: "12px",
                        fontSize: 12,
                        color: "var(--chart-tooltip-ink)",
                      }}
                    />
                    <Line type="monotone" dataKey="loss" name="Train Loss" stroke="#94A3B8" strokeWidth={1.8} dot={false} />
                    <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#059669" strokeWidth={2.4} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SPINE TAB */}
      {tab === "spine" && (
        <div className="space-y-6">
          <div className="studio-card rounded-3xl p-6 grid grid-cols-2 lg:grid-cols-4 gap-6">
            {[
              { l: "SPIDER patients", v: spider?.num_patients ?? 218 },
              { l: "T1/T2 MRI series", v: spider?.num_series ?? 447 },
              { l: "Graded IVD discs", v: spider?.num_discs ?? 1520 },
              { l: "Patient overlap", v: `${spine?.patient_wise_split?.patient_overlap ?? 0} (strict)` },
            ].map((x) => (
              <div key={x.l}>
                <div className="text-[11.5px] text-[var(--ink-muted)]">{x.l}</div>
                <div className="font-display text-[26px] font-bold tracking-tight text-[var(--accent-spine)] mt-1 tabular-nums">
                  {x.v}
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="studio-card rounded-3xl p-6">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)] mb-4">
                Pfirrmann grade distribution
              </h2>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={pfData}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <YAxis tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--chart-tooltip-bg)",
                        borderColor: "var(--chart-tooltip-border)",
                        borderRadius: "12px",
                        fontSize: 12,
                        color: "var(--chart-tooltip-ink)",
                      }}
                    />
                    <Bar dataKey="count" fill="#2563EB" radius={[8, 8, 2, 2]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="studio-card rounded-3xl p-6">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)] mb-4">
                Pathology prevalence (%)
              </h2>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={pathData} layout="vertical" margin={{ left: 24 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" unit="%" tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <YAxis dataKey="name" type="category" width={92} tick={{ fill: "var(--chart-tick)", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--chart-tooltip-bg)",
                        borderColor: "var(--chart-tooltip-border)",
                        borderRadius: "12px",
                        fontSize: 12,
                        color: "var(--chart-tooltip-ink)",
                      }}
                    />
                    <Bar dataKey="pct" fill="#0D9488" radius={[0, 8, 8, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="studio-card rounded-3xl overflow-hidden">
            <div className="px-6 py-4 border-b border-[var(--border-hairline)]">
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)]">
                Patient-wise validation results (39 held-out patients, 280 discs)
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[13px]">
                <thead className="bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-[11.5px] font-medium">
                  <tr>
                    <th className="py-3 px-6">Task</th>
                    <th className="py-3 px-3">Accuracy</th>
                    <th className="py-3 px-3">Precision</th>
                    <th className="py-3 px-3">Recall</th>
                    <th className="py-3 px-3">Macro F1</th>
                    <th className="py-3 px-6">κw / ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)] font-mono text-[12.5px]">
                  {spineTasks.map((t: any) => (
                    <tr key={t.name}>
                      <td className="py-3 px-6 font-sans font-semibold text-[var(--ink-primary)] capitalize">
                        {t.name.replace("_", " ")}
                      </td>
                      <td className="py-3 px-3 tabular-nums">{(t.accuracy * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3 text-[var(--ink-secondary)] tabular-nums">{(t.precision * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3 text-[var(--ink-secondary)] tabular-nums">{(t.recall * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3 text-[var(--accent-spine)] font-semibold tabular-nums">{(t.f1 * 100).toFixed(1)}%</td>
                      <td className="py-3 px-6 text-[var(--status-normal)] font-semibold tabular-nums">
                        {t.cohen_weighted_kappa != null
                          ? `κw ${t.cohen_weighted_kappa.toFixed(3)}`
                          : t.roc_auc != null
                          ? `AUC ${t.roc_auc.toFixed(3)}`
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* PAPERS TAB */}
      {tab === "papers" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {papers.map((p) => (
            <div key={p.id} className="studio-card rounded-3xl p-6 flex flex-col gap-3.5">
              <div className="flex items-start justify-between gap-2">
                <span className="text-[11px] font-semibold px-2.5 py-1 rounded-full bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]">
                  {p.module}
                </span>
                <BookOpen size={17} className="text-[var(--ink-muted)] shrink-0" aria-hidden="true" />
              </div>
              <h2 className="font-display text-[17px] font-bold text-[var(--ink-primary)] leading-snug">
                {p.title}
              </h2>
              <div className="text-[12px] text-[var(--ink-secondary)]">
                {p.authors} ({p.venue})
              </div>
              <div className="text-[11px] font-mono text-[var(--ink-muted)]">DOI: {p.doi}</div>
              <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 p-4 space-y-2 text-[12px]">
                {Object.entries(p.key_metrics || {}).map(([k, v]: [string, any]) => (
                  <div key={k} className="flex justify-between gap-4">
                    <span className="text-[var(--ink-secondary)]">{k}</span>
                    <span className="font-mono font-semibold text-[var(--ink-primary)] text-right">{v}</span>
                  </div>
                ))}
              </div>
              <p className="text-[12.5px] text-[var(--ink-secondary)] leading-relaxed mt-auto">
                {p.takeaway}
              </p>
            </div>
          ))}
        </div>
      )}

      {/* DATASETS & COLAB TAB */}
      {tab === "datasets" && (
        <div className="space-y-5">
          <div className="studio-card rounded-3xl p-6 flex items-start gap-4 border-[var(--accent-primary)]/30">
            <div className="w-11 h-11 rounded-2xl bg-[var(--accent-primary-soft)] text-[var(--accent-primary)] flex items-center justify-center shrink-0">
              <Code size={22} weight="bold" aria-hidden="true" />
            </div>
            <div>
              <h2 className="font-display text-[17px] font-bold text-[var(--ink-primary)]">
                Google Colab GPU training notebook
              </h2>
              <p className="text-[13px] text-[var(--ink-secondary)] mt-1 leading-relaxed max-w-3xl">
                Includes ready-to-run Kaggle downloads and GPU training pipelines for EfficientNet-B0 (4-class CT Kidney), U-Net++ ResNet34 (KSSD2025), MONAI UNet (SPIDER), and ConvNeXt-Tiny (RSNA 2024 Lumbar Spine).
              </p>
              <code className="mt-3 inline-block font-mono text-[12px] text-[var(--accent-primary)] bg-[var(--bg-subtle)] px-3.5 py-1.5 rounded-xl border border-[var(--border-hairline)]">
                r-scan-ai/notebooks/RSCAN_AI_Complete_Training_Colab.ipynb
              </code>
            </div>
          </div>

          <div className="studio-card rounded-3xl overflow-hidden">
            <div className="px-6 py-4 border-b border-[var(--border-hairline)] flex items-center gap-2">
              <Database size={17} className="text-[var(--accent-primary)]" aria-hidden="true" />
              <h2 className="font-display text-[16px] font-semibold text-[var(--ink-primary)]">
                Dataset registry ({datasets.length} entries)
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[12.5px]">
                <thead className="bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-[11px] font-medium">
                  <tr>
                    <th className="py-3 px-6">Dataset</th>
                    <th className="py-3 px-3">Module</th>
                    <th className="py-3 px-3">Status</th>
                    <th className="py-3 px-3">Source</th>
                    <th className="py-3 px-6">Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {datasets.map((ds) => (
                    <tr key={ds.id}>
                      <td className="py-3.5 px-6 font-semibold text-[var(--ink-primary)]">{ds.name}</td>
                      <td className="py-3.5 px-3 font-mono text-[11px] text-[var(--ink-secondary)] whitespace-nowrap">{ds.module}</td>
                      <td className="py-3.5 px-3 whitespace-nowrap">
                        <span className="px-2.5 py-0.5 rounded-full text-[10.5px] font-medium bg-[var(--status-normal-soft)] text-[var(--status-normal)]">
                          {ds.status}
                        </span>
                      </td>
                      <td className="py-3.5 px-3 font-mono text-[10.5px] text-[var(--ink-muted)] max-w-[230px] truncate">
                        {ds.source_file}
                      </td>
                      <td className="py-3.5 px-6 text-[var(--ink-secondary)]">{ds.role || ds.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
