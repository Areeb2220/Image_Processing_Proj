import type { DashboardSummary, ModuleType, SampleItem, StudyRecord } from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, { cache: "no-store", ...init });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || err.message || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function getHealth() {
  return fetchJson<{
    status: string;
    models: {
      kidney_classifier_ready: boolean;
      kidney_segmenter_ready: boolean;
      spine_grader_ready: boolean;
    };
  }>("/api/health");
}

export async function getDashboardSummary(): Promise<DashboardSummary> {
  return fetchJson<DashboardSummary>("/api/dashboard/summary");
}

export async function getSamples(): Promise<{ kidney: SampleItem[]; spine: SampleItem[] }> {
  return fetchJson<{ kidney: SampleItem[]; spine: SampleItem[] }>("/api/samples");
}

export async function listStudies(module?: ModuleType): Promise<StudyRecord[]> {
  const q = module ? `?module=${module}` : "";
  const data = await fetchJson<{ studies: StudyRecord[] }>(`/api/studies${q}`);
  return data.studies;
}

export async function getStudy(id: string): Promise<StudyRecord> {
  return fetchJson<StudyRecord>(`/api/studies/${encodeURIComponent(id)}`);
}

export async function deleteStudy(id: string): Promise<{ deleted: boolean }> {
  return fetchJson<{ deleted: boolean }>(`/api/studies/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export async function analyzeKidney(form: FormData): Promise<StudyRecord> {
  return fetchJson<StudyRecord>("/api/analyze/kidney", { method: "POST", body: form });
}

export async function analyzeSpine(form: FormData): Promise<StudyRecord> {
  return fetchJson<StudyRecord>("/api/analyze/spine", { method: "POST", body: form });
}

export async function getEvaluationMetrics(): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>("/api/evaluation/metrics");
}

export function getPdfReportUrl(studyId: string): string {
  return `/api/studies/${encodeURIComponent(studyId)}/report.pdf`;
}

export function severityBadgeClass(severity: string): string {
  switch (severity) {
    case "normal":
      return "bg-[var(--status-normal-soft)] text-[var(--status-normal)] border-[var(--status-normal)]/30";
    case "mild":
      return "bg-[var(--status-mild-soft)] text-[var(--status-mild)] border-[var(--status-mild)]/30";
    case "moderate":
      return "bg-[var(--status-moderate-soft)] text-[var(--status-moderate)] border-[var(--status-moderate)]/30";
    case "severe":
      return "bg-[var(--status-severe-soft)] text-[var(--status-severe)] border-[var(--status-severe)]/30";
    default:
      return "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] border-[var(--border-hairline)]";
  }
}
