"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Images, Play, SlidersHorizontal, UploadSimple } from "@phosphor-icons/react";
import { analyzeKidney, analyzeSpine, getSamples, getStudy } from "@/lib/api";
import type { ModuleType, SampleItem, StudyRecord } from "@/lib/types";
import { PacsViewport } from "@/components/PacsViewport";
import { SampleDrawer } from "@/components/SampleDrawer";
import { KidneyFindingsPanel } from "@/components/KidneyFindingsPanel";
import { SpineFindingsPanel } from "@/components/SpineFindingsPanel";

function ViewerContent() {
  const params = useSearchParams();
  const initialModule = (params.get("module") === "spine" ? "spine" : "kidney") as ModuleType;
  const studyParam = params.get("study");
  const sampleParam = params.get("sample");

  const [module, setModule] = useState<ModuleType>(initialModule);
  const [samples, setSamples] = useState<{ kidney: SampleItem[]; spine: SampleItem[] }>({
    kidney: [],
    spine: [],
  });
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [metaOpen, setMetaOpen] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreview, setLocalPreview] = useState<string | null>(null);
  const [patientId, setPatientId] = useState("RSCAN-001");
  const [patientAge, setPatientAge] = useState("45");
  const [patientSex, setPatientSex] = useState("M");
  const [sequence, setSequence] = useState("T2");
  const [spacing, setSpacing] = useState("");
  const [analyzing, setAnalyzing] = useState(false);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [study, setStudy] = useState<StudyRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const autoSampleRan = useRef(false);

  useEffect(() => {
    getSamples()
      .then((s) => setSamples(s))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!studyParam) return;
    getStudy(studyParam)
      .then((st) => {
        setStudy(st);
        setModule(st.module);
        setPatientId(st.patient_id || "RSCAN-001");
      })
      .catch((e: Error) => setError(e.message));
  }, [studyParam]);

  // Auto-run when launched from Dashboard sample thumbnail (?sample=<id>)
  useEffect(() => {
    if (!sampleParam || studyParam || autoSampleRan.current) return;
    const pool = initialModule === "spine" ? samples.spine : samples.kidney;
    const match = pool.find((x) => x.id === sampleParam);
    if (match) {
      autoSampleRan.current = true;
      void runSampleAnalysis(match);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sampleParam, studyParam, initialModule, samples]);

  const onFilePick = (file: File | null) => {
    if (!file) return;
    setSelectedFile(file);
    setStudy(null);
    setError(null);
    if (/\.(png|jpe?g|webp)$/i.test(file.name)) {
      setLocalPreview(URL.createObjectURL(file));
    } else {
      setLocalPreview(null);
    }
  };

  const runUploadAnalysis = async () => {
    if (!selectedFile) {
      setError("Upload a scan file or pick a sample from the library.");
      return;
    }
    setAnalyzing(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("patient_id", patientId);
      form.append("patient_age", patientAge);
      form.append("patient_sex", patientSex);
      if (spacing.trim()) form.append("pixel_spacing_mm", spacing.trim());
      if (module === "spine") form.append("sequence", sequence);
      const res = module === "kidney" ? await analyzeKidney(form) : await analyzeSpine(form);
      setStudy(res);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Analysis failed.");
    } finally {
      setAnalyzing(false);
    }
  };

  const runSampleAnalysis = async (sample: SampleItem) => {
    setLoadingSampleId(sample.id);
    setAnalyzing(true);
    setError(null);
    setDrawerOpen(false);
    setSelectedFile(null);
    setLocalPreview(null);
    setModule(sample.module);
    try {
      const form = new FormData();
      form.append("sample_id", sample.id);
      form.append("patient_id", sample.source.replace(/\s+/g, "-").toUpperCase());
      form.append("patient_age", sample.module === "kidney" ? "49" : "56");
      form.append("patient_sex", sample.module === "kidney" ? "M" : "F");
      if (sample.module === "spine") form.append("sequence", "T2");
      const res = sample.module === "kidney" ? await analyzeKidney(form) : await analyzeSpine(form);
      setStudy(res);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Sample analysis failed.");
    } finally {
      setAnalyzing(false);
      setLoadingSampleId(null);
    }
  };

  const switchModule = (m: ModuleType) => {
    setModule(m);
    if (study && study.module !== m) setStudy(null);
    setError(null);
  };

  const activeOriginal = study?.original_url || localPreview;
  const activeOverlay = study?.overlay_url || null;

  return (
    <div className="max-w-[1520px] mx-auto px-4 sm:px-6 lg:px-8 py-5 space-y-4">
      {/* Compact Studio Control Strip */}
      <div className="studio-card rounded-2xl p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 flex-wrap">
          <div className="inline-flex rounded-full p-1 bg-[var(--bg-subtle)] border border-[var(--border-hairline)]">
            <button
              type="button"
              onClick={() => switchModule("kidney")}
              className={`px-4 py-1.5 rounded-full text-[12.5px] font-semibold transition-all ${
                module === "kidney"
                  ? "bg-[var(--accent-renal)] text-white shadow-sm"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              Kidney CT
            </button>
            <button
              type="button"
              onClick={() => switchModule("spine")}
              className={`px-4 py-1.5 rounded-full text-[12.5px] font-semibold transition-all ${
                module === "spine"
                  ? "bg-[var(--accent-spine)] text-white shadow-sm"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              Spine MRI
            </button>
          </div>

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="h-9 px-3.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--accent-primary)]/60 text-[12.5px] font-medium text-[var(--ink-primary)] inline-flex items-center gap-2 transition-colors max-w-[260px]"
          >
            <UploadSimple size={15} className="text-[var(--accent-primary)] shrink-0" aria-hidden="true" />
            <span className="truncate">{selectedFile ? selectedFile.name : "Upload scan"}</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".dcm,.nii,.gz,.png,.jpg,.jpeg,.webp"
            className="hidden"
            onChange={(e) => onFilePick(e.target.files?.[0] || null)}
          />

          <button
            type="button"
            onClick={() => setMetaOpen((v) => !v)}
            className={`h-9 px-3.5 rounded-full border text-[12.5px] font-medium inline-flex items-center gap-1.5 transition-colors ${
              metaOpen
                ? "border-[var(--accent-primary)]/50 bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <SlidersHorizontal size={14} aria-hidden="true" />
            <span>Patient &amp; calibration</span>
          </button>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            className="h-9 px-3.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-subtle)] text-[12.5px] font-medium text-[var(--ink-primary)] inline-flex items-center gap-1.5"
          >
            <Images size={15} aria-hidden="true" />
            <span>
              Samples ({module === "kidney" ? samples.kidney.length : samples.spine.length})
            </span>
          </button>
          <button
            type="button"
            disabled={analyzing || !selectedFile}
            onClick={runUploadAnalysis}
            className="h-9 px-4 rounded-full bg-[var(--accent-primary)] hover:bg-[var(--accent-primary-hover)] disabled:opacity-45 disabled:cursor-not-allowed text-white font-semibold text-[12.5px] inline-flex items-center gap-1.5 transition-colors"
          >
            <Play size={13} weight="fill" aria-hidden="true" />
            <span>{analyzing ? "Analyzing..." : "Run AI"}</span>
          </button>
        </div>
      </div>

      {/* Collapsible Patient & Calibration Strip */}
      {metaOpen && (
        <div className="studio-card rounded-2xl p-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
          <label className="block">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Patient ID</span>
            <input
              value={patientId}
              onChange={(e) => setPatientId(e.target.value)}
              className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-1.5 text-[12.5px] text-[var(--ink-primary)] font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Age / Sex</span>
            <div className="flex gap-1.5 mt-1">
              <input
                value={patientAge}
                onChange={(e) => setPatientAge(e.target.value)}
                className="w-1/2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-[12.5px] text-[var(--ink-primary)] font-mono"
                aria-label="Patient age"
              />
              <select
                value={patientSex}
                onChange={(e) => setPatientSex(e.target.value)}
                className="w-1/2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1.5 text-[12.5px] text-[var(--ink-primary)] font-mono"
                aria-label="Patient sex"
              >
                <option value="M">M</option>
                <option value="F">F</option>
                <option value="U">U</option>
              </select>
            </div>
          </label>
          <label className="block">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Pixel spacing (mm/px)</span>
            <input
              placeholder={module === "kidney" ? "0.65 (default)" : "0.625 (default)"}
              value={spacing}
              onChange={(e) => setSpacing(e.target.value)}
              className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-1.5 text-[12.5px] text-[var(--ink-primary)] font-mono"
            />
          </label>
          {module === "spine" && (
            <label className="block">
              <span className="text-[11px] font-medium text-[var(--ink-muted)]">MRI Sequence</span>
              <select
                value={sequence}
                onChange={(e) => setSequence(e.target.value)}
                className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-1.5 text-[12.5px] text-[var(--ink-primary)] font-mono"
              >
                <option value="T2">T2-weighted</option>
                <option value="T1">T1-weighted</option>
              </select>
            </label>
          )}
        </div>
      )}

      {error && (
        <div className="rounded-2xl border border-[var(--status-severe)]/30 bg-[var(--status-severe-soft)] px-4 py-3 text-[12.5px] text-[var(--ink-primary)]">
          {error}
        </div>
      )}

      {/* Main Split Diagnostic Stage */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8">
          <PacsViewport
            originalUrl={activeOriginal}
            overlayUrl={activeOverlay}
            gtMaskUrl={study?.gt_mask_url}
            slices={study?.slices}
            module={study?.module || module}
            analyzing={analyzing}
            pixelSpacingMm={study?.pixel_spacing_mm}
            calibrationSource={study?.calibration_source}
            filename={study?.filename || selectedFile?.name}
          />
        </div>

        <div className="xl:col-span-4">
          {study ? (
            study.module === "kidney" ? (
              <KidneyFindingsPanel study={study} />
            ) : (
              <SpineFindingsPanel study={study} />
            )
          ) : (
            <div className="studio-card rounded-3xl p-6 space-y-4">
              <h2 className="font-display text-[19px] font-semibold text-[var(--ink-primary)]">
                Ready for {module === "kidney" ? "Kidney CT" : "Spine MRI"} analysis
              </h2>
              <p className="text-[13px] text-[var(--ink-secondary)] leading-relaxed">
                Drop a DICOM, NIfTI, PNG, or JPG scan, or click a validated case from the sample library to inspect live segmentation masks, calibrated millimeter metrics, and export a clinical PDF report.
              </p>
              <div className="grid grid-cols-2 gap-2.5 pt-1">
                {(module === "kidney" ? samples.kidney : samples.spine).slice(0, 4).map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => runSampleAnalysis(s)}
                    className="group relative rounded-2xl overflow-hidden bg-[#06080C] aspect-[4/3] text-left border border-black/15"
                  >
                    <img
                      src={s.image_url}
                      alt={s.title}
                      className="w-full h-full object-cover opacity-85 group-hover:scale-105 group-hover:opacity-100 transition-all duration-300"
                    />
                    <div className="absolute inset-x-0 bottom-0 p-2 bg-gradient-to-t from-black/90 to-transparent">
                      <div className="text-[10.5px] font-semibold text-white truncate">
                        {s.ground_truth_label}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setDrawerOpen(true)}
                className="w-full h-10 rounded-full border border-[var(--border-strong)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-surface)] text-[12.5px] font-semibold text-[var(--ink-primary)] transition-colors"
              >
                Browse full sample library
              </button>
            </div>
          )}
        </div>
      </div>

      {drawerOpen && (
        <SampleDrawer
          module={module}
          samples={module === "kidney" ? samples.kidney : samples.spine}
          loadingId={loadingSampleId}
          onSelect={runSampleAnalysis}
          onClose={() => setDrawerOpen(false)}
        />
      )}
    </div>
  );
}

export default function ViewerPage() {
  return (
    <Suspense
      fallback={
        <div className="p-10 text-center text-[13px] font-mono text-[var(--ink-muted)]">
          Initializing optical viewport...
        </div>
      }
    >
      <ViewerContent />
    </Suspense>
  );
}
