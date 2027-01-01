"use client";

import { useRef, useState } from "react";
import Link from "next/link";
import { ArrowUpRight, CaretLeft, CaretRight } from "@phosphor-icons/react";
import type { KidneyMeasurements, SpineMeasurements, StudyRecord } from "@/lib/types";

interface Props {
  studies: StudyRecord[];
}

export function HeroDiagnosticShowcase({ studies }: Props) {
  const kidneyStudy = studies.find((s) => s.module === "kidney");
  const spineStudy = studies.find((s) => s.module === "spine");

  const [activeMod, setActiveMod] = useState<"kidney" | "spine">("kidney");
  const [splitPct, setSplitPct] = useState(52);
  const stageRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  const current = (activeMod === "kidney" ? kidneyStudy : spineStudy) || kidneyStudy || spineStudy;

  const updateFromClientX = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(8, Math.min(92, pct)));
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateFromClientX(e.clientX);
  };

  const onPointerUp = () => {
    draggingRef.current = false;
  };

  const activeOrig = current?.original_url || (activeMod === "kidney" ? "/static/samples/kidney/kssd_10323.png" : "/static/samples/spine/spine_l4l5_herniation_t2.png");
  const activeOverlay = current?.overlay_url || null;

  let badgeMetric = "Dice 99.3%";
  if (current?.module === "kidney") {
    const km = current.measurements as KidneyMeasurements;
    if (km.ground_truth_validation) {
      badgeMetric = `GT Dice ${(km.ground_truth_validation.dice_score * 100).toFixed(1)}%`;
    } else if (km.max_diameter_mm > 0) {
      badgeMetric = `Peak ${km.max_diameter_mm.toFixed(1)} mm`;
    }
  } else if (current?.module === "spine") {
    const sm = current.measurements as SpineMeasurements;
    badgeMetric = `${sm.most_affected_level} · Lee Grade ${sm.peak_lee_stenosis_grade}`;
  }

  return (
    <div className="obsidian-lightbox border-beam-line rounded-3xl overflow-hidden flex flex-col">
      {/* Lightbox top header bar */}
      <div className="px-4 sm:px-5 py-3 border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-2 bg-[#0A0D13]">
        <div className="flex items-center gap-1 p-0.5 rounded-full bg-white/[0.06] border border-white/[0.08]">
          <button
            type="button"
            onClick={() => {
              setActiveMod("kidney");
              setSplitPct(52);
            }}
            className={`px-3 py-1 rounded-full text-[12px] font-medium transition-all ${
              activeMod === "kidney"
                ? "bg-[#0D9488] text-white shadow-sm"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Kidney CT
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveMod("spine");
              setSplitPct(52);
            }}
            className={`px-3 py-1 rounded-full text-[12px] font-medium transition-all ${
              activeMod === "spine"
                ? "bg-[#2563EB] text-white shadow-sm"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Spine MRI
          </button>
        </div>

        <div className="flex items-center gap-3 text-[11px] font-mono text-slate-300">
          <span className="px-2.5 py-0.5 rounded-full bg-white/[0.06] border border-white/[0.1] tabular-nums">
            {badgeMetric}
          </span>
          <Link
            href={current ? `/viewer?study=${current.id}` : `/viewer?module=${activeMod}`}
            className="text-sky-400 hover:text-sky-300 flex items-center gap-1 font-sans text-[12px] font-medium"
          >
            Open Viewer
            <ArrowUpRight size={13} aria-hidden="true" />
          </Link>
        </div>
      </div>

      {/* Interactive Optical Drag-to-Compare Stage */}
      <div
        ref={stageRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        className="relative aspect-[16/11] sm:aspect-[16/10] w-full bg-[#040609] optical-reticle overflow-hidden flex items-center justify-center select-none cursor-ew-resize touch-none"
      >
        <img
          src={activeOrig}
          alt={current?.summary_label || "Clinical imaging showcase"}
          className="h-full w-full object-contain pointer-events-none"
          draggable={false}
        />

        {activeOverlay && (
          <img
            src={activeOverlay}
            alt="AI segmentation overlay"
            style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
            className="absolute inset-0 h-full w-full object-contain pointer-events-none"
            draggable={false}
          />
        )}

        {/* Optical corner labels */}
        <span className="absolute top-3 left-3.5 px-2.5 py-1 rounded-full bg-black/70 backdrop-blur border border-white/10 text-[10.5px] font-mono text-slate-200 pointer-events-none">
          Original scan
        </span>
        <span className="absolute top-3 right-3.5 px-2.5 py-1 rounded-full bg-black/70 backdrop-blur border border-sky-400/35 text-[10.5px] font-mono text-sky-300 pointer-events-none">
          AI overlay
        </span>

        {/* Direct-drag optical split divider */}
        <div
          className="absolute inset-y-0 w-[1.5px] bg-white/85 shadow-[0_0_16px_rgba(56,189,248,0.75)] pointer-events-none z-20"
          style={{ left: `${splitPct}%` }}
        >
          <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-white text-[#0B1220] shadow-xl flex items-center justify-center border border-slate-200">
            <CaretLeft size={12} weight="bold" aria-hidden="true" />
            <CaretRight size={12} weight="bold" aria-hidden="true" />
          </div>
        </div>

        {/* Bottom subtle caption */}
        <div className="absolute bottom-3 left-3.5 right-3.5 flex items-center justify-between gap-2 pointer-events-none">
          <div className="px-3 py-1.5 rounded-xl bg-black/75 backdrop-blur border border-white/10 max-w-[75%]">
            <div className="text-[12px] font-medium text-white truncate">
              {current?.summary_label || "Drag divider to compare scan & AI mask"}
            </div>
            <div className="text-[10px] font-mono text-slate-400 truncate mt-0.5">
              {current ? `${current.id} · ${current.modality} · ${(current.confidence * 100).toFixed(0)}% conf` : "Interactive comparison"}
            </div>
          </div>
          <span className="hidden sm:inline px-2.5 py-1 rounded-full bg-black/70 backdrop-blur border border-white/10 text-[10px] font-mono text-slate-400">
            Drag to compare
          </span>
        </div>
      </div>
    </div>
  );
}
