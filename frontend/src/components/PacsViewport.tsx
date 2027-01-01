"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowsIn,
  ArrowsOut,
  ArrowsOutLineHorizontal,
  CaretLeft,
  CaretRight,
  CircleHalf,
  Eye,
  EyeSlash,
  MagnifyingGlassMinus,
  MagnifyingGlassPlus,
  SplitHorizontal,
} from "@phosphor-icons/react";
import type { ModuleType } from "@/lib/types";

type WLMode = "default" | "bone" | "soft" | "invert";

interface Props {
  originalUrl: string | null;
  overlayUrl: string | null;
  gtMaskUrl?: string | null;
  slices?: string[];
  module: ModuleType;
  analyzing?: boolean;
  pixelSpacingMm?: number | null;
  calibrationSource?: string | null;
  filename?: string | null;
}

const WL_FILTERS: Record<WLMode, string> = {
  default: "none",
  soft: "contrast(1.18) brightness(1.06)",
  bone: "contrast(1.55) brightness(0.92)",
  invert: "invert(1) contrast(1.08)",
};

export function PacsViewport({
  originalUrl,
  overlayUrl,
  gtMaskUrl,
  slices = [],
  module,
  analyzing = false,
  pixelSpacingMm,
  calibrationSource,
  filename,
}: Props) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [draggingPan, setDraggingPan] = useState(false);
  const panOrigin = useRef({ x: 0, y: 0 });

  const [showOverlay, setShowOverlay] = useState(true);
  const [showGt, setShowGt] = useState(false);
  const [compareMode, setCompareMode] = useState<"blend" | "split" | "side">("blend");
  const [splitPct, setSplitPct] = useState(50);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const canvasRef = useRef<HTMLDivElement>(null);

  const [opacity, setOpacity] = useState(0.9);
  const [wlMode, setWlMode] = useState<WLMode>("default");
  const [sliceIdx, setSliceIdx] = useState(0);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setShowGt(false);
    setSliceIdx(slices.length > 0 ? Math.floor(slices.length / 2) : 0);
  }, [originalUrl, slices.length]);

  const activeImg =
    slices.length > 1 && sliceIdx !== Math.floor(slices.length / 2)
      ? slices[sliceIdx]
      : originalUrl;

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const updateSplitFromClientX = (clientX: number) => {
    const el = canvasRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setSplitPct(Math.max(5, Math.min(95, ((clientX - rect.left) / rect.width) * 100)));
  };

  const onCanvasPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || compareMode === "side" || !activeImg) return;
    if (compareMode === "split") {
      setDraggingSplit(true);
      e.currentTarget.setPointerCapture(e.pointerId);
      updateSplitFromClientX(e.clientX);
    } else {
      setDraggingPan(true);
      e.currentTarget.setPointerCapture(e.pointerId);
      panOrigin.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
    }
  };

  const onCanvasPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingSplit) {
      updateSplitFromClientX(e.clientX);
    } else if (draggingPan) {
      setPan({ x: e.clientX - panOrigin.current.x, y: e.clientY - panOrigin.current.y });
    }
  };

  const onCanvasPointerUp = () => {
    setDraggingSplit(false);
    setDraggingPan(false);
  };

  const onWheel = (e: React.WheelEvent) => {
    if (!activeImg) return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.14 : -0.14;
    setZoom((z) => Math.max(0.75, Math.min(4.0, Number((z + delta).toFixed(2)))));
  };

  const imgStyle = {
    filter: WL_FILTERS[wlMode],
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: "center center",
  };

  return (
    <div className="obsidian-lightbox rounded-3xl overflow-hidden flex flex-col">
      {/* Optical Lightbox Toolbar */}
      <div className="px-4 py-2.5 bg-[#0B0E14] border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          <div className="inline-flex p-0.5 rounded-full bg-white/[0.06] border border-white/[0.08]">
            {(["blend", "split", "side"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setCompareMode(mode)}
                className={`px-3 py-1 rounded-full text-[11.5px] font-medium flex items-center gap-1.5 transition-all ${
                  compareMode === mode
                    ? "bg-white text-[#0B1220] shadow-sm"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {mode === "split" && <SplitHorizontal size={13} aria-hidden="true" />}
                {mode === "side" && <ArrowsOutLineHorizontal size={13} aria-hidden="true" />}
                <span>{mode === "side" ? "Compare" : mode === "split" ? "Curtain" : "Overlay"}</span>
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowOverlay((v) => !v)}
            className={`px-2.5 py-1 rounded-full text-[11.5px] font-medium border flex items-center gap-1.5 transition-colors ${
              showOverlay
                ? "border-teal-400/40 bg-teal-500/15 text-teal-300"
                : "border-white/10 text-slate-400 hover:text-white"
            }`}
          >
            {showOverlay ? <Eye size={13} aria-hidden="true" /> : <EyeSlash size={13} aria-hidden="true" />}
            <span>AI Mask</span>
          </button>

          {gtMaskUrl && (
            <button
              type="button"
              onClick={() => setShowGt((v) => !v)}
              className={`px-2.5 py-1 rounded-full text-[11.5px] font-medium border transition-colors ${
                showGt
                  ? "border-sky-400/50 bg-sky-500/20 text-sky-200"
                  : "border-white/10 text-slate-400 hover:text-white"
              }`}
            >
              Ground Truth
            </button>
          )}
        </div>

        {/* Window/Level & Zoom */}
        <div className="flex items-center gap-1.5">
          <div className="hidden sm:flex items-center gap-0.5 pr-2.5 mr-1 border-r border-white/10">
            <CircleHalf size={13} className="text-slate-500 mr-1" aria-hidden="true" />
            {(["default", "soft", "bone", "invert"] as WLMode[]).map((w) => (
              <button
                key={w}
                type="button"
                onClick={() => setWlMode(w)}
                className={`px-2 py-0.5 rounded-full text-[10px] font-mono transition-colors ${
                  wlMode === w
                    ? "bg-white/15 text-white"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {w === "default" ? "STD" : w === "soft" ? "SOFT" : w === "bone" ? "HI-C" : "INV"}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.75, Number((z - 0.2).toFixed(2))))}
            className="w-7 h-7 rounded-full border border-white/10 text-slate-300 hover:text-white hover:bg-white/10 flex items-center justify-center"
            aria-label="Zoom out"
          >
            <MagnifyingGlassMinus size={13} />
          </button>
          <span className="font-mono text-[11px] text-slate-200 w-10 text-center tabular-nums">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(4.0, Number((z + 0.2).toFixed(2))))}
            className="w-7 h-7 rounded-full border border-white/10 text-slate-300 hover:text-white hover:bg-white/10 flex items-center justify-center"
            aria-label="Zoom in"
          >
            <MagnifyingGlassPlus size={13} />
          </button>
          <button
            type="button"
            onClick={resetView}
            className="w-7 h-7 rounded-full border border-white/10 text-slate-300 hover:text-white hover:bg-white/10 flex items-center justify-center"
            aria-label="Reset zoom and pan"
            title="Reset view"
          >
            {zoom > 1 ? <ArrowsIn size={13} /> : <ArrowsOut size={13} />}
          </button>
        </div>
      </div>

      {/* Main Jet-Black Optical Well */}
      <div
        ref={canvasRef}
        className={`relative min-h-[450px] lg:min-h-[540px] w-full bg-[#040609] optical-reticle overflow-hidden flex items-center justify-center select-none touch-none ${
          compareMode === "split"
            ? "cursor-ew-resize"
            : draggingPan
            ? "cursor-grabbing"
            : activeImg && compareMode !== "side"
            ? "cursor-grab"
            : ""
        }`}
        onPointerDown={onCanvasPointerDown}
        onPointerMove={onCanvasPointerMove}
        onPointerUp={onCanvasPointerUp}
        onPointerCancel={onCanvasPointerUp}
        onWheel={onWheel}
      >
        {analyzing && (
          <div className="absolute inset-0 z-30 bg-[#040609]/75 backdrop-blur-sm flex flex-col items-center justify-center pointer-events-none">
            <div className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-transparent via-sky-400 to-transparent shadow-[0_0_24px_#38bdf8] animate-scan-sweep" />
            <div className="px-5 py-2.5 rounded-full border border-sky-400/40 bg-black/80 font-mono text-[12px] text-sky-300">
              Analyzing {module === "kidney" ? "Kidney CT" : "Lumbar Spine MRI"}...
            </div>
          </div>
        )}

        {!activeImg ? (
          <div className="text-center px-6 py-12 max-w-sm">
            <p className="font-display text-[17px] font-semibold text-white">Optical viewport ready</p>
            <p className="text-[12.5px] text-slate-400 mt-1.5 leading-relaxed">
              Upload a DICOM, NIfTI, PNG, or JPG scan, or choose a validated sample case from the library.
            </p>
          </div>
        ) : compareMode === "side" ? (
          <div className="grid grid-cols-1 md:grid-cols-2 w-full h-full gap-px bg-white/10">
            <div className="relative bg-[#040609] flex items-center justify-center min-h-[380px] p-3">
              <img
                src={activeImg}
                alt="Original medical scan"
                style={{ filter: WL_FILTERS[wlMode] }}
                className="max-h-[490px] w-auto object-contain"
                draggable={false}
              />
              <span className="absolute top-3 left-3 px-2.5 py-1 rounded-full bg-black/75 border border-white/10 font-mono text-[10px] text-slate-200">
                Original scan
              </span>
            </div>
            <div className="relative bg-[#040609] flex items-center justify-center min-h-[380px] p-3">
              <div className="relative inline-flex items-center justify-center">
                <img
                  src={activeImg}
                  alt="AI overlay medical scan"
                  style={{ filter: WL_FILTERS[wlMode] }}
                  className="max-h-[490px] w-auto object-contain"
                  draggable={false}
                />
                {overlayUrl && showOverlay && (
                  <img
                    src={overlayUrl}
                    alt="AI segmentation mask overlay"
                    style={{ opacity }}
                    className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                    draggable={false}
                  />
                )}
              </div>
              <span className="absolute top-3 left-3 px-2.5 py-1 rounded-full bg-black/75 border border-sky-400/35 font-mono text-[10px] text-sky-300">
                AI analysis overlay
              </span>
            </div>
          </div>
        ) : (
          <div className="relative w-full h-full flex items-center justify-center p-3">
            <div className="relative inline-block" style={imgStyle}>
              <img
                src={activeImg}
                alt="Medical scan"
                className="max-h-[500px] w-auto object-contain block"
                draggable={false}
              />
              {overlayUrl && showOverlay && (
                <img
                  src={overlayUrl}
                  alt="AI segmentation overlay"
                  style={{
                    opacity,
                    clipPath: compareMode === "split" ? `inset(0 0 0 ${splitPct}%)` : undefined,
                  }}
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                  draggable={false}
                />
              )}
              {gtMaskUrl && showGt && (
                <img
                  src={gtMaskUrl}
                  alt="Ground truth mask"
                  style={{
                    mixBlendMode: "screen",
                    opacity: 0.68,
                    filter: "hue-rotate(160deg) sepia(1) saturate(4) hue-rotate(140deg)",
                  }}
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                  draggable={false}
                />
              )}
            </div>

            {/* Direct-drag vertical optical split handle */}
            {compareMode === "split" && (
              <div
                className="absolute inset-y-0 w-[1.5px] bg-white/85 shadow-[0_0_16px_rgba(56,189,248,0.8)] pointer-events-none z-20"
                style={{ left: `${splitPct}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-white text-[#0B1220] shadow-xl flex items-center justify-center border border-slate-200">
                  <CaretLeft size={12} weight="bold" aria-hidden="true" />
                  <CaretRight size={12} weight="bold" aria-hidden="true" />
                </div>
              </div>
            )}
          </div>
        )}

        {/* Quiet Optical Corner HUD */}
        {activeImg && (
          <>
            <div className="absolute top-3 left-4 pointer-events-none font-mono text-[10.5px] text-slate-300 space-y-0.5">
              <div className={module === "kidney" ? "text-teal-300" : "text-sky-300"}>
                {module === "kidney" ? "Renal CT" : "Lumbar Spine MRI"}
              </div>
              {filename && <div className="text-slate-400 truncate max-w-[210px]">{filename}</div>}
            </div>
            <div className="absolute top-3 right-4 pointer-events-none font-mono text-[10.5px] text-slate-300 text-right space-y-0.5">
              <div className="tabular-nums">
                {pixelSpacingMm ? `${pixelSpacingMm.toFixed(3)} mm/px` : "Uncalibrated"}
              </div>
              {calibrationSource && <div className="text-slate-500">{calibrationSource}</div>}
            </div>
            {module === "kidney" && (
              <>
                <span className="absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none font-mono text-[11px] font-semibold text-slate-500">
                  R
                </span>
                <span className="absolute right-3.5 top-1/2 -translate-y-1/2 pointer-events-none font-mono text-[11px] font-semibold text-slate-500">
                  L
                </span>
              </>
            )}
          </>
        )}
      </div>

      {/* Bottom Controls */}
      <div className="px-4 py-2.5 bg-[#0B0E14] border-t border-white/[0.08] flex flex-wrap items-center justify-between gap-4 text-[11px] text-slate-400">
        <div className="flex items-center gap-2.5">
          <span className="font-mono text-[10.5px]">Mask opacity</span>
          <input
            type="range"
            min={0.1}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            aria-label="Overlay opacity"
            className="w-24 accent-sky-400"
          />
          <span className="font-mono text-[10.5px] text-slate-200 w-9 tabular-nums">
            {Math.round(opacity * 100)}%
          </span>
        </div>

        {slices.length > 1 && (
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-[10.5px]">Slice</span>
            <input
              type="range"
              min={0}
              max={slices.length - 1}
              value={sliceIdx}
              onChange={(e) => setSliceIdx(Number(e.target.value))}
              aria-label="Volume slice index"
              className="w-32 accent-teal-400"
            />
            <span className="font-mono text-[10.5px] text-slate-200 tabular-nums">
              {sliceIdx + 1}/{slices.length}
            </span>
          </div>
        )}

        <div className="font-mono text-[10.5px] text-slate-500">
          {compareMode === "split" ? "Drag curtain horizontally" : "Scroll to zoom · Drag to pan"}
        </div>
      </div>
    </div>
  );
}
