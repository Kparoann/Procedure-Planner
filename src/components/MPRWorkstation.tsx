import { useEffect, useMemo, useRef, useState } from "react";
import { Columns2, Crosshair, Diff, Grid2x2, Info, Layers, Maximize2, Navigation, Radio, Sliders } from "lucide-react";
import type { ClinicalProcedure } from "../data/procedures.ts";
import {
  DEFAULT_SEQUENCE_BY_MODALITY,
  getSequenceOption,
  MODALITY_SEQUENCES,
  type DepthMode,
  type DeviceKind,
  type DeviceTelemetryState,
  type HuPreset,
  type ImageRenderFilter,
  type ModalityMode,
  type ModalitySequence,
  type MprLayoutMode,
  type MprPlane,
  type MprSliceResponse,
  type VolumeMetadata,
} from "../types/clinical.ts";
import ThreeVolumeView from "./ThreeVolumeView.tsx";

interface MPRWorkstationProps {
  metadata: VolumeMetadata | null;
  device: DeviceTelemetryState | null;
  selectedProcedure: ClinicalProcedure;
  modality: ModalityMode;
  setModality: (m: ModalityMode) => void;
  modalitySequence: ModalitySequence;
  setModalitySequence: (s: ModalitySequence) => void;
  huPreset: HuPreset;
  setHuPreset: (p: HuPreset) => void;
  depthMode: DepthMode;
  setDepthMode: (d: DepthMode) => void;
  onDeviceControl: (patch: Record<string, unknown>) => Promise<void>;
  onOpenGuide: () => void;
}

function applyImageFilter(
  pixelsRgba: number[],
  width: number,
  height: number,
  filter: ImageRenderFilter,
): Uint8ClampedArray {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);

  if (filter === "edge") {
    const luma = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p4 = i * 4;
      luma[i] = 0.299 * pixelsRgba[p4] + 0.587 * pixelsRgba[p4 + 1] + 0.114 * pixelsRgba[p4 + 2];
    }
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        const idx = r * width + c;
        const p4 = idx * 4;
        if (r === 0 || r === height - 1 || c === 0 || c === width - 1) {
          out[p4] = pixelsRgba[p4];
          out[p4 + 1] = pixelsRgba[p4 + 1];
          out[p4 + 2] = pixelsRgba[p4 + 2];
          out[p4 + 3] = 255;
          continue;
        }
        const gx =
          -luma[(r - 1) * width + (c - 1)] +
          luma[(r - 1) * width + (c + 1)] -
          2 * luma[r * width + (c - 1)] +
          2 * luma[r * width + (c + 1)] -
          luma[(r + 1) * width + (c - 1)] +
          luma[(r + 1) * width + (c + 1)];
        const gy =
          -luma[(r - 1) * width + (c - 1)] -
          2 * luma[(r - 1) * width + c] -
          luma[(r - 1) * width + (c + 1)] +
          luma[(r + 1) * width + (c - 1)] +
          2 * luma[(r + 1) * width + c] +
          luma[(r + 1) * width + (c + 1)];
        const mag = Math.min(255, Math.sqrt(gx * gx + gy * gy) * 1.15);
        out[p4] = Math.min(255, Math.round(pixelsRgba[p4] * 0.3 + mag * 0.9));
        out[p4 + 1] = Math.min(255, Math.round(pixelsRgba[p4 + 1] * 0.35 + mag * 1.05));
        out[p4 + 2] = Math.min(255, Math.round(pixelsRgba[p4 + 2] * 0.4 + mag * 1.15));
        out[p4 + 3] = 255;
      }
    }
    return out;
  }

  for (let i = 0; i < n; i++) {
    const p4 = i * 4;
    let r = pixelsRgba[p4];
    let g = pixelsRgba[p4 + 1];
    let b = pixelsRgba[p4 + 2];

    if (filter === "inverted") {
      r = 255 - r;
      g = 255 - g;
      b = 255 - b;
    } else if (filter === "high_contrast") {
      r = Math.max(0, Math.min(255, Math.round((r - 128) * 1.65 + 128)));
      g = Math.max(0, Math.min(255, Math.round((g - 128) * 1.65 + 128)));
      b = Math.max(0, Math.min(255, Math.round((b - 128) * 1.65 + 128)));
    }

    out[p4] = r;
    out[p4 + 1] = g;
    out[p4 + 2] = b;
    out[p4 + 3] = 255;
  }
  return out;
}

interface SingleMprCanvasProps {
  plane: MprPlane;
  title: string;
  subtitle?: string;
  sliceIndex: number;
  maxSlices: number;
  onSliceChange: (next: number) => void;
  crosshairNorm: [number, number, number];
  onCrosshairPick: (plane: MprPlane, u: number, v: number) => void;
  preset: HuPreset;
  modality: ModalityMode;
  sequence: ModalitySequence;
  compareSequence?: ModalitySequence;
  diffMode?: boolean;
  imageFilter: ImageRenderFilter;
  depthMode: DepthMode;
  showAeroPath: boolean;
  showDepthOverlay: boolean;
  showOutlines: boolean;
  metadata: VolumeMetadata | null;
  device: DeviceTelemetryState | null;
  tall?: boolean;
}

function SingleMprCanvas({
  plane,
  title,
  subtitle,
  sliceIndex,
  maxSlices,
  onSliceChange,
  crosshairNorm,
  onCrosshairPick,
  preset,
  modality,
  sequence,
  compareSequence,
  diffMode = false,
  imageFilter,
  depthMode,
  showAeroPath,
  showDepthOverlay,
  showOutlines,
  metadata,
  device,
  tall = false,
}: SingleMprCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [sliceData, setSliceData] = useState<MprSliceResponse | null>(null);
  const [compareSliceData, setCompareSliceData] = useState<MprSliceResponse | null>(null);
  const [diffSummary, setDiffSummary] = useState<{ meanPct: number; peakPct: number } | null>(null);

  useEffect(() => {
    let cancelled = false;
    const reqPrimary = fetch("/api/volume/mpr", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ plane, sliceIndex, preset, modality, sequence, depthMode }),
    }).then((r) => r.json() as Promise<MprSliceResponse>);

    if (diffMode && compareSequence) {
      const reqCompare = fetch("/api/volume/mpr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          plane,
          sliceIndex,
          preset,
          modality,
          sequence: compareSequence,
          depthMode,
        }),
      }).then((r) => r.json() as Promise<MprSliceResponse>);

      Promise.all([reqPrimary, reqCompare])
        .then(([primary, compare]) => {
          if (!cancelled) {
            setSliceData(primary);
            setCompareSliceData(compare);
          }
        })
        .catch(() => {});
    } else {
      reqPrimary
        .then((data) => {
          if (!cancelled) {
            setSliceData(data);
            setCompareSliceData(null);
          }
        })
        .catch(() => {});
    }

    return () => {
      cancelled = true;
    };
  }, [plane, sliceIndex, preset, modality, sequence, compareSequence, diffMode, depthMode]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !sliceData) return;
    const { width, height, pixelsRgba, segMask, depthNorm } = sliceData;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(width, height);

    if (diffMode && compareSliceData && compareSliceData.pixelsRgba.length === pixelsRgba.length) {
      let sumDelta = 0;
      let maxDelta = 0;
      const total = width * height;
      for (let i = 0; i < total; i++) {
        const p4 = i * 4;
        const l1 = 0.299 * pixelsRgba[p4] + 0.587 * pixelsRgba[p4 + 1] + 0.114 * pixelsRgba[p4 + 2];
        const l2 =
          0.299 * compareSliceData.pixelsRgba[p4] +
          0.587 * compareSliceData.pixelsRgba[p4 + 1] +
          0.114 * compareSliceData.pixelsRgba[p4 + 2];
        const signed = l1 - l2;
        const absDiff = Math.abs(signed);
        sumDelta += absDiff;
        if (absDiff > maxDelta) maxDelta = absDiff;

        const base = Math.round(l1 * 0.28);
        const norm = Math.min(1, (absDiff * 2.2) / 255);
        let r = base;
        let g = base;
        let b = base;
        if (absDiff > 6) {
          if (signed >= 0) {
            // Sequence A stronger -> warm amber/crimson boost
            r = Math.min(255, Math.round(base + norm * 245));
            g = Math.min(255, Math.round(base + norm * 145));
            b = Math.min(255, Math.round(base + norm * 35));
          } else {
            // Sequence B stronger -> cyan/sky boost
            r = Math.min(255, Math.round(base + norm * 28));
            g = Math.min(255, Math.round(base + norm * 198));
            b = Math.min(255, Math.round(base + norm * 245));
          }
        }
        img.data[p4] = r;
        img.data[p4 + 1] = g;
        img.data[p4 + 2] = b;
        img.data[p4 + 3] = 255;
      }
      setDiffSummary({
        meanPct: Number(((sumDelta / Math.max(total, 1) / 255) * 100).toFixed(1)),
        peakPct: Number(((maxDelta / 255) * 100).toFixed(1)),
      });
    } else {
      setDiffSummary(null);
      const filtered = applyImageFilter(pixelsRgba, width, height, imageFilter);
      for (let i = 0; i < width * height; i++) {
        const p4 = i * 4;
        let r = filtered[p4];
        let g = filtered[p4 + 1];
        let b = filtered[p4 + 2];

        if (showDepthOverlay) {
          const d = depthNorm[i] / 255;
          r = Math.round(r * 0.5 + d * 245 * 0.5);
          g = Math.round(g * 0.5 + (1 - Math.abs(d - 0.5) * 1.4) * 180 * 0.5);
          b = Math.round(b * 0.5 + (1 - d) * 220 * 0.5);
        }

        if (showAeroPath) {
          const seg = segMask[i];
          if (seg === 2) {
            r = Math.round(r * 0.55 + 14 * 0.45);
            g = Math.round(g * 0.55 + 165 * 0.45);
            b = Math.round(b * 0.55 + 233 * 0.45);
          } else if (seg === 3) {
            r = Math.round(r * 0.55 + 244 * 0.45);
            g = Math.round(g * 0.55 + 63 * 0.45);
            b = Math.round(b * 0.55 + 94 * 0.45);
          } else if (seg === 5) {
            r = Math.round(r * 0.45 + 245 * 0.55);
            g = Math.round(g * 0.45 + 158 * 0.55);
            b = Math.round(b * 0.45 + 11 * 0.55);
          }
        }

        img.data[p4] = r;
        img.data[p4 + 1] = g;
        img.data[p4 + 2] = b;
        img.data[p4 + 3] = 255;
      }
    }

    ctx.putImageData(img, 0, 0);
  }, [sliceData, compareSliceData, diffMode, imageFilter, showAeroPath, showDepthOverlay]);

  let chU = crosshairNorm[0];
  let chV = crosshairNorm[1];
  if (plane === "coronal") {
    chU = crosshairNorm[0];
    chV = 1 - crosshairNorm[2];
  } else if (plane === "sagittal") {
    chU = crosshairNorm[1];
    chV = 1 - crosshairNorm[2];
  }

  let tipU = device ? device.tipNorm[0] : 0.5;
  let tipV = device ? device.tipNorm[1] : 0.5;
  if (device && plane === "coronal") {
    tipU = device.tipNorm[0];
    tipV = 1 - device.tipNorm[2];
  } else if (device && plane === "sagittal") {
    tipU = device.tipNorm[1];
    tipV = 1 - device.tipNorm[2];
  }

  const labels = sliceData?.orientationLabels ?? { left: "R", right: "L", top: "A", bottom: "P" };

  return (
    <div className="flex flex-col border border-sky-200 bg-white rounded-md overflow-hidden shadow-xs">
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-sky-100 bg-sky-50/80 gap-2">
        <div className="flex items-center gap-2 text-xs min-w-0">
          <span className="font-semibold text-slate-800 whitespace-nowrap">{title}</span>
          {subtitle && (
            <>
              <span className="text-sky-300">·</span>
              <span className="font-mono text-[11px] text-sky-700 truncate">{subtitle}</span>
            </>
          )}
          <span className="text-sky-300">·</span>
          <span className="font-mono text-slate-600 whitespace-nowrap">
            Slice {sliceIndex + 1} / {maxSlices}
          </span>
        </div>
        <input
          type="range"
          min={0}
          max={maxSlices - 1}
          value={sliceIndex}
          onChange={(e) => onSliceChange(Number(e.target.value))}
          aria-label={`${title} slice`}
          className="w-24 h-1.5 cursor-pointer shrink-0"
        />
      </div>

      <div
        className={`relative flex-1 ${tall ? "min-h-[440px]" : "min-h-[215px]"} bg-[#08101C] flex items-center justify-center overflow-hidden cursor-crosshair`}
        onWheel={(e) => {
          e.preventDefault();
          const delta = e.deltaY > 0 ? 1 : -1;
          onSliceChange(Math.max(0, Math.min(maxSlices - 1, sliceIndex + delta)));
        }}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
          onCrosshairPick(plane, u, v);
        }}
      >
        <canvas ref={canvasRef} className="h-full w-full object-contain" />

        <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox="0 0 100 100" preserveAspectRatio="none">
          <line x1={chU * 100} y1={0} x2={chU * 100} y2={100} stroke="#38bdf8" strokeWidth="0.35" strokeDasharray="1.5 1.5" opacity="0.75" />
          <line x1={0} y1={chV * 100} x2={100} y2={chV * 100} stroke="#38bdf8" strokeWidth="0.35" strokeDasharray="1.5 1.5" opacity="0.75" />

          {showOutlines &&
            metadata?.findings.map((f) => {
              let fx = f.centerNorm[0];
              let fy = f.centerNorm[1];
              let sliceDist = Math.abs(crosshairNorm[2] - f.centerNorm[2]);
              if (plane === "coronal") {
                fx = f.centerNorm[0];
                fy = 1 - f.centerNorm[2];
                sliceDist = Math.abs(crosshairNorm[1] - f.centerNorm[1]);
              } else if (plane === "sagittal") {
                fx = f.centerNorm[1];
                fy = 1 - f.centerNorm[2];
                sliceDist = Math.abs(crosshairNorm[0] - f.centerNorm[0]);
              }
              if (sliceDist > 0.16) return null;
              const stroke = f.id === "F-01" ? "#fbbf24" : f.id === "F-02" ? "#38bdf8" : "#fb7185";
              return (
                <g key={f.id}>
                  <ellipse cx={fx * 100} cy={fy * 100} rx={5.8} ry={5.8} fill="none" stroke={stroke} strokeWidth="0.65" />
                  <text
                    x={Math.min(72, fx * 100 + 6.5)}
                    y={Math.max(8, fy * 100 - 3)}
                    fill={stroke}
                    fontSize="3.4"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {f.id} {(f.confidence * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}

          {device && (
            <circle cx={tipU * 100} cy={tipV * 100} r={1.8} fill="#38bdf8" stroke="#ffffff" strokeWidth="0.5" />
          )}
        </svg>

        {diffSummary && (
          <div className="pointer-events-none absolute top-2 left-2.5 bg-[#08101C]/85 border border-sky-700/60 rounded px-2 py-1 text-[10px] font-mono text-sky-200">
            Mean Δ {diffSummary.meanPct}% · Peak Δ {diffSummary.peakPct}%
          </div>
        )}

        <span className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-[11px] font-mono font-semibold text-sky-300">
          {labels.left}
        </span>
        <span className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-[11px] font-mono font-semibold text-slate-300">
          {labels.right}
        </span>
        <span className="pointer-events-none absolute top-1.5 left-1/2 -translate-x-1/2 text-[11px] font-mono text-slate-300">
          {labels.top}
        </span>
        <span className="pointer-events-none absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[11px] font-mono text-slate-300">
          {labels.bottom}
        </span>
      </div>
    </div>
  );
}

export default function MPRWorkstation({
  metadata,
  device,
  selectedProcedure,
  modality,
  setModality,
  modalitySequence,
  setModalitySequence,
  huPreset,
  setHuPreset,
  depthMode,
  setDepthMode,
  onDeviceControl,
  onOpenGuide,
}: MPRWorkstationProps) {
  const dims = metadata?.dimensions ?? { x: 96, y: 96, z: 64 };
  const [axialSlice, setAxialSlice] = useState(41);
  const [coronalSlice, setCoronalSlice] = useState(42);
  const [sagittalSlice, setSagittalSlice] = useState(27);

  const [showAeroPath, setShowAeroPath] = useState(true);
  const [showDepthOverlay, setShowDepthOverlay] = useState(false);
  const [showOutlines, setShowOutlines] = useState(true);
  const [showRibs, setShowRibs] = useState(true);

  const [layoutMode, setLayoutMode] = useState<MprLayoutMode>("quad");
  const [focusTarget, setFocusTarget] = useState<MprPlane | "volume">("axial");
  const [comparePlane, setComparePlane] = useState<MprPlane>("axial");
  const [imageFilter, setImageFilter] = useState<ImageRenderFilter>("standard");

  const availableSequences = useMemo(() => MODALITY_SEQUENCES[modality], [modality]);
  const [compareSequence, setCompareSequence] = useState<ModalitySequence>(() => {
    const firstAlt = MODALITY_SEQUENCES[modality].find((s) => s.id !== modalitySequence);
    return firstAlt?.id ?? modalitySequence;
  });

  useEffect(() => {
    if (!availableSequences.some((s) => s.id === modalitySequence)) {
      setModalitySequence(DEFAULT_SEQUENCE_BY_MODALITY[modality]);
    }
    const validCompare = availableSequences.find((s) => s.id === compareSequence && s.id !== modalitySequence);
    if (!validCompare) {
      const alt = availableSequences.find((s) => s.id !== modalitySequence) ?? availableSequences[0];
      setCompareSequence(alt.id);
    }
  }, [modality, modalitySequence, availableSequences, compareSequence, setModalitySequence]);

  const activeSequenceInfo = getSequenceOption(modalitySequence);
  const compareSequenceInfo = getSequenceOption(compareSequence);

  const crosshairNorm: [number, number, number] = [
    sagittalSlice / Math.max(dims.x - 1, 1),
    coronalSlice / Math.max(dims.y - 1, 1),
    axialSlice / Math.max(dims.z - 1, 1),
  ];

  const handleCrosshairPick = (plane: MprPlane, u: number, v: number) => {
    if (plane === "axial") {
      setSagittalSlice(Math.round(u * (dims.x - 1)));
      setCoronalSlice(Math.round(v * (dims.y - 1)));
    } else if (plane === "coronal") {
      setSagittalSlice(Math.round(u * (dims.x - 1)));
      setAxialSlice(Math.round((1 - v) * (dims.z - 1)));
    } else {
      setCoronalSlice(Math.round(u * (dims.y - 1)));
      setAxialSlice(Math.round((1 - v) * (dims.z - 1)));
    }
  };

  const getSliceForPlane = (p: MprPlane) => {
    if (p === "axial") return { idx: axialSlice, max: dims.z, set: setAxialSlice, title: "Axial View" };
    if (p === "coronal") return { idx: coronalSlice, max: dims.y, set: setCoronalSlice, title: "Coronal View" };
    return { idx: sagittalSlice, max: dims.x, set: setSagittalSlice, title: "Sagittal View" };
  };

  const activeCompareInfo = getSliceForPlane(comparePlane);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[350px_1fr] gap-4 h-full">
      {/* Clinician-Facing Control & Guidance Rail */}
      <aside className="flex flex-col gap-3.5 border border-sky-200 bg-white rounded-md p-4 overflow-y-auto shadow-xs">
        <div className="rounded border border-sky-100 bg-sky-50/70 p-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[11px] font-medium text-sky-700">
                {selectedProcedure.systemCategory} · {selectedProcedure.invasiveness[0]}
              </div>
              <div className="text-sm font-semibold text-slate-900">{selectedProcedure.name}</div>
            </div>
            <button
              onClick={onOpenGuide}
              title="Procedure Classification Guide"
              aria-label="Open clinical classification guide"
              className="p-1 rounded border border-sky-200 bg-white text-sky-700 hover:bg-sky-100 transition-colors"
            >
              <Info className="w-3.5 h-3.5" />
            </button>
          </div>
          <p className="text-xs text-slate-600 mt-1 leading-snug">{selectedProcedure.summary}</p>
        </div>

        {/* Modality & Sequence Selection */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <h2 className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-sky-600" />
              Imaging Modality &amp; Sequence
            </h2>
            <span className="text-[11px] font-mono text-slate-500">Patient Right Left</span>
          </div>

          <div className="grid grid-cols-2 gap-1.5 mb-2.5">
            {(
              [
                { id: "ct", label: "CT Scan" },
                { id: "mri_t2", label: "MRI" },
                { id: "ultrasound", label: "Ultrasound" },
                { id: "angiogram", label: "Angiogram" },
              ] as { id: ModalityMode; label: string }[]
            ).map((m) => (
              <button
                key={m.id}
                onClick={() => {
                  setModality(m.id);
                  setModalitySequence(DEFAULT_SEQUENCE_BY_MODALITY[m.id]);
                }}
                className={`px-2.5 py-2 text-xs font-medium rounded border transition-colors whitespace-nowrap ${
                  modality === m.id
                    ? "bg-sky-600 border-sky-600 text-white"
                    : "bg-sky-50/50 border-sky-200 text-slate-700 hover:bg-sky-100"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="rounded border border-sky-100 bg-sky-50/60 p-2">
            <div className="text-[10px] font-semibold uppercase tracking-wide text-sky-800 mb-1.5">
              Select Sequence
            </div>
            <div className="flex flex-wrap gap-1">
              {availableSequences.map((seq) => (
                <button
                  key={seq.id}
                  onClick={() => setModalitySequence(seq.id)}
                  className={`px-2 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap ${
                    modalitySequence === seq.id
                      ? "bg-sky-700 border-sky-700 text-white"
                      : "bg-white border-sky-200 text-slate-700 hover:bg-sky-100"
                  }`}
                >
                  {seq.shortLabel}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-600 mt-1.5 leading-snug">
              <span className="font-semibold text-slate-800">{activeSequenceInfo.label}:</span>{" "}
              {activeSequenceInfo.clinicalNote}
            </p>
          </div>
        </div>

        <div className="border-t border-sky-100 pt-3">
          <h2 className="text-xs font-semibold text-slate-800 mb-2 flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5 text-sky-600" />
            Tissue Contrast Window
          </h2>
          <div className="grid grid-cols-2 gap-1.5">
            {(
              [
                { id: "lung", label: "Lung Parenchyma" },
                { id: "soft_tissue", label: "Soft Tissue" },
                { id: "bone", label: "Bone / Spine" },
                { id: "vessels", label: "Vessels / Contrast" },
              ] as { id: HuPreset; label: string }[]
            ).map((p) => (
              <button
                key={p.id}
                onClick={() => setHuPreset(p.id)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap ${
                  huPreset === p.id
                    ? "bg-sky-100 border-sky-500 text-sky-900"
                    : "bg-white border-sky-200 text-slate-600 hover:bg-sky-50"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="border-t border-sky-100 pt-3">
          <h2 className="text-xs font-semibold text-slate-800 mb-2">Anatomical Overlays &amp; Distance</h2>
          <div className="grid grid-cols-2 gap-1.5 mb-2.5">
            <button
              onClick={() => setDepthMode("brea_disparity")}
              className={`px-2 py-1.5 text-[11px] font-medium rounded border transition-colors ${
                depthMode === "brea_disparity"
                  ? "bg-sky-100 border-sky-500 text-sky-900"
                  : "bg-white border-sky-200 text-slate-600"
              }`}
            >
              Near-Surface View
            </button>
            <button
              onClick={() => setDepthMode("metric_wall_distance")}
              className={`px-2 py-1.5 text-[11px] font-medium rounded border transition-colors ${
                depthMode === "metric_wall_distance"
                  ? "bg-sky-100 border-sky-500 text-sky-900"
                  : "bg-white border-sky-200 text-slate-600"
              }`}
            >
              Wall Distance (mm)
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs text-slate-700">
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={showAeroPath} onChange={(e) => setShowAeroPath(e.target.checked)} />
              Airway &amp; Vessels
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={showOutlines} onChange={(e) => setShowOutlines(e.target.checked)} />
              Target Outlines
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={showDepthOverlay} onChange={(e) => setShowDepthOverlay(e.target.checked)} />
              Depth Map Tint
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={showRibs} onChange={(e) => setShowRibs(e.target.checked)} />
              3D Rib Reference
            </label>
          </div>
        </div>

        {/* Live Instrument Tracking */}
        <div className="border-t border-sky-100 pt-3">
          <div className="flex items-center justify-between mb-2">
            <h2 className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
              <Navigation className="w-3.5 h-3.5 text-sky-600" />
              Instrument Guidance
            </h2>
            <span className="text-[11px] font-medium text-emerald-700 flex items-center gap-1">
              <Radio className="w-3 h-3" />
              {device?.connected ? "Tracking Active" : "Paused"}
            </span>
          </div>

          <div className="flex items-center gap-1 mb-2.5">
            {(
              [
                { id: "bronchoscope", label: "Scope / Catheter" },
                { id: "guidewire", label: "Guidewire" },
                { id: "biopsy_needle", label: "Biopsy Needle" },
              ] as { id: DeviceKind; label: string }[]
            ).map((d) => (
              <button
                key={d.id}
                onClick={() => onDeviceControl({ deviceType: d.id })}
                className={`flex-1 py-1.5 text-[11px] font-medium rounded border transition-colors ${
                  device?.deviceType === d.id
                    ? "bg-sky-600 border-sky-600 text-white"
                    : "bg-sky-50/50 border-sky-200 text-slate-700 hover:bg-sky-100"
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs font-mono mb-2.5 bg-sky-50/70 border border-sky-200 rounded p-2.5">
            <div>
              <div className="text-[10px] font-sans text-slate-500">Insertion Depth</div>
              <div className="text-sm font-semibold text-slate-900">
                {device ? `${device.insertionDepthMm.toFixed(1)} mm` : "--"}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-sans text-slate-500">To Target</div>
              <div className="text-sm font-semibold text-amber-700">
                {device ? `${device.targetDistanceMm.toFixed(1)} mm` : "--"}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-sans text-slate-500">Wall Margin</div>
              <div className="text-sm font-semibold text-sky-800">
                {device ? `${device.wallDistanceMm.toFixed(1)} mm` : "--"}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-sans text-slate-500">Vessel Safety Margin</div>
              <div
                className={`text-sm font-semibold ${
                  device && device.vesselClearanceMm < 4.0 ? "text-rose-600" : "text-emerald-700"
                }`}
              >
                {device ? `${device.vesselClearanceMm.toFixed(1)} mm` : "--"}
              </div>
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-600">Advance Along Planned Path</span>
              <button
                onClick={() => onDeviceControl({ autoNavigate: !device?.autoNavigate })}
                className="text-sky-700 hover:text-sky-900 font-medium"
              >
                {device?.autoNavigate ? "Manual Control" : "Resume Auto-Guide"}
              </button>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.98}
              step={0.01}
              value={device?.progress ?? 0.62}
              onChange={(e) => onDeviceControl({ autoNavigate: false, progress: Number(e.target.value) })}
              className="w-full h-1.5 cursor-pointer"
            />
          </div>
        </div>

        {/* Key Findings & Reference Slices */}
        <div className="border-t border-sky-100 pt-3">
          <h2 className="text-xs font-semibold text-slate-800 mb-2 flex items-center gap-1.5">
            <Crosshair className="w-3.5 h-3.5 text-amber-600" />
            Key Findings &amp; Slice Bookmarks
          </h2>
          <div className="space-y-1 max-h-40 overflow-y-auto pr-1">
            {metadata?.sliceSchedule.map((item) => (
              <button
                key={item.sliceIndex}
                onClick={() => setAxialSlice(item.sliceIndex)}
                className={`w-full text-left px-2.5 py-1.5 rounded border text-[11px] transition-colors flex items-center justify-between gap-2 ${
                  axialSlice === item.sliceIndex
                    ? "bg-sky-100 border-sky-500 text-slate-900 font-medium"
                    : "bg-white border-sky-100 text-slate-600 hover:bg-sky-50"
                }`}
              >
                <span className="truncate">
                  <span className={`font-mono mr-1.5 ${item.isKeySlice ? "text-amber-700 font-semibold" : "text-slate-400"}`}>
                    Z{item.sliceIndex + 1}
                  </span>
                  {item.label}
                </span>
                <span className="font-mono text-[10px] text-slate-500 shrink-0">
                  {(item.confidence * 100).toFixed(0)}%
                </span>
              </button>
            ))}
          </div>
        </div>
      </aside>

      {/* Main Viewport Area with Multi-View & Diff Toolbar */}
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border border-sky-200 bg-white rounded-md px-3 py-2 shadow-xs">
          {/* Layout / Diff Views */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold text-slate-600 mr-1">Image View:</span>
            {(
              [
                { id: "quad", label: "Quad 2×2", icon: Grid2x2 },
                { id: "focus", label: "Single Focus", icon: Maximize2 },
                { id: "compare", label: "Split Compare", icon: Columns2 },
                { id: "diff", label: "Diff Map (A−B)", icon: Diff },
              ] as const
            ).map((mode) => {
              const Icon = mode.icon;
              return (
                <button
                  key={mode.id}
                  onClick={() => setLayoutMode(mode.id)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded border transition-colors whitespace-nowrap ${
                    layoutMode === mode.id
                      ? "bg-sky-600 border-sky-600 text-white"
                      : "bg-sky-50/60 border-sky-200 text-slate-700 hover:bg-sky-100"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {mode.label}
                </button>
              );
            })}

            {layoutMode === "focus" && (
              <select
                value={focusTarget}
                onChange={(e) => setFocusTarget(e.target.value as MprPlane | "volume")}
                aria-label="Focus plane"
                className="ml-1 px-2 py-1 text-xs rounded border border-sky-200 bg-sky-50/40 text-slate-800 focus:outline-none focus:border-sky-500"
              >
                <option value="axial">Axial Plane</option>
                <option value="coronal">Coronal Plane</option>
                <option value="sagittal">Sagittal Plane</option>
                <option value="volume">3D Volume</option>
              </select>
            )}

            {(layoutMode === "compare" || layoutMode === "diff") && (
              <div className="flex flex-wrap items-center gap-1.5 ml-1">
                <select
                  value={comparePlane}
                  onChange={(e) => setComparePlane(e.target.value as MprPlane)}
                  aria-label="Comparison plane"
                  className="px-2 py-1 text-xs rounded border border-sky-200 bg-sky-50/40 text-slate-800 focus:outline-none focus:border-sky-500"
                >
                  <option value="axial">Axial</option>
                  <option value="coronal">Coronal</option>
                  <option value="sagittal">Sagittal</option>
                </select>
                <span className="text-[11px] text-slate-500">vs</span>
                <select
                  value={compareSequence}
                  onChange={(e) => setCompareSequence(e.target.value as ModalitySequence)}
                  aria-label="Comparison sequence"
                  className="px-2 py-1 text-xs rounded border border-sky-200 bg-sky-50/40 text-slate-800 focus:outline-none focus:border-sky-500"
                >
                  {availableSequences.map((seq) => (
                    <option key={seq.id} value={seq.id}>
                      {seq.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {/* Image Render Filter */}
          <div className="flex items-center gap-1">
            <span className="text-[11px] font-semibold text-slate-600 mr-1">Filter:</span>
            {(
              [
                { id: "standard", label: "Standard" },
                { id: "inverted", label: "Inverted" },
                { id: "high_contrast", label: "High-Contrast" },
                { id: "edge", label: "Edge" },
              ] as { id: ImageRenderFilter; label: string }[]
            ).map((f) => (
              <button
                key={f.id}
                onClick={() => setImageFilter(f.id)}
                className={`px-2 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap ${
                  imageFilter === f.id
                    ? "bg-sky-100 border-sky-500 text-sky-900"
                    : "bg-white border-sky-200 text-slate-600 hover:bg-sky-50"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {/* Layout: Quad 2x2 */}
        {layoutMode === "quad" && (
          <section className="grid grid-cols-1 md:grid-cols-2 gap-3 min-h-[560px]">
            <SingleMprCanvas
              plane="axial"
              title="Axial View"
              subtitle={activeSequenceInfo.shortLabel}
              sliceIndex={axialSlice}
              maxSlices={dims.z}
              onSliceChange={setAxialSlice}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={modalitySequence}
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={showAeroPath}
              showDepthOverlay={showDepthOverlay}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
            />

            <div className="border border-sky-200 bg-white rounded-md overflow-hidden flex flex-col shadow-xs">
              <div className="flex items-center justify-between px-3 py-1.5 border-b border-sky-100 bg-sky-50/80 text-xs">
                <span className="font-semibold text-slate-800">3D Anatomical Volume &amp; Trajectory</span>
                <span className="font-mono text-slate-600">
                  Tip ({device ? device.tipXyzMm.map((v) => v.toFixed(0)).join(", ") : "0,0,0"}) mm
                </span>
              </div>
              <div className="flex-1 min-h-[215px]">
                <ThreeVolumeView
                  device={device}
                  findings={metadata?.findings ?? []}
                  crosshairNorm={crosshairNorm}
                  modality={modality}
                  showAeroPath={showAeroPath}
                  showRibs={showRibs}
                />
              </div>
            </div>

            <SingleMprCanvas
              plane="coronal"
              title="Coronal View"
              subtitle={activeSequenceInfo.shortLabel}
              sliceIndex={coronalSlice}
              maxSlices={dims.y}
              onSliceChange={setCoronalSlice}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={modalitySequence}
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={showAeroPath}
              showDepthOverlay={showDepthOverlay}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
            />

            <SingleMprCanvas
              plane="sagittal"
              title="Sagittal View"
              subtitle={activeSequenceInfo.shortLabel}
              sliceIndex={sagittalSlice}
              maxSlices={dims.x}
              onSliceChange={setSagittalSlice}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={modalitySequence}
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={showAeroPath}
              showDepthOverlay={showDepthOverlay}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
            />
          </section>
        )}

        {/* Layout: Single Focus */}
        {layoutMode === "focus" && (
          <section className="min-h-[560px] flex flex-col">
            {focusTarget === "volume" ? (
              <div className="border border-sky-200 bg-white rounded-md overflow-hidden flex flex-col flex-1 shadow-xs">
                <div className="flex items-center justify-between px-3 py-2 border-b border-sky-100 bg-sky-50/80 text-xs">
                  <span className="font-semibold text-slate-800">3D Anatomical Volume &amp; Trajectory (Focus View)</span>
                  <span className="font-mono text-slate-600">
                    Tip ({device ? device.tipXyzMm.map((v) => v.toFixed(0)).join(", ") : "0,0,0"}) mm
                  </span>
                </div>
                <div className="flex-1 min-h-[500px]">
                  <ThreeVolumeView
                    device={device}
                    findings={metadata?.findings ?? []}
                    crosshairNorm={crosshairNorm}
                    modality={modality}
                    showAeroPath={showAeroPath}
                    showRibs={showRibs}
                  />
                </div>
              </div>
            ) : (
              (() => {
                const info = getSliceForPlane(focusTarget);
                return (
                  <SingleMprCanvas
                    plane={focusTarget}
                    title={`${info.title} (Focus)`}
                    subtitle={activeSequenceInfo.label}
                    sliceIndex={info.idx}
                    maxSlices={info.max}
                    onSliceChange={info.set}
                    crosshairNorm={crosshairNorm}
                    onCrosshairPick={handleCrosshairPick}
                    preset={huPreset}
                    modality={modality}
                    sequence={modalitySequence}
                    imageFilter={imageFilter}
                    depthMode={depthMode}
                    showAeroPath={showAeroPath}
                    showDepthOverlay={showDepthOverlay}
                    showOutlines={showOutlines}
                    metadata={metadata}
                    device={device}
                    tall
                  />
                );
              })()
            )}
          </section>
        )}

        {/* Layout: Split Compare (Sequence A vs Sequence B) */}
        {layoutMode === "compare" && (
          <section className="grid grid-cols-1 md:grid-cols-2 gap-3 min-h-[520px]">
            <SingleMprCanvas
              plane={comparePlane}
              title={`${activeCompareInfo.title} · A`}
              subtitle={activeSequenceInfo.label}
              sliceIndex={activeCompareInfo.idx}
              maxSlices={activeCompareInfo.max}
              onSliceChange={activeCompareInfo.set}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={modalitySequence}
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={showAeroPath}
              showDepthOverlay={showDepthOverlay}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
              tall
            />

            <SingleMprCanvas
              plane={comparePlane}
              title={`${activeCompareInfo.title} · B`}
              subtitle={compareSequenceInfo.label}
              sliceIndex={activeCompareInfo.idx}
              maxSlices={activeCompareInfo.max}
              onSliceChange={activeCompareInfo.set}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={compareSequence}
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={showAeroPath}
              showDepthOverlay={showDepthOverlay}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
              tall
            />
          </section>
        )}

        {/* Layout: Pixel Subtraction / Diff Map (|A - B|) */}
        {layoutMode === "diff" && (
          <section className="grid grid-cols-1 md:grid-cols-2 gap-3 min-h-[520px]">
            <SingleMprCanvas
              plane={comparePlane}
              title={`${activeCompareInfo.title} · Primary`}
              subtitle={activeSequenceInfo.label}
              sliceIndex={activeCompareInfo.idx}
              maxSlices={activeCompareInfo.max}
              onSliceChange={activeCompareInfo.set}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={modalitySequence}
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={showAeroPath}
              showDepthOverlay={showDepthOverlay}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
              tall
            />

            <SingleMprCanvas
              plane={comparePlane}
              title={`Difference Map · |${activeSequenceInfo.shortLabel} − ${compareSequenceInfo.shortLabel}|`}
              subtitle="Amber: A>B · Cyan: B>A"
              sliceIndex={activeCompareInfo.idx}
              maxSlices={activeCompareInfo.max}
              onSliceChange={activeCompareInfo.set}
              crosshairNorm={crosshairNorm}
              onCrosshairPick={handleCrosshairPick}
              preset={huPreset}
              modality={modality}
              sequence={modalitySequence}
              compareSequence={compareSequence}
              diffMode
              imageFilter={imageFilter}
              depthMode={depthMode}
              showAeroPath={false}
              showDepthOverlay={false}
              showOutlines={showOutlines}
              metadata={metadata}
              device={device}
              tall
            />
          </section>
        )}
      </div>
    </div>
  );
}
