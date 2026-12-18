import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { Download, FileText, GitBranch, Info, ScanSearch, Upload } from "lucide-react";
import type {
  ClinicalProcedure,
  InvasivenessClass,
  PerioperativePhase,
  ProcedurePurpose,
  UrgencyLevel,
} from "../data/procedures.ts";
import {
  MODALITY_SEQUENCES,
  type DecodedFinding,
  type DeviceTelemetryState,
  type DiagnosticImageViewMode,
  type ImagingAnalysisResult,
} from "../types/clinical.ts";

interface DiagnosticReaderProps {
  selectedProcedure: ClinicalProcedure;
  activeInvasiveness: InvasivenessClass;
  activePurpose: ProcedurePurpose;
  urgency: UrgencyLevel;
  phase: PerioperativePhase;
  device: DeviceTelemetryState | null;
  onSyncFindings?: (findings: DecodedFinding[]) => void;
  onOpenGuide: () => void;
}

type DiagnosticImagingType = "xray" | "ct" | "mri" | "ultrasound" | "angiogram";

interface SequenceChoice {
  id: string;
  label: string;
  modalityText: string;
  windowText: string;
}

const IMAGING_TYPE_SEQUENCES: Record<DiagnosticImagingType, { label: string; sequences: SequenceChoice[] }> = {
  xray: {
    label: "Radiograph (X-Ray)",
    sequences: [
      { id: "cxr_pa", label: "PA Erect", modalityText: "Chest Radiograph (PA Erect)", windowText: "Standard Radiographic Contrast" },
      { id: "cxr_ap", label: "AP Portable", modalityText: "Chest Radiograph (AP Portable)", windowText: "Bedside Soft Tissue Contrast" },
      { id: "cxr_lat", label: "Lateral", modalityText: "Chest Radiograph (Lateral)", windowText: "Retrosternal & Retrocardiac Window" },
      { id: "cxr_des", label: "Bone-Suppressed", modalityText: "Dual-Energy Bone-Suppressed Radiograph", windowText: "Soft Tissue Parenchymal Window" },
    ],
  },
  ct: {
    label: "CT Scan",
    sequences: MODALITY_SEQUENCES.ct.map((s) => ({
      id: s.id,
      label: s.shortLabel,
      modalityText: `Thoracic CT — ${s.label}`,
      windowText: s.clinicalNote,
    })),
  },
  mri: {
    label: "MRI",
    sequences: MODALITY_SEQUENCES.mri_t2.map((s) => ({
      id: s.id,
      label: s.shortLabel,
      modalityText: `Diagnostic MRI — ${s.label}`,
      windowText: s.clinicalNote,
    })),
  },
  ultrasound: {
    label: "Ultrasound",
    sequences: MODALITY_SEQUENCES.ultrasound.map((s) => ({
      id: s.id,
      label: s.shortLabel,
      modalityText: `Ultrasound — ${s.label}`,
      windowText: s.clinicalNote,
    })),
  },
  angiogram: {
    label: "Angiogram",
    sequences: MODALITY_SEQUENCES.angiogram.map((s) => ({
      id: s.id,
      label: s.shortLabel,
      modalityText: `Angiography — ${s.label}`,
      windowText: s.clinicalNote,
    })),
  },
};

interface SampleStudy {
  id: string;
  label: string;
  imagingType: DiagnosticImagingType;
  defaultSeqId: string;
  path: string;
}

const SAMPLE_STUDIES: SampleStudy[] = [
  {
    id: "cxr",
    label: "Chest X-Ray (PA)",
    imagingType: "xray",
    defaultSeqId: "cxr_pa",
    path: "/src/assets/images/sample_chest_xray_1795017773132.jpg",
  },
  {
    id: "angio",
    label: "Coronary Angiogram",
    imagingType: "angiogram",
    defaultSeqId: "angio_dsa",
    path: "/src/assets/images/sample_coronary_angiogram_1795017774271.jpg",
  },
  {
    id: "us",
    label: "Ultrasound Scan",
    imagingType: "ultrasound",
    defaultSeqId: "us_bmode",
    path: "/src/assets/images/sample_ultrasound_scan_1795017774543.jpg",
  },
  {
    id: "mri",
    label: "Brain MRI (T2)",
    imagingType: "mri",
    defaultSeqId: "mri_t2",
    path: "/src/assets/images/sample_axial_mri_1795017774984.jpg",
  },
];

const FINDING_COLORS = ["#f59e0b", "#0284c7", "#e11d48", "#059669", "#7c3aed"];

export default function DiagnosticReader({
  selectedProcedure,
  activeInvasiveness,
  activePurpose,
  urgency,
  phase,
  device,
  onSyncFindings,
  onOpenGuide,
}: DiagnosticReaderProps) {
  const [selectedSample, setSelectedSample] = useState<SampleStudy>(SAMPLE_STUDIES[0]);
  const [imagingType, setImagingType] = useState<DiagnosticImagingType>(SAMPLE_STUDIES[0].imagingType);
  const [selectedSequenceId, setSelectedSequenceId] = useState<string>(SAMPLE_STUDIES[0].defaultSeqId);
  const [imageViewMode, setImageViewMode] = useState<DiagnosticImageViewMode>("standard");
  const [splitRatio, setSplitRatio] = useState<number>(50);

  const [uploadedDataUrl, setUploadedDataUrl] = useState<string | null>(null);
  const [uploadedMime, setUploadedMime] = useState<string>("image/jpeg");
  const [modalityHint, setModalityHint] = useState<string>(
    IMAGING_TYPE_SEQUENCES[SAMPLE_STUDIES[0].imagingType].sequences[0].modalityText,
  );
  const [windowPresetLabel, setWindowPresetLabel] = useState<string>(
    IMAGING_TYPE_SEQUENCES[SAMPLE_STUDIES[0].imagingType].sequences[0].windowText,
  );
  const [procedureContext, setProcedureContext] = useState<string>(
    `${selectedProcedure.name} (${selectedProcedure.anatomicalSite})`,
  );

  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<ImagingAnalysisResult | null>(null);
  const [activeFindingId, setActiveFindingId] = useState<string | null>(null);

  const [templateType, setTemplateType] = useState<"pre_procedure" | "intra_procedure" | "post_procedure">(
    phase === "Preoperative" ? "pre_procedure" : phase === "Intraoperative" ? "intra_procedure" : "post_procedure",
  );
  const [drafting, setDrafting] = useState(false);
  const [reportText, setReportText] = useState<string>("");
  const [reportTitle, setReportTitle] = useState<string>("");
  const [criticalAlerts, setCriticalAlerts] = useState<string[]>([]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeImageSrc = uploadedDataUrl ?? selectedSample.path;
  const availableSequences = IMAGING_TYPE_SEQUENCES[imagingType].sequences;

  useEffect(() => {
    setProcedureContext(`${selectedProcedure.name} (${selectedProcedure.anatomicalSite})`);
  }, [selectedProcedure]);

  useEffect(() => {
    if (imageViewMode === "standard") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      const maxDim = 512;
      const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight, 1));
      const w = Math.max(64, Math.round(img.naturalWidth * scale));
      const h = Math.max(64, Math.round(img.naturalHeight * scale));
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(img, 0, 0, w, h);
      const src = ctx.getImageData(0, 0, w, h);
      const out = ctx.createImageData(w, h);
      const d = src.data;
      const n = w * h;
      const luma = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const p4 = i * 4;
        luma[i] = 0.299 * d[p4] + 0.587 * d[p4 + 1] + 0.114 * d[p4 + 2];
      }

      const splitCol = Math.round((splitRatio / 100) * w);

      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          const idx = r * w + c;
          const p4 = idx * 4;
          const origR = d[p4];
          const origG = d[p4 + 1];
          const origB = d[p4 + 2];

          const useOriginalLeft = imageViewMode === "split_compare" && c < splitCol;
          if (useOriginalLeft) {
            out.data[p4] = origR;
            out.data[p4 + 1] = origG;
            out.data[p4 + 2] = origB;
            out.data[p4 + 3] = 255;
            continue;
          }

          if (imageViewMode === "inverted") {
            out.data[p4] = 255 - origR;
            out.data[p4 + 1] = 255 - origG;
            out.data[p4 + 2] = 255 - origB;
            out.data[p4 + 3] = 255;
          } else if (imageViewMode === "high_contrast") {
            out.data[p4] = Math.max(0, Math.min(255, Math.round((origR - 128) * 1.7 + 128)));
            out.data[p4 + 1] = Math.max(0, Math.min(255, Math.round((origG - 128) * 1.7 + 128)));
            out.data[p4 + 2] = Math.max(0, Math.min(255, Math.round((origB - 128) * 1.7 + 128)));
            out.data[p4 + 3] = 255;
          } else {
            // edge_diff or split_compare right side: Sobel structural difference overlay
            if (r === 0 || r === h - 1 || c === 0 || c === w - 1) {
              out.data[p4] = origR;
              out.data[p4 + 1] = origG;
              out.data[p4 + 2] = origB;
              out.data[p4 + 3] = 255;
            } else {
              const gx =
                -luma[(r - 1) * w + (c - 1)] +
                luma[(r - 1) * w + (c + 1)] -
                2 * luma[r * w + (c - 1)] +
                2 * luma[r * w + (c + 1)] -
                luma[(r + 1) * w + (c - 1)] +
                luma[(r + 1) * w + (c + 1)];
              const gy =
                -luma[(r - 1) * w + (c - 1)] -
                2 * luma[(r - 1) * w + c] -
                luma[(r - 1) * w + (c + 1)] +
                luma[(r + 1) * w + (c - 1)] +
                2 * luma[(r + 1) * w + c] +
                luma[(r + 1) * w + (c + 1)];
              const mag = Math.min(255, Math.sqrt(gx * gx + gy * gy) * 1.25);
              out.data[p4] = Math.min(255, Math.round(origR * 0.25 + mag * 0.85));
              out.data[p4 + 1] = Math.min(255, Math.round(origG * 0.35 + mag * 1.05));
              out.data[p4 + 2] = Math.min(255, Math.round(origB * 0.45 + mag * 1.15));
              out.data[p4 + 3] = 255;
            }
          }
        }
      }
      ctx.putImageData(out, 0, 0);
    };
    img.src = activeImageSrc;
    return () => {
      cancelled = true;
    };
  }, [activeImageSrc, imageViewMode, splitRatio]);

  const handleSelectImagingType = (type: DiagnosticImagingType) => {
    setImagingType(type);
    const firstSeq = IMAGING_TYPE_SEQUENCES[type].sequences[0];
    setSelectedSequenceId(firstSeq.id);
    setModalityHint(firstSeq.modalityText);
    setWindowPresetLabel(firstSeq.windowText);
  };

  const handleSelectSequence = (seq: SequenceChoice) => {
    setSelectedSequenceId(seq.id);
    setModalityHint(seq.modalityText);
    setWindowPresetLabel(seq.windowText);
  };

  const handleFileUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadedMime(file.type || "image/png");
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setUploadedDataUrl(reader.result);
        setAnalysis(null);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleAnalyze = async () => {
    setAnalyzing(true);
    setAnalysisError(null);
    try {
      const payload: Record<string, string> = {
        modalityHint,
        procedureContext: `${selectedProcedure.name} — ${selectedProcedure.systemCategory} (${activeInvasiveness}, ${activePurpose}, ${urgency}, ${phase})`,
        windowPreset: windowPresetLabel,
      };
      if (uploadedDataUrl) {
        payload.base64Data = uploadedDataUrl.split(",")[1] ?? "";
        payload.mimeType = uploadedMime;
      } else {
        payload.samplePath = selectedSample.path;
      }

      const res = await fetch("/api/analyze-imaging", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || "Analysis failed.");
      setAnalysis(json);
      if (json.findings?.[0]?.id) setActiveFindingId(json.findings[0].id);
      if (onSyncFindings && Array.isArray(json.findings)) onSyncFindings(json.findings);
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : "Failed to analyze image.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleDraftReport = async () => {
    setDrafting(true);
    setAnalysisError(null);
    try {
      const res = await fetch("/api/draft-report", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          templateType,
          modality: analysis?.modalityDetected ?? modalityHint,
          windowPreset: windowPresetLabel,
          procedureName: `${selectedProcedure.name} — System: ${selectedProcedure.systemCategory} · Class: ${activeInvasiveness} · Type: ${activePurpose} · Site: ${selectedProcedure.anatomicalSite} (${urgency} · ${selectedProcedure.approach} · ${selectedProcedure.cptGroup} · Root Op: ${selectedProcedure.rootOperation})`,
          findings: analysis?.findings ?? [],
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || "Report generation failed.");
      setReportTitle(json.title || "Clinical Procedure Report");
      setReportText(json.reportMarkdown || "");
      setCriticalAlerts(Array.isArray(json.criticalAlerts) ? json.criticalAlerts : []);
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : "Failed to draft clinical report.");
    } finally {
      setDrafting(false);
    }
  };

  const handleDownloadReport = () => {
    if (!reportText) return;
    const blob = new Blob([`# ${reportTitle}\n\n${reportText}`], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${selectedProcedure.id}_${templateType}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[460px_1fr] gap-4">
      {/* Left: Scan Selector, Modality Sequences & Diff Views */}
      <section className="border border-sky-200 bg-white rounded-md p-4 flex flex-col gap-3 shadow-xs">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-slate-800">Diagnostic Study (Patient Right on Left)</h2>
          <label className="flex items-center gap-1.5 text-xs text-sky-700 hover:text-sky-900 cursor-pointer font-medium">
            <Upload className="w-3.5 h-3.5" />
            Upload Scan
            <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
          </label>
        </div>

        {/* Sample Studies */}
        <div className="grid grid-cols-2 gap-1.5">
          {SAMPLE_STUDIES.map((s) => (
            <button
              key={s.id}
              onClick={() => {
                setSelectedSample(s);
                setUploadedDataUrl(null);
                setImagingType(s.imagingType);
                const seq =
                  IMAGING_TYPE_SEQUENCES[s.imagingType].sequences.find((opt) => opt.id === s.defaultSeqId) ??
                  IMAGING_TYPE_SEQUENCES[s.imagingType].sequences[0];
                setSelectedSequenceId(seq.id);
                setModalityHint(seq.modalityText);
                setWindowPresetLabel(seq.windowText);
                setAnalysis(null);
              }}
              className={`px-2.5 py-1.5 text-xs font-medium rounded border text-left transition-colors truncate ${
                !uploadedDataUrl && selectedSample.id === s.id
                  ? "bg-sky-600 border-sky-600 text-white"
                  : "bg-sky-50/50 border-sky-200 text-slate-700 hover:bg-sky-100"
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>

        {/* Imaging Type & Sequence Selector */}
        <div className="rounded border border-sky-100 bg-sky-50/60 p-2.5 space-y-2">
          <div className="flex flex-wrap items-center gap-1">
            {(Object.keys(IMAGING_TYPE_SEQUENCES) as DiagnosticImagingType[]).map((t) => (
              <button
                key={t}
                onClick={() => handleSelectImagingType(t)}
                className={`px-2 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap ${
                  imagingType === t
                    ? "bg-sky-600 border-sky-600 text-white"
                    : "bg-white border-sky-200 text-slate-700 hover:bg-sky-100"
                }`}
              >
                {IMAGING_TYPE_SEQUENCES[t].label}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-1 pt-1 border-t border-sky-200/60">
            <span className="text-[10px] font-semibold uppercase tracking-wide text-sky-800 mr-1">Sequence:</span>
            {availableSequences.map((seq) => (
              <button
                key={seq.id}
                onClick={() => handleSelectSequence(seq)}
                className={`px-2 py-0.5 text-[11px] font-medium rounded border transition-colors whitespace-nowrap ${
                  selectedSequenceId === seq.id
                    ? "bg-sky-700 border-sky-700 text-white"
                    : "bg-white border-sky-200 text-slate-700 hover:bg-sky-100"
                }`}
              >
                {seq.label}
              </button>
            ))}
          </div>
        </div>

        {/* Image View Mode Switcher */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1">
            {(
              [
                { id: "standard", label: "Standard" },
                { id: "inverted", label: "Inverted" },
                { id: "high_contrast", label: "High-Contrast" },
                { id: "edge_diff", label: "Edge / Diff" },
                { id: "split_compare", label: "Split Compare" },
              ] as { id: DiagnosticImageViewMode; label: string }[]
            ).map((mode) => (
              <button
                key={mode.id}
                onClick={() => setImageViewMode(mode.id)}
                className={`px-2 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap ${
                  imageViewMode === mode.id
                    ? "bg-sky-100 border-sky-500 text-sky-900"
                    : "bg-white border-sky-200 text-slate-600 hover:bg-sky-50"
                }`}
              >
                {mode.label}
              </button>
            ))}
          </div>
          {imageViewMode === "split_compare" && (
            <div className="flex items-center gap-1.5 text-[11px] text-slate-600">
              <span>Split</span>
              <input
                type="range"
                min={10}
                max={90}
                value={splitRatio}
                onChange={(e) => setSplitRatio(Number(e.target.value))}
                aria-label="Split compare divider"
                className="w-16 h-1.5 cursor-pointer"
              />
            </div>
          )}
        </div>

        {/* Image Viewport */}
        <div className="relative aspect-square w-full bg-[#08101C] border border-sky-200 rounded overflow-hidden">
          {imageViewMode === "standard" ? (
            <img
              src={activeImageSrc}
              alt={modalityHint}
              referrerPolicy="no-referrer"
              className="h-full w-full object-contain"
            />
          ) : (
            <canvas ref={canvasRef} className="h-full w-full object-contain" />
          )}

          {imageViewMode === "split_compare" && (
            <div
              className="pointer-events-none absolute top-0 bottom-0 w-px bg-sky-400"
              style={{ left: `${splitRatio}%` }}
            >
              <span className="absolute top-2 -left-14 bg-[#08101C]/80 text-[10px] font-mono text-slate-200 px-1.5 py-0.5 rounded">
                Orig
              </span>
              <span className="absolute top-2 left-1.5 bg-[#08101C]/80 text-[10px] font-mono text-sky-300 px-1.5 py-0.5 rounded">
                Diff
              </span>
            </div>
          )}

          <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox="0 0 100 100" preserveAspectRatio="none">
            {analysis?.findings.map((finding, idx) => {
              const color = FINDING_COLORS[idx % FINDING_COLORS.length];
              const isSelected = activeFindingId === finding.id;
              const pts = finding.outlinePolygon?.map((p) => `${p.x},${p.y}`).join(" ");
              if (!pts) return null;
              const anchor = finding.outlinePolygon[0] ?? { x: 10, y: 10 };
              return (
                <g key={finding.id}>
                  <polygon
                    points={pts}
                    fill={isSelected ? `${color}28` : "none"}
                    stroke={color}
                    strokeWidth={isSelected ? "0.85" : "0.55"}
                  />
                  <text
                    x={Math.min(72, Math.max(4, anchor.x))}
                    y={Math.max(6, anchor.y - 1.5)}
                    fill={color}
                    fontSize="3.2"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {finding.id} {(finding.confidence * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}
          </svg>

          <span className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-xs font-mono font-semibold text-sky-300">
            R
          </span>
          <span className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-xs font-mono font-semibold text-slate-300">
            L
          </span>
        </div>

        <div className="grid grid-cols-1 gap-2 text-xs">
          <input
            type="text"
            value={modalityHint}
            onChange={(e) => setModalityHint(e.target.value)}
            placeholder="Imaging Modality & Sequence"
            className="w-full px-3 py-2 rounded border border-sky-200 bg-sky-50/40 text-slate-900 focus:outline-none focus:border-sky-500"
          />
          <input
            type="text"
            value={procedureContext}
            onChange={(e) => setProcedureContext(e.target.value)}
            placeholder="Procedure & Clinical Indication"
            className="w-full px-3 py-2 rounded border border-sky-200 bg-sky-50/40 text-slate-900 focus:outline-none focus:border-sky-500"
          />
          <button
            onClick={handleAnalyze}
            disabled={analyzing}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded bg-sky-600 hover:bg-sky-700 disabled:opacity-60 text-white font-semibold transition-colors"
          >
            <ScanSearch className="w-4 h-4" />
            {analyzing ? "Reading Scan & Outlining Findings..." : "Read Scan & Outline Findings"}
          </button>
        </div>

        {analysisError && (
          <div className="text-xs text-rose-700 border border-rose-200 bg-rose-50 rounded p-2.5">{analysisError}</div>
        )}
      </section>

      {/* Right: Findings + Perioperative Procedure Report Drafter */}
      <section className="flex flex-col gap-4">
        <div className="border border-sky-200 bg-white rounded-md p-4 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <h2 className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
              <GitBranch className="w-3.5 h-3.5 text-sky-600" />
              Findings, Confidence &amp; Anatomical Relationships
            </h2>
            {analysis && (
              <span className="text-xs font-mono text-slate-500">
                {analysis.modalityDetected} · {analysis.anatomicalSite}
              </span>
            )}
          </div>

          {analysis ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {analysis.findings.map((f, idx) => {
                const color = FINDING_COLORS[idx % FINDING_COLORS.length];
                return (
                  <div
                    key={f.id}
                    onClick={() => setActiveFindingId(f.id)}
                    className={`cursor-pointer rounded border p-3 transition-colors ${
                      activeFindingId === f.id
                        ? "border-sky-500 bg-sky-50/80"
                        : "border-sky-100 bg-white hover:border-sky-300"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2 mb-1.5">
                      <div>
                        <span className="font-mono text-xs font-semibold mr-1.5" style={{ color }}>
                          {f.id}
                        </span>
                        <span className="text-sm font-semibold text-slate-900">{f.label}</span>
                      </div>
                      <span className="font-mono text-xs font-semibold text-emerald-700 shrink-0">
                        {(f.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-500 mb-2">
                      {f.category} · {f.severity} · Slice Z{f.sliceIndex}
                    </div>
                    <div className="text-xs text-slate-700 mb-2">
                      <span className="text-slate-500">Path: </span>
                      {f.anatomicalPath}
                    </div>
                    <ul className="space-y-1 border-t border-sky-100 pt-2 text-[11px] text-slate-600">
                      {f.relationships.map((rel, rIdx) => (
                        <li key={rIdx} className="flex justify-between gap-2">
                          <span className="truncate">
                            {rel.relation} <span className="font-medium text-slate-900">{rel.targetStructure}</span>
                          </span>
                          <span className="font-mono text-sky-700 shrink-0">{rel.distanceMm} mm</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-xs text-slate-600">
              Select a study, imaging sequence, or upload an image and click{" "}
              <span className="font-semibold text-slate-900">Read Scan &amp; Outline Findings</span> to map anatomical
              structures, relationships, and pathway clearances.
            </p>
          )}
        </div>

        {/* Procedure & Post-Procedure Report Drafter */}
        <div className="border border-sky-200 bg-white rounded-md p-4 flex-1 flex flex-col gap-3 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h2 className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                <FileText className="w-3.5 h-3.5 text-sky-600" />
                Procedure &amp; Post-Procedure Report
              </h2>
              <button
                onClick={onOpenGuide}
                aria-label="Open documentation and coding guide"
                className="text-sky-600 hover:text-sky-800"
              >
                <Info className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="flex items-center gap-1.5">
              {(
                [
                  { id: "pre_procedure", label: "Preoperative" },
                  { id: "intra_procedure", label: "Intraoperative" },
                  { id: "post_procedure", label: "Postoperative" },
                ] as const
              ).map((tpl) => (
                <button
                  key={tpl.id}
                  onClick={() => setTemplateType(tpl.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors ${
                    templateType === tpl.id
                      ? "bg-sky-600 border-sky-600 text-white"
                      : "bg-sky-50/60 border-sky-200 text-slate-700 hover:bg-sky-100"
                  }`}
                >
                  {tpl.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 bg-sky-50/70 border border-sky-100 rounded px-3 py-2">
            <span>
              <strong className="text-slate-900">{selectedProcedure.name}</strong> · {urgency} ·{" "}
              <span className="font-mono text-sky-800">{selectedProcedure.cptGroup}</span> · Depth{" "}
              <span className="font-mono">{device?.insertionDepthMm.toFixed(1) ?? "0.0"} mm</span>
            </span>
            <div className="flex items-center gap-2">
              <button
                onClick={handleDraftReport}
                disabled={drafting}
                className="px-3.5 py-1.5 rounded bg-sky-600 hover:bg-sky-700 disabled:opacity-60 text-white font-semibold transition-colors"
              >
                {drafting ? "Drafting Report..." : "Draft Clinical Report"}
              </button>
              {reportText && (
                <button
                  onClick={handleDownloadReport}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export .MD
                </button>
              )}
            </div>
          </div>

          {criticalAlerts.length > 0 && (
            <div className="border border-amber-200 bg-amber-50 rounded p-2.5 text-xs text-amber-900">
              <div className="font-semibold mb-1">Safety &amp; Clearance Alerts:</div>
              <ul className="list-disc pl-4 space-y-0.5">
                {criticalAlerts.map((alert, i) => (
                  <li key={i}>{alert}</li>
                ))}
              </ul>
            </div>
          )}

          <textarea
            value={reportText}
            onChange={(e) => setReportText(e.target.value)}
            rows={12}
            placeholder="Structured preoperative, intraoperative, or postoperative clinical report will appear here..."
            className="w-full flex-1 rounded border border-sky-200 bg-sky-50/30 p-3 text-xs font-mono text-slate-800 leading-relaxed focus:outline-none focus:border-sky-500"
          />
        </div>
      </section>
    </div>
  );
}
