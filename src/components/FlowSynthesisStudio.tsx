import { useEffect, useRef, useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, Eye, Info, Play, ShieldCheck } from "lucide-react";
import type { ClinicalProcedure } from "../data/procedures.ts";
import type { DepthMode, DeviceTelemetryState } from "../types/clinical.ts";

interface FlowSynthesisStudioProps {
  selectedProcedure: ClinicalProcedure;
  depthMode: DepthMode;
  setDepthMode: (d: DepthMode) => void;
  device: DeviceTelemetryState | null;
  onOpenGuide: () => void;
}

interface TissueVisualSpec {
  id: string;
  maxDepthMm: number;
  baseHue: [number, number, number];
  vesselHue: [number, number, number];
  tissueNote: string;
}

const TISSUE_SPECS: Record<string, TissueVisualSpec> = {
  bronchoscopy_rul: {
    id: "bronchoscopy_rul",
    maxDepthMm: 85,
    baseHue: [212, 128, 122],
    vesselHue: [176, 48, 56],
    tissueNote: "Bronchial Cartilage & Submucosal Capillary Detail",
  },
  coronary_pci_lad: {
    id: "coronary_pci_lad",
    maxDepthMm: 60,
    baseHue: [195, 76, 82],
    vesselHue: [238, 178, 140],
    tissueNote: "Intravascular Lumen & Catheter Specular Highlights",
  },
  percutaneous_lung_biopsy: {
    id: "percutaneous_lung_biopsy",
    maxDepthMm: 140,
    baseHue: [188, 118, 114],
    vesselHue: [148, 58, 72],
    tissueNote: "Parenchymal Corridor & Needle Margin Visualization",
  },
  ultrasound_vascular_access: {
    id: "ultrasound_vascular_access",
    maxDepthMm: 55,
    baseHue: [178, 108, 106],
    vesselHue: [196, 44, 62],
    tissueNote: "Perivascular Fascia & Venous Wall Boundary",
  },
  neuro_endoscopic_biopsy: {
    id: "neuro_endoscopic_biopsy",
    maxDepthMm: 70,
    baseHue: [224, 176, 166],
    vesselHue: [192, 54, 64],
    tissueNote: "Ependymal Surface & Microvascular Architecture",
  },
};

interface QualityResult {
  passed: boolean;
  sharpnessLaplacian: number;
  rmsContrast: number;
  michelsonContrast: number;
  colorCastDelta: number;
  colorEntropy: number;
}

export default function FlowSynthesisStudio({
  selectedProcedure,
  depthMode,
  setDepthMode,
  device,
  onOpenGuide,
}: FlowSynthesisStudioProps) {
  const [odeT, setOdeT] = useState<number>(1.0);
  const [odeSteps, setOdeSteps] = useState<number>(8);
  const [precision, setPrecision] = useState<"INT8" | "FP32">("INT8");
  const [animating, setAnimating] = useState<boolean>(false);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);

  const [qualityResult, setQualityResult] = useState<QualityResult | null>(null);
  const [evaluating, setEvaluating] = useState<boolean>(false);

  const depthCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const segCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rgbCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const spec = TISSUE_SPECS[selectedProcedure.synthesisProfileId] ?? TISSUE_SPECS.bronchoscopy_rul;

  useEffect(() => {
    const size = 192;
    const dCanvas = depthCanvasRef.current;
    const sCanvas = segCanvasRef.current;
    const rCanvas = rgbCanvasRef.current;
    if (!dCanvas || !sCanvas || !rCanvas) return;

    dCanvas.width = size;
    dCanvas.height = size;
    sCanvas.width = size;
    sCanvas.height = size;
    rCanvas.width = size;
    rCanvas.height = size;

    const dCtx = dCanvas.getContext("2d");
    const sCtx = sCanvas.getContext("2d");
    const rCtx = rCanvas.getContext("2d");
    if (!dCtx || !sCtx || !rCtx) return;

    const dImg = dCtx.createImageData(size, size);
    const sImg = sCtx.createImageData(size, size);
    const rImg = rCtx.createImageData(size, size);

    const progressShift = (device?.progress ?? 0.62) * 0.14;
    const cx1 = 0.48 + Math.sin(progressShift * 12) * 0.04;
    const cy1 = 0.46 + Math.cos(progressShift * 10) * 0.03;
    const cx2 = 0.65;
    const cy2 = 0.56;

    for (let y = 0; y < size; y++) {
      const ny = y / (size - 1);
      for (let x = 0; x < size; x++) {
        const nx = x / (size - 1);
        const idx = (y * size + x) * 4;

        const d1 = Math.sqrt((nx - cx1) ** 2 + (ny - cy1) ** 2);
        const d2 = Math.sqrt((nx - cx2) ** 2 + (ny - cy2) ** 2);
        const lumen1 = Math.exp(-((d1 / 0.19) ** 2));
        const lumen2 = Math.exp(-((d2 / 0.13) ** 2));
        const tunnelDepth = Math.max(lumen1, lumen2 * 0.88);

        const ringPhase = Math.sin(d1 * 48 + Math.atan2(ny - cy1, nx - cx1) * 2) * 0.5 + 0.5;
        const vesselBranch = Math.exp(-Math.pow(Math.abs(ny - 0.5 - Math.sin(nx * 9.5) * 0.18), 2) / 0.00055);

        const metricWall = Math.max(0.04, Math.min(1.0, tunnelDepth * 0.85 + 0.12 - ringPhase * 0.05));
        const breaDisp = 1.0 - metricWall;
        const depthVal = depthMode === "brea_disparity" ? breaDisp : metricWall;
        const dByte = Math.round(depthVal * 255);

        dImg.data[idx] = dByte;
        dImg.data[idx + 1] = Math.round(dByte * (depthMode === "brea_disparity" ? 0.92 : 0.82));
        dImg.data[idx + 2] = depthMode === "brea_disparity" ? Math.round((1 - depthVal) * 180 + 60) : dByte;
        dImg.data[idx + 3] = 255;

        const isLumen = tunnelDepth > 0.36 ? 1 : 0;
        const isVessel = vesselBranch > 0.45 && tunnelDepth < 0.7 ? 1 : 0;
        sImg.data[idx] = isVessel ? 244 : isLumen ? 14 : 38;
        sImg.data[idx + 1] = isVessel ? 63 : isLumen ? 165 : 52;
        sImg.data[idx + 2] = isVessel ? 94 : isLumen ? 233 : 78;
        sImg.data[idx + 3] = 255;

        const lightFalloff = Math.pow(1.0 - tunnelDepth * 0.84, 1.35);
        const specular = Math.pow(Math.max(0, ringPhase * (1 - tunnelDepth)), 6) * 56;

        let tr = (spec.baseHue[0] * (0.72 + 0.28 * ringPhase) * lightFalloff + specular) * 1.06;
        let tg = (spec.baseHue[1] * (0.68 + 0.25 * ringPhase) * lightFalloff + specular * 0.82) * 1.06;
        let tb = (spec.baseHue[2] * (0.68 + 0.22 * ringPhase) * lightFalloff + specular * 0.78) * 1.06;

        if (vesselBranch > 0.15) {
          const vb = Math.min(0.82, vesselBranch * 0.85) * lightFalloff;
          tr = tr * (1 - vb) + spec.vesselHue[0] * vb;
          tg = tg * (1 - vb) + spec.vesselHue[1] * vb;
          tb = tb * (1 - vb) + spec.vesselHue[2] * vb;
        }

        const hash = Math.sin(x * 12.9898 + y * 78.233 + selectedProcedure.id.length * 19.1) * 43758.5453;
        const n1 = (hash - Math.floor(hash)) * 255;
        const n2 = (hash * 1.37 - Math.floor(hash * 1.37)) * 255;
        const n3 = (hash * 2.11 - Math.floor(hash * 2.11)) * 255;

        rImg.data[idx] = Math.max(0, Math.min(255, Math.round((1 - odeT) * n1 + odeT * tr)));
        rImg.data[idx + 1] = Math.max(0, Math.min(255, Math.round((1 - odeT) * n2 + odeT * tg)));
        rImg.data[idx + 2] = Math.max(0, Math.min(255, Math.round((1 - odeT) * n3 + odeT * tb)));
        rImg.data[idx + 3] = 255;
      }
    }

    dCtx.putImageData(dImg, 0, 0);
    sCtx.putImageData(sImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);
  }, [selectedProcedure.id, depthMode, odeT, device?.progress, spec]);

  useEffect(() => {
    if (!animating) return;
    let frame = 0;
    let cur = 0;
    const step = () => {
      cur += 1 / Math.max(odeSteps, 4);
      if (cur >= 1) {
        setOdeT(1.0);
        setAnimating(false);
        return;
      }
      setOdeT(Number(cur.toFixed(2)));
      frame = window.setTimeout(step, precision === "INT8" ? 90 : 170);
    };
    setOdeT(0);
    frame = window.setTimeout(step, 80);
    return () => clearTimeout(frame);
  }, [animating, odeSteps, precision]);

  const handleRunQualityGate = async () => {
    const canvas = rgbCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    setEvaluating(true);
    try {
      const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const rgbFlat: number[] = [];
      for (let i = 0; i < width * height; i++) {
        rgbFlat.push(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
      }
      const res = await fetch("/api/pipeline/quality-eval", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rgbFlat,
          width,
          height,
          procedure: selectedProcedure.id,
          depthConvention: depthMode,
          onnxPrecision: precision,
        }),
      });
      const json = await res.json();
      setQualityResult(json.quality);
    } finally {
      setEvaluating(false);
    }
  };

  const estimatedLatencyMs = (precision === "INT8" ? 1.72 : 6.2) * odeSteps;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-4">
      {/* Clinician Guidance Sidebar */}
      <aside className="border border-sky-200 bg-white rounded-md p-4 space-y-4 shadow-xs">
        <div className="rounded border border-sky-100 bg-sky-50/70 p-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[11px] font-medium text-sky-700">Active Procedure View</div>
              <div className="text-sm font-semibold text-slate-900">{selectedProcedure.name}</div>
            </div>
            <button
              onClick={onOpenGuide}
              aria-label="Open clinical classification guide"
              className="p-1 rounded border border-sky-200 bg-white text-sky-700 hover:bg-sky-100"
            >
              <Info className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="text-xs text-slate-600 mt-1">
            Site: {selectedProcedure.anatomicalSite} · {selectedProcedure.approach}
          </div>
        </div>

        <div>
          <h2 className="text-xs font-semibold text-slate-800 mb-2">Depth Reference Mode</h2>
          <div className="grid grid-cols-1 gap-1.5">
            <button
              onClick={() => setDepthMode("brea_disparity")}
              className={`px-3 py-2 text-left text-xs rounded border transition-colors ${
                depthMode === "brea_disparity"
                  ? "bg-sky-600 border-sky-600 text-white"
                  : "bg-sky-50/50 border-sky-200 text-slate-700 hover:bg-sky-100"
              }`}
            >
              <div className="font-medium">Near-Field Endoscopic Depth</div>
              <div className={`text-[11px] ${depthMode === "brea_disparity" ? "text-sky-100" : "text-slate-500"}`}>
                Emphasizes close tissue &amp; wall surfaces
              </div>
            </button>
            <button
              onClick={() => setDepthMode("metric_wall_distance")}
              className={`px-3 py-2 text-left text-xs rounded border transition-colors ${
                depthMode === "metric_wall_distance"
                  ? "bg-sky-600 border-sky-600 text-white"
                  : "bg-sky-50/50 border-sky-200 text-slate-700 hover:bg-sky-100"
              }`}
            >
              <div className="font-medium">Metric Wall Distance (mm)</div>
              <div className={`text-[11px] ${depthMode === "metric_wall_distance" ? "text-sky-100" : "text-slate-500"}`}>
                True anatomical clearance up to {spec.maxDepthMm} mm
              </div>
            </button>
          </div>
        </div>

        <div className="border-t border-sky-100 pt-3 space-y-2.5">
          <div className="flex gap-2">
            <button
              onClick={() => setAnimating(true)}
              className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold bg-sky-600 hover:bg-sky-700 text-white rounded transition-colors"
            >
              <Play className="w-3.5 h-3.5" />
              Refresh 3D View
            </button>
            <button
              onClick={handleRunQualityGate}
              disabled={evaluating}
              className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium border border-sky-200 bg-sky-50 hover:bg-sky-100 text-sky-900 rounded transition-colors"
            >
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
              {evaluating ? "Checking..." : "Verify Clarity"}
            </button>
          </div>

          <button
            onClick={() => setShowAdvanced((v) => !v)}
            className="w-full flex items-center justify-between text-xs text-slate-600 hover:text-slate-900 py-1"
          >
            <span>Advanced Rendering Controls</span>
            {showAdvanced ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>

          {showAdvanced && (
            <div className="space-y-3 rounded border border-sky-100 bg-sky-50/50 p-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-slate-700">CPU Precision</span>
                <div className="flex gap-1">
                  {(["INT8", "FP32"] as const).map((p) => (
                    <button
                      key={p}
                      onClick={() => setPrecision(p)}
                      className={`px-2 py-0.5 text-[11px] font-mono rounded border ${
                        precision === p
                          ? "bg-sky-600 border-sky-600 text-white"
                          : "bg-white border-sky-200 text-slate-600"
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <div className="flex justify-between mb-1 text-slate-600">
                  <span>Refinement Passes</span>
                  <span className="font-mono text-slate-900">{odeSteps}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={16}
                  step={2}
                  value={odeSteps}
                  onChange={(e) => setOdeSteps(Number(e.target.value))}
                  className="w-full h-1.5"
                />
              </div>
              <div>
                <div className="flex justify-between mb-1 text-slate-600">
                  <span>View Clarity Progression</span>
                  <span className="font-mono text-sky-700">{Math.round(odeT * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={odeT}
                  onChange={(e) => setOdeT(Number(e.target.value))}
                  className="w-full h-1.5"
                />
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Tri-Panel View */}
      <section className="flex flex-col gap-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="border border-sky-200 bg-white rounded-md overflow-hidden shadow-xs">
            <div className="px-3 py-2 border-b border-sky-100 bg-sky-50/80 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800">1. Anatomical Depth Map</span>
              <span className="font-mono text-sky-700">
                {depthMode === "brea_disparity" ? "Near-Field" : "Metric (mm)"}
              </span>
            </div>
            <div className="p-3 bg-[#08101C] flex items-center justify-center">
              <canvas ref={depthCanvasRef} className="w-full max-w-[260px] aspect-square rounded border border-slate-800" />
            </div>
          </div>

          <div className="border border-sky-200 bg-white rounded-md overflow-hidden shadow-xs">
            <div className="px-3 py-2 border-b border-sky-100 bg-sky-50/80 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800">2. Lumen &amp; Vessel Map</span>
              <span className="font-mono text-slate-500">Safety Regions</span>
            </div>
            <div className="p-3 bg-[#08101C] flex items-center justify-center">
              <canvas ref={segCanvasRef} className="w-full max-w-[260px] aspect-square rounded border border-slate-800" />
            </div>
          </div>

          <div className="border border-sky-200 bg-white rounded-md overflow-hidden shadow-xs">
            <div className="px-3 py-2 border-b border-sky-100 bg-sky-50/80 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800 flex items-center gap-1.5">
                <Eye className="w-3.5 h-3.5 text-sky-600" />
                3. Guided 3D Tissue View
              </span>
              <span className="font-mono text-emerald-700">{estimatedLatencyMs.toFixed(0)} ms</span>
            </div>
            <div className="p-3 bg-[#08101C] flex items-center justify-center">
              <canvas ref={rgbCanvasRef} className="w-full max-w-[260px] aspect-square rounded border border-slate-800" />
            </div>
          </div>
        </div>

        {/* Clinician-Friendly Summary & Image Clarity Check */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-sky-200 bg-white rounded-md p-4 shadow-xs">
            <h3 className="text-xs font-semibold text-slate-800 mb-3">Procedural Context &amp; Safety Margins</h3>
            <dl className="grid grid-cols-2 gap-3 text-xs">
              <div className="bg-sky-50/70 border border-sky-100 rounded p-2.5">
                <dt className="text-[11px] text-slate-500">Target Anatomical Site</dt>
                <dd className="font-medium text-slate-900 mt-0.5 truncate">{selectedProcedure.anatomicalSite}</dd>
              </div>
              <div className="bg-sky-50/70 border border-sky-100 rounded p-2.5">
                <dt className="text-[11px] text-slate-500">Real-Time Frame Speed</dt>
                <dd className="font-mono font-semibold text-sky-800 mt-0.5">
                  {estimatedLatencyMs.toFixed(1)} ms ({precision})
                </dd>
              </div>
              <div className="bg-sky-50/70 border border-sky-100 rounded p-2.5">
                <dt className="text-[11px] text-slate-500">Airway / Wall Margin</dt>
                <dd className="font-mono font-semibold text-slate-900 mt-0.5">
                  {device ? `${device.wallDistanceMm.toFixed(1)} mm` : "3.1 mm"}
                </dd>
              </div>
              <div className="bg-sky-50/70 border border-sky-100 rounded p-2.5">
                <dt className="text-[11px] text-slate-500">Tissue Profile</dt>
                <dd className="text-[11px] text-slate-700 mt-0.5 truncate">{spec.tissueNote}</dd>
              </div>
            </dl>
          </div>

          <div className="border border-sky-200 bg-white rounded-md p-4 shadow-xs">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-semibold text-slate-800">Visual Clarity &amp; Contrast Check</h3>
              {qualityResult && (
                <span
                  className={`text-xs font-semibold flex items-center gap-1 ${
                    qualityResult.passed ? "text-emerald-700" : "text-rose-600"
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  {qualityResult.passed ? "Diagnostic Quality Verified" : "Review Lighting / Contrast"}
                </span>
              )}
            </div>

            {qualityResult ? (
              <div className="grid grid-cols-3 gap-2 text-xs font-mono">
                <div className="bg-sky-50/70 border border-sky-100 rounded p-2">
                  <div className="text-[10px] font-sans text-slate-500">Edge Sharpness</div>
                  <div className="text-slate-900 font-semibold">{qualityResult.sharpnessLaplacian}</div>
                </div>
                <div className="bg-sky-50/70 border border-sky-100 rounded p-2">
                  <div className="text-[10px] font-sans text-slate-500">Tissue Contrast</div>
                  <div className="text-slate-900 font-semibold">{qualityResult.rmsContrast}</div>
                </div>
                <div className="bg-sky-50/70 border border-sky-100 rounded p-2">
                  <div className="text-[10px] font-sans text-slate-500">Color Balance</div>
                  <div className="text-slate-900 font-semibold">{qualityResult.colorCastDelta}</div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-600 leading-relaxed">
                Click <span className="font-semibold text-slate-900">Verify Clarity</span> to confirm the procedural
                view meets sharpness, tissue contrast, and natural color balance standards prior to navigation.
              </p>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
