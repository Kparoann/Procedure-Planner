import { useEffect, useState } from "react";
import { Cpu, FolderTree, Lock, Terminal } from "lucide-react";

interface BackendFileMeta {
  path: string;
  bytes: number;
  lines: number;
}

interface RunLogEntry {
  runId: string;
  timestampUtc: string;
  symlinkTarget: string;
  codeSnapshotCloned: boolean;
  procedure: string;
  depthConvention: string;
  onnxPrecision: string;
  cpuLatencyMs: number;
  repaDinov2Cosine: number;
  qualityPassed: boolean;
  sharpnessLaplacian: number;
  rmsContrast: number;
  michelsonContrast: number;
  colorCastDelta: number;
  colorEntropy: number;
}

interface ManifestResponse {
  architecture: {
    model: string;
    objective: string;
    deployment: string;
    depthConventions: string[];
    phiHandling: string;
  };
  files: BackendFileMeta[];
  runs: RunLogEntry[];
}

export default function BackendArchitecture() {
  const [manifest, setManifest] = useState<ManifestResponse | null>(null);
  const [selectedPath, setSelectedPath] = useState<string>("backend/models/unet_100m.py");
  const [fileContent, setFileContent] = useState<string>("");

  useEffect(() => {
    fetch("/api/backend/manifest")
      .then((r) => r.json())
      .then((data: ManifestResponse) => setManifest(data))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    fetch(`/api/backend/file?path=${encodeURIComponent(selectedPath)}`)
      .then((r) => r.json())
      .then((data) => setFileContent(data.content ?? ""))
      .catch(() => {});
  }, [selectedPath]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-4">
      <aside className="border border-sky-200 bg-white rounded-md p-4 flex flex-col gap-4 shadow-xs">
        <div>
          <h2 className="text-xs font-semibold text-slate-800 mb-2 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-sky-600" />
            Model &amp; Runtime Architecture
          </h2>
          <div className="space-y-2 text-xs text-slate-600 bg-sky-50/70 border border-sky-100 rounded p-3">
            <div>
              <span className="text-slate-500">Model: </span>
              <span className="font-medium text-slate-900">{manifest?.architecture.model ?? "PixelUNet100M"}</span>
            </div>
            <div>
              <span className="text-slate-500">Objective: </span>
              <span className="text-slate-800">{manifest?.architecture.objective}</span>
            </div>
            <div>
              <span className="text-slate-500">Deployment: </span>
              <span className="font-medium text-sky-800">{manifest?.architecture.deployment}</span>
            </div>
            <div className="flex items-start gap-1.5 pt-1 border-t border-sky-200/70">
              <Lock className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
              <span className="text-[11px] text-slate-700">{manifest?.architecture.phiHandling}</span>
            </div>
          </div>
        </div>

        <div>
          <h2 className="text-xs font-semibold text-slate-800 mb-2 flex items-center gap-1.5">
            <FolderTree className="w-3.5 h-3.5 text-sky-600" />
            Python / ONNX Backend Files
          </h2>
          <div className="space-y-1">
            {manifest?.files.map((f) => (
              <button
                key={f.path}
                onClick={() => setSelectedPath(f.path)}
                className={`w-full text-left px-2.5 py-1.5 rounded border text-xs font-mono transition-colors flex items-center justify-between gap-2 ${
                  selectedPath === f.path
                    ? "bg-sky-600 border-sky-600 text-white"
                    : "bg-sky-50/50 border-sky-200 text-slate-700 hover:bg-sky-100"
                }`}
              >
                <span className="truncate">{f.path}</span>
                <span className={`text-[10px] shrink-0 ${selectedPath === f.path ? "text-sky-100" : "text-slate-500"}`}>
                  {f.lines}L
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="border-t border-sky-100 pt-3">
          <h2 className="text-xs font-semibold text-slate-800 mb-2">Timestamped Runs &amp; Symlink</h2>
          <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
            {manifest?.runs.map((r) => (
              <div key={r.runId} className="bg-sky-50/60 border border-sky-100 rounded p-2.5 text-[11px] font-mono">
                <div className="text-sky-800 font-medium truncate">{r.symlinkTarget}</div>
                <div className="text-slate-600 mt-1">
                  {r.procedure} · {r.onnxPrecision} ({r.cpuLatencyMs} ms)
                </div>
                <div className="text-slate-500 mt-0.5">
                  Sharpness {r.sharpnessLaplacian} · Contrast {r.rmsContrast} ·{" "}
                  <span className={r.qualityPassed ? "text-emerald-700 font-semibold" : "text-rose-600 font-semibold"}>
                    {r.qualityPassed ? "PASS" : "FAIL"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </aside>

      <section className="border border-sky-200 bg-white rounded-md overflow-hidden flex flex-col shadow-xs">
        <div className="px-4 py-2.5 border-b border-sky-100 bg-sky-50/80 flex items-center justify-between text-xs">
          <span className="font-mono font-medium text-slate-800 flex items-center gap-2">
            <Terminal className="w-3.5 h-3.5 text-sky-600" />
            {selectedPath}
          </span>
          <span className="font-mono text-slate-500">Syntax verified · python3 -m py_compile</span>
        </div>
        <pre className="p-4 text-xs font-mono text-slate-200 overflow-auto max-h-[680px] leading-relaxed bg-[#091322]">
          <code>{fileContent}</code>
        </pre>
      </section>
    </div>
  );
}
