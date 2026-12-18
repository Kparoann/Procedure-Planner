import { useEffect, useState } from "react";
import { Info } from "lucide-react";
import {
  CLINICAL_PROCEDURES,
  type ClinicalProcedure,
  type InvasivenessClass,
  type PerioperativePhase,
  type ProcedurePurpose,
  type UrgencyLevel,
} from "./data/procedures.ts";
import {
  DEFAULT_SEQUENCE_BY_MODALITY,
  getSequenceOption,
  type DepthMode,
  type DeviceTelemetryState,
  type HuPreset,
  type ModalityMode,
  type ModalitySequence,
  type VolumeMetadata,
  type WorkspaceTab,
} from "./types/clinical.ts";
import ProcedureSelectorBar from "./components/ProcedureSelectorBar.tsx";
import ClinicalGuideModal from "./components/ClinicalGuideModal.tsx";
import MPRWorkstation from "./components/MPRWorkstation.tsx";
import FlowSynthesisStudio from "./components/FlowSynthesisStudio.tsx";
import DiagnosticReader from "./components/DiagnosticReader.tsx";
import BackendArchitecture from "./components/BackendArchitecture.tsx";

export default function App() {
  const initialProc = CLINICAL_PROCEDURES.find((p) => p.id === "guided_biopsies") ?? CLINICAL_PROCEDURES[0];

  const [activeTab, setActiveTab] = useState<WorkspaceTab>("mpr");
  const [metadata, setMetadata] = useState<VolumeMetadata | null>(null);
  const [device, setDevice] = useState<DeviceTelemetryState | null>(null);

  const [selectedProcedure, setSelectedProcedure] = useState<ClinicalProcedure>(initialProc);
  const [activeInvasiveness, setActiveInvasiveness] = useState<InvasivenessClass>(initialProc.invasiveness[0]);
  const [activePurpose, setActivePurpose] = useState<ProcedurePurpose>(initialProc.purpose);
  const [urgency, setUrgency] = useState<UrgencyLevel>(initialProc.defaultUrgency);
  const [phase, setPhase] = useState<PerioperativePhase>("Preoperative");
  const [guideOpen, setGuideOpen] = useState(false);

  const [modality, setModality] = useState<ModalityMode>(initialProc.defaultModality);
  const [modalitySequence, setModalitySequence] = useState<ModalitySequence>(
    DEFAULT_SEQUENCE_BY_MODALITY[initialProc.defaultModality],
  );
  const [huPreset, setHuPreset] = useState<HuPreset>(initialProc.defaultWindow);
  const [depthMode, setDepthMode] = useState<DepthMode>(initialProc.defaultDepthMode);

  useEffect(() => {
    fetch("/api/volume/metadata")
      .then((r) => r.json())
      .then((data: VolumeMetadata) => setMetadata(data))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const es = new EventSource("/api/devices/stream");
    es.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as DeviceTelemetryState;
        setDevice(parsed);
      } catch {
        // Ignore malformed SSE frames
      }
    };
    return () => {
      es.close();
    };
  }, []);

  const handleDeviceControl = async (patch: Record<string, unknown>) => {
    const res = await fetch("/api/devices/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const updated = (await res.json()) as DeviceTelemetryState;
      setDevice(updated);
    }
  };

  const handleSelectProcedure = (proc: ClinicalProcedure) => {
    setSelectedProcedure(proc);
    setActiveInvasiveness(proc.invasiveness[0]);
    setActivePurpose(proc.purpose);
    setUrgency(proc.defaultUrgency);
    setModality(proc.defaultModality);
    setModalitySequence(DEFAULT_SEQUENCE_BY_MODALITY[proc.defaultModality]);
    setHuPreset(proc.defaultWindow);
    setDepthMode(proc.defaultDepthMode);
    void handleDeviceControl({ deviceType: proc.defaultDevice });
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F0F6FC] text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="flex items-center justify-between gap-8 px-6 py-3.5 border-b border-sky-200 bg-white">
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab("mpr");
          }}
          className="text-base font-bold tracking-tight text-sky-950 whitespace-nowrap shrink-0"
        >
          AeroFlow Surgical
        </a>

        <nav className="flex items-center gap-6 overflow-x-auto text-sm font-medium">
          {(
            [
              { id: "mpr", label: "3D & Slice Planner" },
              { id: "synthesis", label: "Guided View" },
              { id: "diagnostic", label: "Imaging & Reports" },
              { id: "backend", label: "System & Models" },
            ] as { id: WorkspaceTab; label: string }[]
          ).map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`whitespace-nowrap shrink-0 py-1 transition-colors border-b-2 ${
                activeTab === tab.id
                  ? "text-sky-700 border-sky-600 font-semibold"
                  : "text-slate-600 border-transparent hover:text-sky-900"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </nav>

        <div className="shrink-0">
          <button
            onClick={() => setActiveTab("diagnostic")}
            className="px-4 py-2 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded transition-colors whitespace-nowrap shrink-0"
          >
            Draft Procedure Report
          </button>
        </div>
      </header>

      {/* Multi-Axis Clinician Procedure & Category Selector Bar */}
      <ProcedureSelectorBar
        selectedProcedure={selectedProcedure}
        onSelectProcedure={handleSelectProcedure}
        activeInvasiveness={activeInvasiveness}
        onChangeInvasiveness={setActiveInvasiveness}
        activePurpose={activePurpose}
        onChangePurpose={setActivePurpose}
        urgency={urgency}
        onChangeUrgency={setUrgency}
        phase={phase}
        onChangePhase={setPhase}
        onOpenGuide={() => setGuideOpen(true)}
      />

      {/* Quiet Clinical Safety & Orientation Line */}
      <div className="px-6 py-1.5 border-b border-sky-200/70 bg-[#E6F0FA] flex flex-wrap items-center justify-between gap-4 text-xs text-slate-700">
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span className="font-semibold text-slate-900">{metadata?.anonymizedStudyId ?? "ANON-STUDY"}</span>
          <span aria-hidden="true" className="text-sky-400">·</span>
          <span>Patient Right on Image Left (R / L)</span>
          <span aria-hidden="true" className="text-sky-400">·</span>
          <span>
            Class: <span className="font-semibold text-sky-900">{activeInvasiveness}</span>
          </span>
          <span aria-hidden="true" className="text-sky-400">·</span>
          <span>
            Type: <span className="font-semibold text-sky-900">{activePurpose}</span>
          </span>
          <span aria-hidden="true" className="text-sky-400">·</span>
          <span>
            Phase: <span className="font-semibold text-sky-900">{phase}</span>
          </span>
          <span aria-hidden="true" className="text-sky-400">·</span>
          <span>
            Sequence: <span className="font-semibold text-sky-900">{getSequenceOption(modalitySequence).label}</span>
          </span>
          <button
            onClick={() => setGuideOpen(true)}
            title="Clinical Procedure & Coding Guide"
            aria-label="Open clinical guide"
            className="inline-flex items-center gap-1 text-sky-700 hover:text-sky-900 font-sans font-medium ml-1"
          >
            <Info className="w-3.5 h-3.5" />
            <span>Guide</span>
          </button>
        </div>

        <div className="flex items-center gap-3 font-mono text-[11px]">
          <span>
            Device: <span className="text-slate-900 font-medium">{device?.deviceId ?? "NDI-AURORA-CH1"}</span>
          </span>
          <span aria-hidden="true" className="text-sky-400">·</span>
          <span>
            Vessel Safety Margin:{" "}
            <span className={device && device.vesselClearanceMm < 4 ? "text-rose-700 font-semibold" : "text-emerald-700 font-semibold"}>
              {device ? `${device.vesselClearanceMm.toFixed(1)} mm` : "--"}
            </span>
          </span>
        </div>
      </div>

      {/* Main Clinician Workspace */}
      <main className="flex-1 p-4 md:p-5 max-w-[1600px] w-full mx-auto">
        {activeTab === "mpr" && (
          <MPRWorkstation
            metadata={metadata}
            device={device}
            selectedProcedure={selectedProcedure}
            modality={modality}
            setModality={setModality}
            modalitySequence={modalitySequence}
            setModalitySequence={setModalitySequence}
            huPreset={huPreset}
            setHuPreset={setHuPreset}
            depthMode={depthMode}
            setDepthMode={setDepthMode}
            onDeviceControl={handleDeviceControl}
            onOpenGuide={() => setGuideOpen(true)}
          />
        )}

        {activeTab === "synthesis" && (
          <FlowSynthesisStudio
            selectedProcedure={selectedProcedure}
            depthMode={depthMode}
            setDepthMode={setDepthMode}
            device={device}
            onOpenGuide={() => setGuideOpen(true)}
          />
        )}

        {activeTab === "diagnostic" && (
          <DiagnosticReader
            selectedProcedure={selectedProcedure}
            activeInvasiveness={activeInvasiveness}
            activePurpose={activePurpose}
            urgency={urgency}
            phase={phase}
            device={device}
            onOpenGuide={() => setGuideOpen(true)}
          />
        )}

        {activeTab === "backend" && <BackendArchitecture />}
      </main>

      <ClinicalGuideModal open={guideOpen} onClose={() => setGuideOpen(false)} />
    </div>
  );
}
