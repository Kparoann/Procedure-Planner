import { useMemo, useState } from "react";
import { Info, RotateCcw, Search } from "lucide-react";
import {
  CLINICAL_PROCEDURES,
  INVASIVENESS_CLASSES,
  PROCEDURE_PURPOSES,
  SYSTEM_CATEGORIES,
  type ClinicalProcedure,
  type InvasivenessClass,
  type PerioperativePhase,
  type ProcedurePurpose,
  type SystemCategory,
  type UrgencyLevel,
} from "../data/procedures.ts";

interface ProcedureSelectorBarProps {
  selectedProcedure: ClinicalProcedure;
  onSelectProcedure: (proc: ClinicalProcedure) => void;
  activeInvasiveness: InvasivenessClass;
  onChangeInvasiveness: (inv: InvasivenessClass) => void;
  activePurpose: ProcedurePurpose;
  onChangePurpose: (purpose: ProcedurePurpose) => void;
  urgency: UrgencyLevel;
  onChangeUrgency: (u: UrgencyLevel) => void;
  phase: PerioperativePhase;
  onChangePhase: (p: PerioperativePhase) => void;
  onOpenGuide: () => void;
}

export default function ProcedureSelectorBar({
  selectedProcedure,
  onSelectProcedure,
  activeInvasiveness,
  onChangeInvasiveness,
  activePurpose,
  onChangePurpose,
  urgency,
  onChangeUrgency,
  phase,
  onChangePhase,
  onOpenGuide,
}: ProcedureSelectorBarProps) {
  const [systemFilter, setSystemFilter] = useState<SystemCategory | "All">("All");
  const [invasivenessFilter, setInvasivenessFilter] = useState<InvasivenessClass | "All">("All");
  const [purposeFilter, setPurposeFilter] = useState<ProcedurePurpose | "All">("All");
  const [searchQuery, setSearchQuery] = useState("");

  const filteredProcedures = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return CLINICAL_PROCEDURES.filter((p) => {
      const sysMatch = systemFilter === "All" || p.systemCategory === systemFilter;
      const invMatch = invasivenessFilter === "All" || p.invasiveness.includes(invasivenessFilter);
      const purpMatch = purposeFilter === "All" || p.purpose === purposeFilter;
      const textMatch =
        !q ||
        p.name.toLowerCase().includes(q) ||
        p.anatomicalSite.toLowerCase().includes(q) ||
        p.systemCategory.toLowerCase().includes(q);
      return sysMatch && invMatch && purpMatch && textMatch;
    });
  }, [systemFilter, invasivenessFilter, purposeFilter, searchQuery]);

  const handleResetFilters = () => {
    setSystemFilter("All");
    setInvasivenessFilter("All");
    setPurposeFilter("All");
    setSearchQuery("");
  };

  const hasActiveFilters =
    systemFilter !== "All" || invasivenessFilter !== "All" || purposeFilter !== "All" || searchQuery.trim() !== "";

  return (
    <section className="border-b border-sky-200/80 bg-white px-4 md:px-6 py-3">
      <div className="max-w-[1600px] mx-auto flex flex-col gap-2.5">
        {/* Row 1: System Category Filter */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1 overflow-x-auto pb-0.5">
            <span className="text-[11px] font-semibold text-slate-500 mr-1 whitespace-nowrap shrink-0">System:</span>
            <button
              onClick={() => setSystemFilter("All")}
              className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
                systemFilter === "All"
                  ? "bg-sky-600 border-sky-600 text-white"
                  : "bg-sky-50/70 border-sky-200 text-slate-700 hover:bg-sky-100"
              }`}
            >
              All Systems ({CLINICAL_PROCEDURES.length})
            </button>
            {SYSTEM_CATEGORIES.map((cat) => (
              <button
                key={cat}
                onClick={() => {
                  setSystemFilter(cat);
                  const firstMatch = CLINICAL_PROCEDURES.find(
                    (p) =>
                      p.systemCategory === cat &&
                      (invasivenessFilter === "All" || p.invasiveness.includes(invasivenessFilter)) &&
                      (purposeFilter === "All" || p.purpose === purposeFilter),
                  );
                  if (firstMatch && selectedProcedure.systemCategory !== cat) {
                    onSelectProcedure(firstMatch);
                  }
                }}
                className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
                  systemFilter === cat
                    ? "bg-sky-600 border-sky-600 text-white"
                    : "bg-sky-50/70 border-sky-200 text-slate-700 hover:bg-sky-100"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {hasActiveFilters && (
              <button
                onClick={handleResetFilters}
                className="flex items-center gap-1 px-2 py-1 rounded border border-sky-200 bg-white text-slate-600 hover:text-slate-900 text-xs transition-colors"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            )}
            <button
              onClick={onOpenGuide}
              title="Clinical Procedure & Coding Guide"
              aria-label="Open clinical procedure classification guide"
              className="flex items-center gap-1.5 px-2.5 py-1 rounded border border-sky-200 bg-sky-50 text-sky-800 hover:bg-sky-100 text-xs font-medium transition-colors whitespace-nowrap"
            >
              <Info className="w-3.5 h-3.5 text-sky-600" />
              Clinical Guide
            </button>
          </div>
        </div>

        {/* Row 2: Simultaneous Invasiveness + Procedure Type + Procedure Dropdown */}
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-[200px_210px_190px_1fr_auto_auto] gap-2 items-center">
          {/* Search */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search procedure or site..."
              className="w-full pl-8 pr-3 py-1.5 text-xs rounded border border-sky-200 bg-sky-50/40 text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-sky-500"
            />
          </div>

          {/* Invasiveness / Reconstructive Classification */}
          <select
            aria-label="Select invasiveness or reconstructive classification"
            value={invasivenessFilter}
            onChange={(e) => {
              const val = e.target.value as InvasivenessClass | "All";
              setInvasivenessFilter(val);
              if (val !== "All") {
                onChangeInvasiveness(val);
                const firstMatch = CLINICAL_PROCEDURES.find(
                  (p) =>
                    (systemFilter === "All" || p.systemCategory === systemFilter) &&
                    p.invasiveness.includes(val) &&
                    (purposeFilter === "All" || p.purpose === purposeFilter),
                );
                if (firstMatch) onSelectProcedure(firstMatch);
              }
            }}
            className="w-full px-2.5 py-1.5 text-xs font-medium rounded border border-sky-200 bg-sky-50/40 text-slate-900 focus:outline-none focus:border-sky-500"
          >
            <option value="All">Invasiveness: All Classes</option>
            {INVASIVENESS_CLASSES.map((inv) => (
              <option key={inv} value={inv}>
                Class: {inv}
              </option>
            ))}
          </select>

          {/* Procedure Type (Diagnostic / Curative / Reconstructive / Palliative / Exploratory) */}
          <select
            aria-label="Select procedure type"
            value={purposeFilter}
            onChange={(e) => {
              const val = e.target.value as ProcedurePurpose | "All";
              setPurposeFilter(val);
              if (val !== "All") {
                onChangePurpose(val);
                const firstMatch = CLINICAL_PROCEDURES.find(
                  (p) =>
                    (systemFilter === "All" || p.systemCategory === systemFilter) &&
                    (invasivenessFilter === "All" || p.invasiveness.includes(invasivenessFilter)) &&
                    p.purpose === val,
                );
                if (firstMatch) onSelectProcedure(firstMatch);
              }
            }}
            className="w-full px-2.5 py-1.5 text-xs font-medium rounded border border-sky-200 bg-sky-50/40 text-slate-900 focus:outline-none focus:border-sky-500"
          >
            <option value="All">Procedure Type: All</option>
            {PROCEDURE_PURPOSES.map((purp) => (
              <option key={purp} value={purp}>
                Type: {purp}
              </option>
            ))}
          </select>

          {/* Filtered Procedure Picker */}
          <select
            aria-label="Select clinical procedure"
            value={filteredProcedures.some((p) => p.id === selectedProcedure.id) ? selectedProcedure.id : ""}
            onChange={(e) => {
              const found = CLINICAL_PROCEDURES.find((p) => p.id === e.target.value);
              if (found) onSelectProcedure(found);
            }}
            className="w-full px-3 py-1.5 text-xs font-medium rounded border border-sky-200 bg-white text-slate-900 focus:outline-none focus:border-sky-500"
          >
            {filteredProcedures.length === 0 ? (
              <option value="">No exact match — reset filters or adjust case attributes</option>
            ) : (
              filteredProcedures.map((p) => (
                <option key={p.id} value={p.id}>
                  [{p.systemCategory} · {p.invasiveness[0]}] {p.name} — {p.anatomicalSite}
                </option>
              ))
            )}
          </select>

          {/* Perioperative Phase */}
          <div className="flex items-center gap-1 bg-sky-50/80 border border-sky-200 rounded p-0.5">
            {(["Preoperative", "Intraoperative", "Postoperative"] as PerioperativePhase[]).map((ph) => (
              <button
                key={ph}
                onClick={() => onChangePhase(ph)}
                className={`px-2 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                  phase === ph ? "bg-white text-sky-800 shadow-xs border border-sky-200" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {ph}
              </button>
            ))}
          </div>

          {/* Urgency */}
          <div className="flex items-center gap-1 bg-sky-50/80 border border-sky-200 rounded p-0.5">
            {(["Elective", "Urgent", "Emergent"] as UrgencyLevel[]).map((u) => (
              <button
                key={u}
                onClick={() => onChangeUrgency(u)}
                className={`px-2 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                  urgency === u
                    ? u === "Emergent"
                      ? "bg-rose-600 text-white"
                      : u === "Urgent"
                        ? "bg-amber-500 text-white"
                        : "bg-sky-600 text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {u}
              </button>
            ))}
          </div>
        </div>

        {/* Row 3: Active Case Clinical Classification Override & Clean Summary */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <span className="font-semibold text-slate-900">{selectedProcedure.name}</span>
            <span className="text-sky-300">·</span>
            <span>System: {selectedProcedure.systemCategory}</span>
            <span className="text-sky-300">·</span>
            <span>Site: {selectedProcedure.anatomicalSite}</span>
            <span className="text-sky-300">·</span>
            <span>Approach: {selectedProcedure.approach}</span>
            <span className="text-sky-300">·</span>
            <span className="font-mono text-sky-800">{selectedProcedure.cptGroup}</span>
            <span className="text-sky-300">·</span>
            <span>Root Op: {selectedProcedure.rootOperation}</span>
          </div>

          {/* Explicit Active Case Invasiveness & Purpose toggles */}
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <label className="flex items-center gap-1 text-slate-600">
              <span>Case Class:</span>
              <select
                aria-label="Active case invasiveness class"
                value={activeInvasiveness}
                onChange={(e) => onChangeInvasiveness(e.target.value as InvasivenessClass)}
                className="px-2 py-0.5 rounded border border-sky-200 bg-sky-50/70 text-sky-900 font-medium focus:outline-none"
              >
                {INVASIVENESS_CLASSES.map((inv) => (
                  <option key={inv} value={inv}>
                    {inv}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1 text-slate-600">
              <span>Type:</span>
              <select
                aria-label="Active case procedure type"
                value={activePurpose}
                onChange={(e) => onChangePurpose(e.target.value as ProcedurePurpose)}
                className="px-2 py-0.5 rounded border border-sky-200 bg-sky-50/70 text-sky-900 font-medium focus:outline-none"
              >
                {PROCEDURE_PURPOSES.map((purp) => (
                  <option key={purp} value={purp}>
                    {purp}
                  </option>
                ))}
              </select>
            </label>
            <span className="font-mono text-slate-500">({filteredProcedures.length} shown)</span>
          </div>
        </div>
      </div>
    </section>
  );
}
