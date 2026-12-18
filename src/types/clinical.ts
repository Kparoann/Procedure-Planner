export type WorkspaceTab = "mpr" | "synthesis" | "diagnostic" | "backend";

export type MprPlane = "axial" | "coronal" | "sagittal";
export type HuPreset = "lung" | "soft_tissue" | "bone" | "vessels";
export type ModalityMode = "ct" | "mri_t2" | "ultrasound" | "angiogram";
export type DepthMode = "brea_disparity" | "metric_wall_distance";
export type DeviceKind = "guidewire" | "biopsy_needle" | "bronchoscope";

export type ModalitySequence =
  | "ct_noncontrast"
  | "ct_arterial"
  | "ct_venous"
  | "ct_hrct"
  | "mri_t1"
  | "mri_t1c"
  | "mri_t2"
  | "mri_flair"
  | "mri_dwi"
  | "us_bmode"
  | "us_color_doppler"
  | "us_power_doppler"
  | "us_elastography"
  | "angio_dsa"
  | "angio_native"
  | "angio_roadmap"
  | "angio_conebeam";

export type MprLayoutMode = "quad" | "focus" | "compare" | "diff";
export type ImageRenderFilter = "standard" | "inverted" | "high_contrast" | "edge";
export type DiagnosticImageViewMode = "standard" | "inverted" | "high_contrast" | "edge_diff" | "split_compare";

export interface ModalitySequenceOption {
  id: ModalitySequence;
  modality: ModalityMode;
  label: string;
  shortLabel: string;
  clinicalNote: string;
}

export const MODALITY_SEQUENCES: Record<ModalityMode, ModalitySequenceOption[]> = {
  ct: [
    {
      id: "ct_noncontrast",
      modality: "ct",
      label: "Non-Contrast CT",
      shortLabel: "Non-Con",
      clinicalNote: "Baseline attenuation for calcification, air, and bone margins",
    },
    {
      id: "ct_arterial",
      modality: "ct",
      label: "Arterial Phase (CTA)",
      shortLabel: "Arterial",
      clinicalNote: "Peak pulmonary & systemic arterial bolus enhancement",
    },
    {
      id: "ct_venous",
      modality: "ct",
      label: "Portal / Venous Phase",
      shortLabel: "Venous",
      clinicalNote: "Parenchymal and target lesion soft-tissue uptake",
    },
    {
      id: "ct_hrct",
      modality: "ct",
      label: "High-Res (HRCT)",
      shortLabel: "HRCT",
      clinicalNote: "Sharpened bronchial wall & sub-segmental airway detail",
    },
  ],
  mri_t2: [
    {
      id: "mri_t1",
      modality: "mri_t2",
      label: "T1-Weighted",
      shortLabel: "T1",
      clinicalNote: "Anatomical fat/soft-tissue margin with dark vascular flow voids",
    },
    {
      id: "mri_t1c",
      modality: "mri_t2",
      label: "T1 + Contrast",
      shortLabel: "T1+C",
      clinicalNote: "Gadolinium-enhanced lesion & vascular lumen delineation",
    },
    {
      id: "mri_t2",
      modality: "mri_t2",
      label: "T2-Weighted",
      shortLabel: "T2",
      clinicalNote: "Fluid, edema, and vascular pathways hyperintense",
    },
    {
      id: "mri_flair",
      modality: "mri_t2",
      label: "FLAIR",
      shortLabel: "FLAIR",
      clinicalNote: "Free fluid suppression highlighting perilesional signal",
    },
    {
      id: "mri_dwi",
      modality: "mri_t2",
      label: "DWI (b1000)",
      shortLabel: "DWI",
      clinicalNote: "Restricted diffusion hotspot localization",
    },
  ],
  ultrasound: [
    {
      id: "us_bmode",
      modality: "ultrasound",
      label: "B-Mode Grayscale",
      shortLabel: "B-Mode",
      clinicalNote: "Standard acoustic echo structure and vessel lumen contrast",
    },
    {
      id: "us_color_doppler",
      modality: "ultrasound",
      label: "Color Doppler",
      shortLabel: "Color",
      clinicalNote: "Directional arterial/venous flow mapping (Red/Blue)",
    },
    {
      id: "us_power_doppler",
      modality: "ultrasound",
      label: "Power Doppler",
      shortLabel: "Power",
      clinicalNote: "High-sensitivity low-flow & perilesional vascularity",
    },
    {
      id: "us_elastography",
      modality: "ultrasound",
      label: "Shear-Wave Elastography",
      shortLabel: "Elasto",
      clinicalNote: "Tissue stiffness heatmap highlighting firm target lesions",
    },
  ],
  angiogram: [
    {
      id: "angio_dsa",
      modality: "angiogram",
      label: "DSA Subtracted",
      shortLabel: "DSA",
      clinicalNote: "Digital subtraction isolating contrast-filled vessels",
    },
    {
      id: "angio_native",
      modality: "angiogram",
      label: "Native Fluoroscopy",
      shortLabel: "Fluoro",
      clinicalNote: "Live bony landmarks + catheter/vessel projection",
    },
    {
      id: "angio_roadmap",
      modality: "angiogram",
      label: "Inverted Roadmap",
      shortLabel: "Roadmap",
      clinicalNote: "Inverted vessel trace for guidewire steering contrast",
    },
    {
      id: "angio_conebeam",
      modality: "angiogram",
      label: "Cone-Beam DynaCT",
      shortLabel: "Cone-Beam",
      clinicalNote: "Intraprocedural 3D vascular & soft-tissue fusion",
    },
  ],
};

export const DEFAULT_SEQUENCE_BY_MODALITY: Record<ModalityMode, ModalitySequence> = {
  ct: "ct_arterial",
  mri_t2: "mri_t2",
  ultrasound: "us_bmode",
  angiogram: "angio_dsa",
};

export function getSequenceOption(seq: ModalitySequence): ModalitySequenceOption {
  for (const list of Object.values(MODALITY_SEQUENCES)) {
    const found = list.find((opt) => opt.id === seq);
    if (found) return found;
  }
  return MODALITY_SEQUENCES.ct[0];
}

export interface VolumeRelationship {
  targetStructure: string;
  relation: string;
  distanceMm: number;
}

export interface VolumeFinding {
  id: string;
  label: string;
  category: string;
  confidence: number;
  centerNorm: [number, number, number];
  radiusNorm: [number, number, number];
  anatomicalPath: string;
  relationships: VolumeRelationship[];
}

export interface SliceScheduleItem {
  sliceIndex: number;
  isKeySlice: boolean;
  selectionReason: string;
  label: string;
  confidence: number;
}

export interface VolumeMetadata {
  dimensions: { x: number; y: number; z: number };
  orientation: string;
  anonymizedStudyId: string;
  huPresets: Record<HuPreset, { label: string; wl: number; ww: number }>;
  findings: VolumeFinding[];
  sliceSchedule: SliceScheduleItem[];
}

export interface MprSliceResponse {
  width: number;
  height: number;
  maxSlices: number;
  clampedSlice: number;
  pixelsRgba: number[];
  segMask: number[];
  depthNorm: number[];
  orientationLabels: { left: string; right: string; top: string; bottom: string };
}

export interface DeviceTelemetryState {
  connected: boolean;
  deviceType: DeviceKind;
  deviceId: string;
  autoNavigate: boolean;
  progress: number;
  tipNorm: [number, number, number];
  tipXyzMm: [number, number, number];
  approachAngleDeg: number;
  insertionDepthMm: number;
  wallDistanceMm: number;
  vesselClearanceMm: number;
  targetDistanceMm: number;
  trajectoryHistory: [number, number, number][];
  timestampMs: number;
}

export interface DecodedFinding {
  id: string;
  label: string;
  category: string;
  confidence: number;
  severity: string;
  sliceIndex: number;
  isKeySlice: boolean;
  outlinePolygon: { x: number; y: number }[];
  anatomicalPath: string;
  relationships: VolumeRelationship[];
}

export interface ImagingAnalysisResult {
  modalityDetected: string;
  anatomicalSite: string;
  orientationStandard: string;
  imageQualitySummary: string;
  sa2vaSwitchingNotes: string;
  findings: DecodedFinding[];
  sliceSchedule: {
    sliceIndex: number;
    isKeySlice: boolean;
    selectionReason: string;
    annotationLabel: string;
    confidence: number;
  }[];
}
