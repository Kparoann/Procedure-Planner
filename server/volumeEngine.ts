/**
 * Procedural 3D Anatomical Volume & MPR Engine
 * - Enforces radiological orientation: Patient Right on Image Left (x=0 -> Right, x=W-1 -> Left)
 * - Calibrated Hounsfield Units (HU) for Lung, Soft Tissue, Bone, and Vessels/Angio windows
 * - AeroPath-style airway & vascular segmentation masks
 * - Dual Depth Convention: BREA Disparity (near=high) vs Metric Wall Distance (larger=farther)
 * - Sa2VA Modality Switching: CT, MRI (T2), Ultrasound (B-mode), Angiogram
 */

export type MprPlane = "axial" | "coronal" | "sagittal";
export type HuPreset = "lung" | "soft_tissue" | "bone" | "vessels";
export type ModalityMode = "ct" | "mri_t2" | "ultrasound" | "angiogram";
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
export type DepthMode = "brea_disparity" | "metric_wall_distance";

export const VOL_X = 96; // Patient Right (0) -> Patient Left (95)
export const VOL_Y = 96; // Anterior (0) -> Posterior (95)
export const VOL_Z = 64; // Inferior (0) -> Superior (63)

export const HU_PRESETS: Record<HuPreset, { label: string; wl: number; ww: number }> = {
  lung: { label: "Lung (-600 / 1500 HU)", wl: -600, ww: 1500 },
  soft_tissue: { label: "Soft Tissue (40 / 400 HU)", wl: 40, ww: 400 },
  bone: { label: "Bone (400 / 1800 HU)", wl: 400, ww: 1800 },
  vessels: { label: "Vessels / Angio (150 / 600 HU)", wl: 150, ww: 600 },
};

export interface VolumeFinding {
  id: string;
  label: string;
  category: string;
  confidence: number;
  centerNorm: [number, number, number]; // [x, y, z] in 0..1 (x<0.5 = Patient Right)
  radiusNorm: [number, number, number];
  anatomicalPath: string;
  relationships: { targetStructure: string; relation: string; distanceMm: number }[];
}

export const VOLUME_FINDINGS: VolumeFinding[] = [
  {
    id: "F-01",
    label: "RUL Peripheral Pulmonary Nodule",
    category: "Suspicious Parenchymal Lesion",
    confidence: 0.94,
    centerNorm: [0.28, 0.44, 0.64],
    radiusNorm: [0.065, 0.065, 0.08],
    anatomicalPath: "Trachea -> Carina -> Right Main Bronchus -> RUL Apical-Posterior Segment (RB1/RB2)",
    relationships: [
      { targetStructure: "RUL Segmental Bronchus", relation: "Distal terminal airway abutment", distanceMm: 2.4 },
      { targetStructure: "Right Superior Pulmonary Artery", relation: "Lateral-posterior to arterial branch", distanceMm: 5.8 },
      { targetStructure: "Right Lateral Pleural Wall", relation: "Medial to parietal pleura", distanceMm: 14.2 },
    ],
  },
  {
    id: "F-02",
    label: "RUL Segmental Bronchial Bifurcation",
    category: "AeroPath Airway Landmark",
    confidence: 0.98,
    centerNorm: [0.36, 0.48, 0.58],
    radiusNorm: [0.055, 0.055, 0.07],
    anatomicalPath: "Trachea -> Right Mainstem -> RUL Bronchus Trifurcation",
    relationships: [
      { targetStructure: "Azygos Vein Arch", relation: "Inferior-anterior to azygos arch", distanceMm: 6.1 },
      { targetStructure: "RUL Pulmonary Nodule", relation: "Proximal navigation conduit", distanceMm: 11.5 },
    ],
  },
  {
    id: "F-03",
    label: "Pulmonary Trunk / Right PA Conduit",
    category: "Critical Vascular Structure",
    confidence: 0.96,
    centerNorm: [0.43, 0.42, 0.50],
    radiusNorm: [0.07, 0.07, 0.08],
    anatomicalPath: "Main Pulmonary Artery -> Right Interlobar Artery",
    relationships: [
      { targetStructure: "RUL Target Trajectory", relation: "No-fly vascular margin", distanceMm: 5.8 },
      { targetStructure: "Ascending Aorta", relation: "Left-posterior to ascending aorta", distanceMm: 4.5 },
    ],
  },
];

// Precomputed procedural 3D phantom arrays
const huVolume = new Int16Array(VOL_X * VOL_Y * VOL_Z);
const segVolume = new Uint8Array(VOL_X * VOL_Y * VOL_Z); // 0=bg, 1=lung, 2=airway_lumen, 3=vessel, 4=bone, 5=nodule

function distToSegment3D(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const lenSq = abx * abx + aby * aby + abz * abz;
  const t = lenSq > 1e-6 ? Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq)) : 0;
  const dx = px - (ax + t * abx);
  const dy = py - (ay + t * aby);
  const dz = pz - (az + t * abz);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function buildProceduralThorax() {
  for (let z = 0; z < VOL_Z; z++) {
    const nz = z / (VOL_Z - 1);
    for (let y = 0; y < VOL_Y; y++) {
      const ny = y / (VOL_Y - 1);
      for (let x = 0; x < VOL_X; x++) {
        const nx = x / (VOL_X - 1);
        const idx = z * VOL_Y * VOL_X + y * VOL_X + x;

        // Body ellipse
        const bx = (nx - 0.5) / 0.44;
        const by = (ny - 0.5) / 0.36;
        const bodyR = bx * bx + by * by;

        if (bodyR > 1.0) {
          huVolume[idx] = -1000;
          segVolume[idx] = 0;
          continue;
        }

        // Default soft tissue / chest wall
        let hu = 38 + Math.round(Math.sin(nx * 31 + ny * 17 + nz * 13) * 8);
        let seg = 0;

        // Right lung (x < 0.5 -> image left!) & Left lung (x > 0.5 -> image right!)
        const rLung = ((nx - 0.29) / 0.17) ** 2 + ((ny - 0.49) / 0.23) ** 2 + ((nz - 0.5) / 0.42) ** 2;
        const lLung = ((nx - 0.71) / 0.17) ** 2 + ((ny - 0.49) / 0.23) ** 2 + ((nz - 0.5) / 0.42) ** 2;

        if (rLung < 1.0 || lLung < 1.0) {
          const tex = Math.sin(nx * 55) * Math.cos(ny * 55) * Math.sin(nz * 40);
          hu = -820 + Math.round(tex * 45);
          seg = 1;
        }

        // Heart / mediastinum (tilted slightly to patient left -> x > 0.5)
        const heart = ((nx - 0.56) / 0.13) ** 2 + ((ny - 0.38) / 0.14) ** 2 + ((nz - 0.36) / 0.22) ** 2;
        if (heart < 1.0) {
          hu = 52;
          seg = 0;
        }

        // Thoracic Spine (posterior midline)
        const spine = ((nx - 0.5) / 0.065) ** 2 + ((ny - 0.76) / 0.065) ** 2;
        if (spine < 1.0) {
          const cortex = spine > 0.55 ? 880 : 310;
          hu = cortex;
          seg = 4;
        }

        // Sternum (anterior midline)
        const sternum = ((nx - 0.5) / 0.04) ** 2 + ((ny - 0.19) / 0.03) ** 2;
        if (sternum < 1.0 && nz > 0.22 && nz < 0.85) {
          hu = 690;
          seg = 4;
        }

        // Ribcage arcs (6 rib rings along z)
        const ribShell = Math.abs(Math.sqrt(bodyR) - 0.88) < 0.045;
        const ribWave = Math.sin((nz * 7.5 + ny * 1.4) * Math.PI * 2);
        if (ribShell && ribWave > 0.45 && ny > 0.22 && ny < 0.82) {
          hu = 920;
          seg = 4;
        }

        // AeroPath Airway Tree: Trachea -> Carina -> Right/Left Mainstem -> RUL Segmental Bronchus
        const dTrachea = distToSegment3D(nx, ny, nz, 0.5, 0.48, 0.95, 0.5, 0.48, 0.58);
        const dRightMain = distToSegment3D(nx, ny, nz, 0.5, 0.48, 0.58, 0.38, 0.48, 0.56);
        const dRulSeg = distToSegment3D(nx, ny, nz, 0.38, 0.48, 0.56, 0.29, 0.45, 0.63);
        const dRllSeg = distToSegment3D(nx, ny, nz, 0.38, 0.48, 0.56, 0.31, 0.56, 0.33);
        const dLeftMain = distToSegment3D(nx, ny, nz, 0.5, 0.48, 0.58, 0.66, 0.49, 0.50);
        const dLulSeg = distToSegment3D(nx, ny, nz, 0.66, 0.49, 0.50, 0.72, 0.44, 0.64);
        const dAirway = Math.min(dTrachea, dRightMain, dRulSeg, dRllSeg, dLeftMain, dLulSeg);

        if (dAirway < 0.028) {
          hu = -980;
          seg = 2;
        } else if (dAirway < 0.042) {
          hu = -180; // bronchial cartilage wall
        }

        // Pulmonary Vasculature & Aorta (contrast-enhanced)
        const dAorta = distToSegment3D(nx, ny, nz, 0.52, 0.40, 0.50, 0.52, 0.62, 0.82);
        const dPaRight = distToSegment3D(nx, ny, nz, 0.52, 0.42, 0.49, 0.34, 0.43, 0.54);
        const dPaLeft = distToSegment3D(nx, ny, nz, 0.52, 0.42, 0.49, 0.68, 0.47, 0.52);
        const dVessel = Math.min(dAorta, dPaRight, dPaLeft);

        if (dVessel < 0.032) {
          hu = 310;
          seg = 3;
        }

        // Target RUL Pulmonary Nodule (Patient Right = x=0.28)
        const nod = ((nx - 0.28) / 0.055) ** 2 + ((ny - 0.44) / 0.055) ** 2 + ((nz - 0.64) / 0.07) ** 2;
        if (nod < 1.0) {
          hu = Math.round(42 + (1 - nod) * 24);
          seg = 5;
        }

        huVolume[idx] = hu;
        segVolume[idx] = seg;
      }
    }
  }
}

buildProceduralThorax();

export function sampleMprSlice(params: {
  plane: MprPlane;
  sliceIndex: number;
  preset: HuPreset;
  modality: ModalityMode;
  sequence?: ModalitySequence;
  depthMode: DepthMode;
}): {
  width: number;
  height: number;
  maxSlices: number;
  clampedSlice: number;
  sequence: ModalitySequence;
  pixelsRgba: number[]; // RGBA 0..255 grayscale/modality/sequence mapped
  segMask: number[]; // 0..5
  depthNorm: number[]; // 0..255
  orientationLabels: { left: string; right: string; top: string; bottom: string };
} {
  const { plane, sliceIndex, preset, modality, depthMode } = params;
  const sequence: ModalitySequence =
    params.sequence ??
    (modality === "ct"
      ? "ct_arterial"
      : modality === "mri_t2"
        ? "mri_t2"
        : modality === "ultrasound"
          ? "us_bmode"
          : "angio_dsa");
  const { wl, ww } = HU_PRESETS[preset];

  let width = VOL_X;
  let height = VOL_Y;
  let maxSlices = VOL_Z;
  if (plane === "coronal") {
    width = VOL_X;
    height = VOL_Z;
    maxSlices = VOL_Y;
  } else if (plane === "sagittal") {
    width = VOL_Y;
    height = VOL_Z;
    maxSlices = VOL_X;
  }

  const clampedSlice = Math.max(0, Math.min(maxSlices - 1, Math.round(sliceIndex)));
  const pixelsRgba = new Array<number>(width * height * 4);
  const segMask = new Array<number>(width * height);
  const depthNorm = new Array<number>(width * height);

  const wMin = wl - ww / 2;
  const wMax = wl + ww / 2;

  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      let vx = col;
      let vy = row;
      let vz = clampedSlice;

      if (plane === "coronal") {
        vx = col;
        vy = clampedSlice;
        vz = VOL_Z - 1 - row; // Superior at top
      } else if (plane === "sagittal") {
        vx = clampedSlice;
        vy = col; // Anterior left, Posterior right
        vz = VOL_Z - 1 - row; // Superior at top
      }

      const vIdx = vz * VOL_Y * VOL_X + vy * VOL_X + vx;
      const hu = huVolume[vIdx];
      const seg = segVolume[vIdx];

      const outIdx = row * width + col;
      segMask[outIdx] = seg;

      // Sa2VA Modality & Sequence Switching intensity/RGB mapping
      let rOut = 0;
      let gOut = 0;
      let bOut = 0;

      if (modality === "ct") {
        let effectiveHu = hu;
        if (sequence === "ct_noncontrast") {
          effectiveHu = seg === 3 ? 46 : hu;
        } else if (sequence === "ct_arterial") {
          effectiveHu = seg === 3 ? hu + 165 : hu;
        } else if (sequence === "ct_venous") {
          effectiveHu = seg === 5 ? hu + 68 : seg === 3 ? hu + 62 : hu + 16;
        } else if (sequence === "ct_hrct") {
          const fineSep = Math.sin(vx * 1.4) * Math.cos(vy * 1.4) * (seg === 1 ? 55 : 18);
          effectiveHu = hu + fineSep + (seg === 2 ? -40 : 0);
        }
        const norm = Math.max(0, Math.min(1, (effectiveHu - wMin) / Math.max(wMax - wMin, 1)));
        const g = Math.round(norm * 255);
        rOut = g;
        gOut = g;
        bOut = g;
      } else if (modality === "mri_t2") {
        let norm = 0;
        if (sequence === "mri_t1") {
          if (seg === 4) norm = 0.56;
          else if (seg === 1 || seg === 2) norm = 0.04;
          else if (seg === 3) norm = 0.14; // dark flow void
          else if (seg === 5) norm = 0.46;
          else norm = Math.max(0.18, Math.min(0.72, (hu + 120) / 280));
        } else if (sequence === "mri_t1c") {
          if (seg === 4) norm = 0.48;
          else if (seg === 1 || seg === 2) norm = 0.04;
          else if (seg === 3) norm = 0.90; // gadolinium enhanced lumen
          else if (seg === 5) norm = 0.95; // avid lesion enhancement
          else norm = Math.max(0.16, Math.min(0.64, (hu + 120) / 310));
        } else if (sequence === "mri_flair") {
          if (seg === 4) norm = 0.14;
          else if (seg === 1 || seg === 2) norm = 0.03;
          else if (seg === 3) norm = 0.24; // fluid suppressed
          else if (seg === 5) norm = 0.92; // bright edema/lesion
          else norm = Math.max(0.15, Math.min(0.54, (hu + 100) / 360));
        } else if (sequence === "mri_dwi") {
          if (seg === 5) norm = 0.96; // restricted diffusion hotspot
          else if (seg === 3) norm = 0.28;
          else if (seg === 4) norm = 0.10;
          else if (seg === 1 || seg === 2) norm = 0.03;
          else norm = 0.14;
        } else {
          // mri_t2 default
          if (seg === 4) norm = 0.08;
          else if (seg === 2 || seg === 1) norm = 0.04;
          else if (seg === 3) norm = 0.85;
          else if (seg === 5) norm = 0.78;
          else norm = Math.max(0.12, Math.min(0.65, (hu + 100) / 350));
        }
        const g = Math.round(norm * 255);
        if (sequence === "mri_dwi" && seg === 5) {
          rOut = 250;
          gOut = Math.round(g * 0.82);
          bOut = Math.round(g * 0.45);
        } else {
          rOut = g;
          gOut = g;
          bOut = g;
        }
      } else if (modality === "ultrasound") {
        const speckle = 0.85 + 0.15 * Math.sin(col * 1.9 + row * 2.7 + clampedSlice);
        let norm = 0.44 * speckle;
        if (seg === 3) norm = 0.06;
        else if (seg === 5) norm = 0.72 * speckle;
        else if (seg === 4) norm = 0.94;
        else if (seg === 1 || seg === 2) norm = 0.14 * speckle;

        const baseG = Math.round(norm * 255);
        rOut = baseG;
        gOut = baseG;
        bOut = baseG;

        if (sequence === "us_color_doppler" && seg === 3) {
          // Directional Doppler split along flow vector relative to vessel center
          const towardProbe = vx < VOL_X * 0.5;
          if (towardProbe) {
            rOut = 236;
            gOut = 58;
            bOut = 64;
          } else {
            rOut = 42;
            gOut = 132;
            bOut = 244;
          }
        } else if (sequence === "us_power_doppler" && (seg === 3 || seg === 5)) {
          const intensity = seg === 3 ? 1.0 : 0.65;
          rOut = Math.round(245 * intensity + baseG * (1 - intensity));
          gOut = Math.round(158 * intensity + baseG * (1 - intensity));
          bOut = Math.round(24 * intensity + baseG * (1 - intensity));
        } else if (sequence === "us_elastography" && hu > -900) {
          if (seg === 5 || seg === 4) {
            // Stiff target / cortex (red-orange)
            rOut = Math.round(baseG * 0.35 + 235 * 0.65);
            gOut = Math.round(baseG * 0.35 + 68 * 0.65);
            bOut = Math.round(baseG * 0.35 + 52 * 0.65);
          } else if (seg === 0) {
            // Soft/intermediate tissue (emerald-cyan)
            rOut = Math.round(baseG * 0.55 + 22 * 0.45);
            gOut = Math.round(baseG * 0.55 + 178 * 0.45);
            bOut = Math.round(baseG * 0.55 + 165 * 0.45);
          } else {
            // Compliant lung/fluid (cool blue)
            rOut = Math.round(baseG * 0.55 + 32 * 0.45);
            gOut = Math.round(baseG * 0.55 + 115 * 0.45);
            bOut = Math.round(baseG * 0.55 + 230 * 0.45);
          }
        }
      } else {
        // Angiogram sequences
        let norm = 0;
        if (sequence === "angio_native") {
          if (seg === 3) norm = 0.86;
          else if (seg === 4) norm = 0.72;
          else if (seg === 5) norm = 0.58;
          else norm = Math.max(0.08, Math.min(0.42, (hu + 900) / 1400));
        } else if (sequence === "angio_roadmap") {
          // Inverted pale background with dark subtracted vessels
          if (seg === 3) norm = 0.08;
          else if (seg === 5) norm = 0.34;
          else if (seg === 4) norm = 0.72;
          else norm = Math.max(0.76, Math.min(0.92, 0.94 - (hu + 900) / 3800));
        } else if (sequence === "angio_conebeam") {
          if (seg === 3) norm = 0.96;
          else if (seg === 4) norm = 0.78;
          else if (seg === 5) norm = 0.74;
          else norm = Math.max(0.08, Math.min(0.46, (hu + 850) / 1350));
        } else {
          // angio_dsa default
          if (seg === 3) norm = 0.96;
          else if (seg === 5) norm = 0.62;
          else if (seg === 4) norm = 0.24;
          else norm = Math.max(0.04, Math.min(0.22, (hu + 900) / 1500));
        }
        const g = Math.round(norm * 255);
        rOut = g;
        gOut = g;
        bOut = g;
      }

      const p4 = outIdx * 4;
      pixelsRgba[p4] = rOut;
      pixelsRgba[p4 + 1] = gOut;
      pixelsRgba[p4 + 2] = bOut;
      pixelsRgba[p4 + 3] = 255;

      // Depth calculation: metric distance from nearest airway/nodule target vs BREA disparity
      const dx = vx / (VOL_X - 1) - 0.28;
      const dy = vy / (VOL_Y - 1) - 0.44;
      const dz = vz / (VOL_Z - 1) - 0.64;
      const metricDistMm = Math.min(85, Math.sqrt(dx * dx + dy * dy + dz * dz) * 140);
      const dVal =
        depthMode === "brea_disparity"
          ? Math.max(0, Math.min(1, 1.0 - metricDistMm / 85)) // near = high
          : Math.max(0, Math.min(1, metricDistMm / 85)); // larger = farther
      depthNorm[outIdx] = Math.round(dVal * 255);
    }
  }

  const orientationLabels =
    plane === "axial"
      ? { left: "R", right: "L", top: "A", bottom: "P" } // Patient Right on Image Left!
      : plane === "coronal"
        ? { left: "R", right: "L", top: "S", bottom: "I" }
        : { left: "A", right: "P", top: "S", bottom: "I" };

  return {
    width,
    height,
    maxSlices,
    clampedSlice,
    sequence,
    pixelsRgba,
    segMask,
    depthNorm,
    orientationLabels,
  };
}

export function getVolumeSliceSchedule(): {
  sliceIndex: number;
  isKeySlice: boolean;
  selectionReason: string;
  label: string;
  confidence: number;
}[] {
  const keySlices = [32, 37, 41];
  const even = [0, 9, 18, 27, 36, 45, 54, 63];
  const combined = Array.from(new Set([...even, ...keySlices])).sort((a, b) => a - b);

  return combined.map((idx) => {
    if (idx === 41) {
      return {
        sliceIndex: idx,
        isKeySlice: true,
        selectionReason: "key_pathology",
        label: "F-01 RUL Pulmonary Nodule Peak",
        confidence: 0.94,
      };
    }
    if (idx === 37) {
      return {
        sliceIndex: idx,
        isKeySlice: true,
        selectionReason: "key_pathology",
        label: "F-02 RUL Bronchial Bifurcation",
        confidence: 0.98,
      };
    }
    if (idx === 32) {
      return {
        sliceIndex: idx,
        isKeySlice: true,
        selectionReason: "key_pathology",
        label: "F-03 Right Pulmonary Artery",
        confidence: 0.96,
      };
    }
    return {
      sliceIndex: idx,
      isKeySlice: false,
      selectionReason: "evenly_spaced",
      label: `Reference Thoracic Level Z=${idx}`,
      confidence: 0.91,
    };
  });
}

export function computeWallAndVesselDistanceMm(normPos: [number, number, number]): {
  wallDistanceMm: number;
  vesselClearanceMm: number;
  targetDistanceMm: number;
} {
  const [nx, ny, nz] = normPos;
  // Target RUL nodule at (0.28, 0.44, 0.64)
  const targetDistanceMm = Math.sqrt((nx - 0.28) ** 2 + (ny - 0.44) ** 2 + (nz - 0.64) ** 2) * 180;
  // Right pulmonary artery segment (0.52, 0.42, 0.49) -> (0.34, 0.43, 0.54)
  const dPa = distToSegment3D(nx, ny, nz, 0.52, 0.42, 0.49, 0.34, 0.43, 0.54) * 180;
  const vesselClearanceMm = Math.max(0.4, dPa - 5.5);

  // Airway centerline to RUL
  const dAirway = distToSegment3D(nx, ny, nz, 0.38, 0.48, 0.56, 0.29, 0.45, 0.63) * 180;
  const wallDistanceMm = Math.max(0.5, 5.2 - dAirway);

  return {
    wallDistanceMm: Number(wallDistanceMm.toFixed(2)),
    vesselClearanceMm: Number(vesselClearanceMm.toFixed(2)),
    targetDistanceMm: Number(targetDistanceMm.toFixed(2)),
  };
}
