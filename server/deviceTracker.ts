import { computeWallAndVesselDistanceMm } from "./volumeEngine.ts";

export type DeviceKind = "guidewire" | "biopsy_needle" | "bronchoscope";

export interface DeviceTelemetryState {
  connected: boolean;
  deviceType: DeviceKind;
  deviceId: string;
  autoNavigate: boolean;
  progress: number; // 0..1 along anatomical path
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

// Anatomical path from trachea -> carina -> right main -> RUL segmental bronchus -> RUL nodule
const PATH_WAYPOINTS: [number, number, number][] = [
  [0.50, 0.48, 0.90],
  [0.50, 0.48, 0.60],
  [0.40, 0.48, 0.56],
  [0.34, 0.46, 0.60],
  [0.29, 0.445, 0.635],
];

function interpolatePath(progress: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, progress));
  const scaled = clamped * (PATH_WAYPOINTS.length - 1);
  const idx = Math.min(PATH_WAYPOINTS.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = PATH_WAYPOINTS[idx];
  const b = PATH_WAYPOINTS[idx + 1];
  return [
    a[0] + (b[0] - a[0]) * frac,
    a[1] + (b[1] - a[1]) * frac,
    a[2] + (b[2] - a[2]) * frac,
  ];
}

function buildTrajectoryHistory(progress: number): [number, number, number][] {
  const pts: [number, number, number][] = [];
  const steps = 16;
  for (let i = 0; i <= steps; i++) {
    pts.push(interpolatePath((i / steps) * progress));
  }
  return pts;
}

const state: DeviceTelemetryState = {
  connected: true,
  deviceType: "bronchoscope",
  deviceId: "NDI-AURORA-CH1",
  autoNavigate: true,
  progress: 0.62,
  tipNorm: interpolatePath(0.62),
  tipXyzMm: [0, 0, 0],
  approachAngleDeg: 24.5,
  insertionDepthMm: 112.4,
  wallDistanceMm: 3.1,
  vesselClearanceMm: 8.4,
  targetDistanceMm: 22.8,
  trajectoryHistory: buildTrajectoryHistory(0.62),
  timestampMs: Date.now(),
};

function syncDerivedMetrics() {
  const [nx, ny, nz] = state.tipNorm;
  state.tipXyzMm = [
    Number(((nx - 0.5) * 320).toFixed(1)),
    Number(((ny - 0.5) * 260).toFixed(1)),
    Number(((nz - 0.5) * 280).toFixed(1)),
  ];
  state.insertionDepthMm = Number((state.progress * 184.0).toFixed(1));
  const dists = computeWallAndVesselDistanceMm(state.tipNorm);
  state.wallDistanceMm = dists.wallDistanceMm;
  state.vesselClearanceMm = dists.vesselClearanceMm;
  state.targetDistanceMm = dists.targetDistanceMm;
  state.trajectoryHistory = buildTrajectoryHistory(state.progress);
  state.timestampMs = Date.now();
}

syncDerivedMetrics();

export function stepDeviceSimulation(): DeviceTelemetryState {
  if (state.connected && state.autoNavigate) {
    // Smooth oscillating advance-retract calibration micro-motion along target lumen
    const t = Date.now() / 1000;
    const base = 0.72 + Math.sin(t * 0.55) * 0.18;
    state.progress = Math.max(0.08, Math.min(0.98, base));
    state.tipNorm = interpolatePath(state.progress);
    state.approachAngleDeg = Number((22.0 + Math.cos(t * 0.7) * 4.2).toFixed(1));
    syncDerivedMetrics();
  }
  return { ...state };
}

export function getDeviceState(): DeviceTelemetryState {
  return { ...state };
}

export function updateDeviceControl(patch: {
  connected?: boolean;
  deviceType?: DeviceKind;
  autoNavigate?: boolean;
  progress?: number;
  offsetMm?: [number, number, number];
}): DeviceTelemetryState {
  if (typeof patch.connected === "boolean") state.connected = patch.connected;
  if (patch.deviceType) {
    state.deviceType = patch.deviceType;
    state.deviceId =
      patch.deviceType === "guidewire"
        ? "ENDO-WIRE-014"
        : patch.deviceType === "biopsy_needle"
          ? "TBNA-21G-NAV"
          : "NDI-AURORA-CH1";
  }
  if (typeof patch.autoNavigate === "boolean") state.autoNavigate = patch.autoNavigate;
  if (typeof patch.progress === "number") {
    state.progress = Math.max(0, Math.min(1, patch.progress));
    state.tipNorm = interpolatePath(state.progress);
  }
  if (patch.offsetMm) {
    state.tipNorm = [
      Math.max(0.05, Math.min(0.95, state.tipNorm[0] + patch.offsetMm[0] / 320)),
      Math.max(0.05, Math.min(0.95, state.tipNorm[1] + patch.offsetMm[1] / 260)),
      Math.max(0.05, Math.min(0.95, state.tipNorm[2] + patch.offsetMm[2] / 280)),
    ];
  }
  syncDerivedMetrics();
  return { ...state };
}
