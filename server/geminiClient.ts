import { GoogleGenAI, Type } from "@google/genai";

export const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

export interface FindingRelationship {
  targetStructure: string;
  relation: string;
  distanceMm: number;
}

export interface OutlinePoint {
  x: number;
  y: number;
}

export interface DecodedFinding {
  id: string;
  label: string;
  category: string;
  confidence: number;
  severity: string;
  sliceIndex: number;
  isKeySlice: boolean;
  outlinePolygon: OutlinePoint[];
  anatomicalPath: string;
  relationships: FindingRelationship[];
}

export interface SliceScheduleEntry {
  sliceIndex: number;
  isKeySlice: boolean;
  selectionReason: string;
  annotationLabel: string;
  confidence: number;
}

export interface ImagingAnalysisResult {
  modalityDetected: string;
  anatomicalSite: string;
  orientationStandard: string;
  imageQualitySummary: string;
  sa2vaSwitchingNotes: string;
  findings: DecodedFinding[];
  sliceSchedule: SliceScheduleEntry[];
}

export async function analyzeMedicalImaging(params: {
  base64Data: string;
  mimeType: string;
  modalityHint: string;
  procedureContext: string;
  windowPreset: string;
}): Promise<ImagingAnalysisResult> {
  const { base64Data, mimeType, modalityHint, procedureContext, windowPreset } = params;

  const prompt = [
    "You are an expert interventional radiologist and surgical navigation vision-language decoder (Sa2VA / Qwen3-VL + SAM 2 architecture).",
    `Inspect this medical image (requested modality context: ${modalityHint}, window/protocol: ${windowPreset}, clinical procedure: ${procedureContext}).`,
    "Enforce strict radiological orientation convention: Patient Right is on Image Left (R on left, L on right).",
    "Tasks:",
    "1. Identify modality, anatomical site, and image quality/windowing fidelity.",
    "2. Produce exactly ONE closed polygon outline per distinct finding or target anatomical structure using normalized 0-100 (x, y) coordinates (at least 6 points per polygon around the finding boundary).",
    "3. Assign a clear clinical class/category label and calibrated confidence score (0.0 to 1.0) per finding.",
    "4. Map each finding's anatomical access path and explicit spatial relationships (e.g., medial/lateral/anterior/posterior/superior/inferior and estimated distance in mm) to nearby vessels, airways, or critical structures.",
    "5. Produce an evenly-spaced + key-slice decoding schedule (indices 0..63) explaining key pathology slices vs evenly-spaced reference slices.",
  ].join("\n");

  const response = await ai.models.generateContent({
    model: "gemini-4-hydrogen",
    contents: {
      parts: [
        {
          inlineData: {
            mimeType,
            data: base64Data,
          },
        },
        { text: prompt },
      ],
    },
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          modalityDetected: { type: Type.STRING },
          anatomicalSite: { type: Type.STRING },
          orientationStandard: { type: Type.STRING },
          imageQualitySummary: { type: Type.STRING },
          sa2vaSwitchingNotes: { type: Type.STRING },
          findings: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                id: { type: Type.STRING },
                label: { type: Type.STRING },
                category: { type: Type.STRING },
                confidence: { type: Type.NUMBER },
                severity: { type: Type.STRING },
                sliceIndex: { type: Type.INTEGER },
                isKeySlice: { type: Type.BOOLEAN },
                outlinePolygon: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      x: { type: Type.NUMBER },
                      y: { type: Type.NUMBER },
                    },
                  },
                },
                anatomicalPath: { type: Type.STRING },
                relationships: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      targetStructure: { type: Type.STRING },
                      relation: { type: Type.STRING },
                      distanceMm: { type: Type.NUMBER },
                    },
                  },
                },
              },
            },
          },
          sliceSchedule: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                sliceIndex: { type: Type.INTEGER },
                isKeySlice: { type: Type.BOOLEAN },
                selectionReason: { type: Type.STRING },
                annotationLabel: { type: Type.STRING },
                confidence: { type: Type.NUMBER },
              },
            },
          },
        },
      },
    },
  });

  const text = (response.text ?? "{}").trim();
  return JSON.parse(text) as ImagingAnalysisResult;
}

export async function draftClinicalReport(params: {
  templateType: "pre_procedure" | "intra_procedure" | "post_procedure";
  modality: string;
  windowPreset: string;
  procedureName: string;
  findings: DecodedFinding[];
  deviceTelemetry: {
    deviceType: string;
    tipXyzMm: [number, number, number];
    insertionDepthMm: number;
    wallDistanceMm: number;
    vesselClearanceMm: number;
  };
  phiAnonymizedId: string;
}): Promise<{ title: string; reportMarkdown: string; criticalAlerts: string[] }> {
  const templateTitle =
    params.templateType === "pre_procedure"
      ? "Pre-Operative Procedural Planning Report"
      : params.templateType === "intra_procedure"
        ? "Intra-Operative Device Navigation & Depth Guidance Report"
        : "Post-Procedure Clinical Summary & Verification Report";

  const prompt = [
    `Draft a structured clinical report using the template: ${templateTitle}.`,
    `Anonymized Study ID (PHI-stripped): ${params.phiAnonymizedId}`,
    `Procedure: ${params.procedureName}`,
    `Imaging Modality & Windowing: ${params.modality} (Window: ${params.windowPreset}; Orientation: Patient Right on Image Left)`,
    `Device Guidance State: ${params.deviceTelemetry.deviceType} at tip (${params.deviceTelemetry.tipXyzMm.map((n) => n.toFixed(1)).join(", ")}) mm, insertion depth ${params.deviceTelemetry.insertionDepthMm.toFixed(1)} mm, airway/wall distance ${params.deviceTelemetry.wallDistanceMm.toFixed(1)} mm, nearest vessel clearance ${params.deviceTelemetry.vesselClearanceMm.toFixed(1)} mm.`,
    `Decoded Findings & Anatomical Relationships JSON:\n${JSON.stringify(params.findings, null, 2)}`,
    "Structure the report cleanly in Markdown with sections:",
    "1. Study & Anonymized Protocol Header",
    "2. Modality, HU Windowing & Sa2VA Switching Parameters",
    "3. Decoded Findings, Confidence Scores & Anatomical Pathways",
    "4. Anatomical Relationships & Critical Structure Clearances",
    "5. Device Trajectory / Procedural Technique",
    "6. Impression & Post-Procedure Recommendations",
    "Return JSON with `title`, `reportMarkdown`, and `criticalAlerts` (string array).",
  ].join("\n\n");

  const response = await ai.models.generateContent({
    model: "gemini-4-hydrogen",
    contents: prompt,
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          title: { type: Type.STRING },
          reportMarkdown: { type: Type.STRING },
          criticalAlerts: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
        },
      },
    },
  });

  const text = (response.text ?? "{}").trim();
  return JSON.parse(text) as { title: string; reportMarkdown: string; criticalAlerts: string[] };
}
