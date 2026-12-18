"""AeroPath segmentation depth rendering, BREA disparity vs metric wall distance,
depth-map caching with cloned code fingerprint, and PHI-safe medical data handling.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


class DepthConvention(str, Enum):
    """Depth conventions per modality and procedure.

    - BREA_DISPARITY: Default raw BREA-style disparity (near = high value)
    - METRIC_WALL_DISTANCE: CT, Ultrasound, or MRI derived metric wall distance (larger = farther)
    """

    BREA_DISPARITY = "brea_disparity"
    METRIC_WALL_DISTANCE = "metric_wall_distance"


PHI_DICOM_TAGS = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAddress",
    "ReferringPhysicianName",
    "InstitutionName",
    "AccessionNumber",
)


class SecureMedicalDataHandler:
    """Strips Protected Health Information (PHI) and produces deterministic HMAC study hashes."""

    def __init__(self, secret_salt_env: str = "AEROFLOW_PHI_HMAC_KEY") -> None:
        raw_key = os.environ.get(secret_salt_env, "ephemeral-in-memory-session-key")
        self._key = raw_key.encode("utf-8")

    def anonymize_study_id(self, study_uid: str) -> str:
        digest = hmac.new(self._key, study_uid.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"ANON-{digest[:16].upper()}"

    def sanitize_metadata(self, metadata: Dict[str, object]) -> Dict[str, object]:
        clean: Dict[str, object] = {}
        for k, v in metadata.items():
            if k in PHI_DICOM_TAGS:
                continue
            if k == "StudyInstanceUID" and isinstance(v, str):
                clean["AnonymizedStudyHash"] = self.anonymize_study_id(v)
                continue
            clean[k] = v
        clean["phi_stripped"] = True
        return clean


@dataclass(frozen=True)
class ProcedureProfile:
    procedure_id: str
    anatomical_site: str
    default_convention: DepthConvention
    max_depth_mm: float
    hu_target_range: Tuple[int, int]


PROCEDURE_PROFILES: Dict[str, ProcedureProfile] = {
    "bronchoscopy_rul": ProcedureProfile(
        procedure_id="bronchoscopy_rul",
        anatomical_site="right_upper_lobe",
        default_convention=DepthConvention.BREA_DISPARITY,
        max_depth_mm=85.0,
        hu_target_range=(-1000, -450),
    ),
    "coronary_pci_lad": ProcedureProfile(
        procedure_id="coronary_pci_lad",
        anatomical_site="left_anterior_descending",
        default_convention=DepthConvention.BREA_DISPARITY,
        max_depth_mm=60.0,
        hu_target_range=(120, 480),
    ),
    "percutaneous_lung_biopsy": ProcedureProfile(
        procedure_id="percutaneous_lung_biopsy",
        anatomical_site="right_upper_lobe",
        default_convention=DepthConvention.METRIC_WALL_DISTANCE,
        max_depth_mm=140.0,
        hu_target_range=(-750, 80),
    ),
    "ultrasound_vascular_access": ProcedureProfile(
        procedure_id="ultrasound_vascular_access",
        anatomical_site="subclavian_ijv",
        default_convention=DepthConvention.METRIC_WALL_DISTANCE,
        max_depth_mm=55.0,
        hu_target_range=(10, 70),
    ),
    "neuro_endoscopic_biopsy": ProcedureProfile(
        procedure_id="neuro_endoscopic_biopsy",
        anatomical_site="lateral_ventricle",
        default_convention=DepthConvention.BREA_DISPARITY,
        max_depth_mm=70.0,
        hu_target_range=(0, 45),
    ),
}


class AeroPathDepthRenderer:
    """Renders normalized depth maps and 2-channel anatomical encodings from AeroPath segmentations."""

    def __init__(self, image_size: int = 256) -> None:
        self.image_size = image_size

    def normalize_depth(
        self,
        raw_depth: np.ndarray,
        convention: DepthConvention,
        max_depth_mm: float = 85.0,
    ) -> np.ndarray:
        """Converts BREA disparity (near=high) or metric wall distance (larger=farther) into [0, 1]."""
        arr = np.asarray(raw_depth, dtype=np.float32)
        if convention == DepthConvention.BREA_DISPARITY:
            # Near=high -> invert smoothly to normalized proximity depth
            d_min, d_max = float(arr.min()), float(arr.max())
            span = max(d_max - d_min, 1e-6)
            return np.clip((arr - d_min) / span, 0.0, 1.0)
        # Metric wall distance (larger = farther) in mm -> normalized [0, 1]
        return np.clip(arr / max(max_depth_mm, 1e-6), 0.0, 1.0)

    def render_from_aeropath_mask(
        self,
        airway_mask: np.ndarray,
        vessel_mask: np.ndarray,
        procedure_key: str,
        convention_override: Optional[DepthConvention] = None,
    ) -> Tuple[np.ndarray, np.ndarray, ProcedureProfile]:
        """Ray-march simplified 2D/3D AeroPath segmentation slice into depth + 2ch encoding."""
        profile = PROCEDURE_PROFILES.get(procedure_key, PROCEDURE_PROFILES["bronchoscopy_rul"])
        convention = convention_override or profile.default_convention

        h, w = airway_mask.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = h * 0.5, w * 0.5
        radial_dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(h, w)

        lumen = (airway_mask > 0.5).astype(np.float32)
        wall = (vessel_mask > 0.5).astype(np.float32)

        # Simulated lumen tunnel depth (center = deep/farther, wall = near)
        metric_mm = np.clip((1.0 - radial_dist * 1.4) * profile.max_depth_mm * (0.4 + 0.6 * lumen), 2.0, profile.max_depth_mm)
        if convention == DepthConvention.BREA_DISPARITY:
            raw = 1.0 / np.maximum(metric_mm, 1.0)
        else:
            raw = metric_mm

        depth_norm = self.normalize_depth(raw, convention, profile.max_depth_mm)
        seg_encoding = np.stack([lumen, wall], axis=0).astype(np.float32)
        return depth_norm[None, :, :], seg_encoding, profile


class DepthCacheManager:
    """Caches precomputed depth maps alongside a cloned copy of the generator code."""

    def __init__(self, cache_root: Path, source_root: Path) -> None:
        self.cache_root = Path(cache_root)
        self.source_root = Path(source_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._clone_code_snapshot()

    def _clone_code_snapshot(self) -> None:
        snapshot_dir = self.cache_root / "code_clone"
        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)
        shutil.copytree(
            self.source_root,
            snapshot_dir,
            ignore=shutil.ignore_patterns("runs", "cache", "__pycache__", "*.pyc", "*.onnx"),
        )

    def cache_key(self, study_hash: str, procedure_key: str, convention: DepthConvention) -> str:
        payload = f"{study_hash}:{procedure_key}:{convention.value}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:20]

    def save(
        self,
        key: str,
        depth_tensor: np.ndarray,
        seg_encoding: np.ndarray,
        metadata: Dict[str, object],
    ) -> Path:
        out_path = self.cache_root / f"{key}.npz"
        np.savez_compressed(out_path, depth=depth_tensor, seg=seg_encoding)
        meta_path = self.cache_root / f"{key}.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return out_path
