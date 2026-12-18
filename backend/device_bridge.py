"""Surgical device tracking telemetry bridge and Sa2VA / Qwen3-VL + SAM 2 schema."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Literal, Tuple


DeviceType = Literal["guidewire", "biopsy_needle", "bronchoscope"]
ImagingModality = Literal["ct", "mri", "ultrasound", "chest_xray", "radiograph", "angiogram"]


@dataclass
class DevicePose:
    device_id: str
    device_type: DeviceType
    tip_xyz_mm: Tuple[float, float, float]
    direction_vector: Tuple[float, float, float]
    insertion_depth_mm: float
    wall_distance_mm: float
    vessel_clearance_mm: float
    timestamp_ms: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class SliceFindingOutline:
    finding_id: str
    label: str
    category: str
    confidence: float
    slice_index: int
    is_key_slice: bool
    outline_polygon: List[Tuple[float, float]]
    anatomical_path: str
    relationships: List[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


HU_WINDOW_PRESETS: Dict[str, Dict[str, int]] = {
    "lung": {"wl": -600, "ww": 1500},
    "soft_tissue": {"wl": 40, "ww": 400},
    "bone": {"wl": 400, "ww": 1800},
    "vessels": {"wl": 150, "ww": 600},
}


def compute_evenly_spaced_and_key_slices(
    total_slices: int,
    key_slices: List[int],
    num_even: int = 8,
) -> List[Dict[str, object]]:
    """Selects evenly spaced slices merged with pathology key slices for VLM + SAM 2 decoding."""
    even_indices = sorted({int(round(i * (total_slices - 1) / max(num_even - 1, 1))) for i in range(num_even)})
    key_set = set(key_slices)
    combined = sorted(set(even_indices) | key_set)
    return [
        {
            "slice_index": idx,
            "is_key_slice": idx in key_set,
            "selection_reason": "key_pathology" if idx in key_set else "evenly_spaced",
        }
        for idx in combined
    ]
