"""Pre-validation image quality gate checking sharpness, contrast, and color integrity."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class QualityThresholds:
    min_sharpness_laplacian: float = 42.0
    min_rms_contrast: float = 0.085
    min_michelson_contrast: float = 0.25
    max_color_cast_delta: float = 0.34
    min_color_entropy: float = 3.2


@dataclass
class QualityReport:
    passed: bool
    sharpness_laplacian: float
    rms_contrast: float
    michelson_contrast: float
    color_cast_delta: float
    color_entropy: float
    failure_reasons: list[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class ImageQualityFilter:
    """Evaluates generated RGB surgical frames before validation checkpoint promotion."""

    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def _laplacian_variance(self, luma: np.ndarray) -> float:
        # 3x3 discrete 4-neighbor Laplacian kernel without external cv2 dependency
        center = luma[1:-1, 1:-1]
        lap = (
            luma[:-2, 1:-1]
            + luma[2:, 1:-1]
            + luma[1:-1, :-2]
            + luma[1:-1, 2:]
            - 4.0 * center
        )
        # Scale to uint8 intensity variance range [0..255]
        return float(np.var(lap * 255.0))

    def _shannon_entropy(self, luma: np.ndarray) -> float:
        bins = np.clip((luma * 255.0).astype(np.int32), 0, 255)
        hist = np.bincount(bins.ravel(), minlength=256).astype(np.float64)
        probs = hist / max(hist.sum(), 1.0)
        nonzero = probs[probs > 0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    def evaluate(self, rgb_image: np.ndarray) -> QualityReport:
        """Expects float32 RGB in [0, 1] or uint8 RGB in [0, 255] with shape (H, W, 3)."""
        arr = np.asarray(rgb_image, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)

        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

        sharpness = self._laplacian_variance(luma)
        rms_contrast = float(np.std(luma))
        l_min, l_max = float(np.min(luma)), float(np.max(luma))
        michelson = float((l_max - l_min) / max(l_max + l_min, 1e-6))

        channel_means = np.array([float(np.mean(r)), float(np.mean(g)), float(np.mean(b))])
        color_cast = float(np.max(channel_means) - np.min(channel_means))
        entropy = self._shannon_entropy(luma)

        reasons: list[str] = []
        if sharpness < self.thresholds.min_sharpness_laplacian:
            reasons.append(f"sharpness {sharpness:.1f} < {self.thresholds.min_sharpness_laplacian}")
        if rms_contrast < self.thresholds.min_rms_contrast:
            reasons.append(f"rms_contrast {rms_contrast:.3f} < {self.thresholds.min_rms_contrast}")
        if michelson < self.thresholds.min_michelson_contrast:
            reasons.append(f"michelson {michelson:.3f} < {self.thresholds.min_michelson_contrast}")
        if color_cast > self.thresholds.max_color_cast_delta:
            reasons.append(f"color_cast {color_cast:.3f} > {self.thresholds.max_color_cast_delta}")
        if entropy < self.thresholds.min_color_entropy:
            reasons.append(f"entropy {entropy:.2f} < {self.thresholds.min_color_entropy}")

        return QualityReport(
            passed=len(reasons) == 0,
            sharpness_laplacian=round(sharpness, 2),
            rms_contrast=round(rms_contrast, 4),
            michelson_contrast=round(michelson, 4),
            color_cast_delta=round(color_cast, 4),
            color_entropy=round(entropy, 3),
            failure_reasons=reasons,
        )
