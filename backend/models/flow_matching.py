"""Conditional Flow Matching objective, ODE sampler, and DINOv2 REPA alignment loss."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2REPALoss(nn.Module):
    """Representation Alignment (REPA) loss using frozen DINOv2 features via torch.hub."""

    def __init__(
        self,
        unet_feat_dim: int = 768,
        dinov2_variant: str = "dinov2_vitb14",
        proj_dim: int = 768,
        weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.dinov2_variant = dinov2_variant
        self._dino: Optional[nn.Module] = None
        self.projector = nn.Sequential(
            nn.Conv2d(unet_feat_dim, proj_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(proj_dim, proj_dim, kernel_size=1),
        )

    def _ensure_dinov2(self, device: torch.device) -> nn.Module:
        if self._dino is None:
            dino = torch.hub.load("facebookresearch/dinov2", self.dinov2_variant)
            dino.eval()
            for p in dino.parameters():
                p.requires_grad_(False)
            self._dino = dino.to(device)
        return self._dino

    def forward(self, unet_mid_feat: torch.Tensor, target_rgb: torch.Tensor) -> torch.Tensor:
        dino = self._ensure_dinov2(target_rgb.device)
        # DINOv2 expects 224x224 or multiples of 14
        img_224 = F.interpolate(target_rgb, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feats_dict = dino.forward_features(img_224)
            patch_tokens = feats_dict["x_norm_patchtokens"]  # [B, 256, D]
            b, n, d = patch_tokens.shape
            side = int(n**0.5)
            dino_spatial = patch_tokens.transpose(1, 2).reshape(b, d, side, side)

        proj = self.projector(unet_mid_feat)
        proj_resized = F.interpolate(proj, size=dino_spatial.shape[-2:], mode="bilinear", align_corners=False)

        proj_norm = F.normalize(proj_resized, dim=1)
        dino_norm = F.normalize(dino_spatial, dim=1)
        cosine_sim = (proj_norm * dino_norm).sum(dim=1)
        return self.weight * (1.0 - cosine_sim.mean())


class ConditionalFlowMatcher:
    """Optimal-Transport Conditional Flow Matching (OT-CFM) for Depth + Noise -> RGB."""

    def __init__(self, sigma_min: float = 1e-4) -> None:
        self.sigma_min = sigma_min

    def sample_xt_and_target(
        self,
        x1_rgb: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x1_rgb.shape[0]
        device = x1_rgb.device
        if t is None:
            t = torch.rand(b, device=device)
        x0_noise = torch.randn_like(x1_rgb)
        t_view = t[:, None, None, None]
        x_t = (1.0 - (1.0 - self.sigma_min) * t_view) * x0_noise + t_view * x1_rgb
        target_velocity = x1_rgb - (1.0 - self.sigma_min) * x0_noise
        return x_t, t, target_velocity

    @torch.no_grad()
    def sample_ode(
        self,
        model: nn.Module,
        depth_map: torch.Tensor,
        seg_encoding: torch.Tensor,
        procedure_ids: torch.Tensor,
        site_ids: torch.Tensor,
        depth_mode_ids: torch.Tensor,
        num_steps: int = 8,
        method: str = "heun",
    ) -> torch.Tensor:
        b, _, h, w = depth_map.shape
        x = torch.randn((b, 3, h, w), device=depth_map.device, dtype=depth_map.dtype)
        dt = 1.0 / float(num_steps)

        for step in range(num_steps):
            t_cur = torch.full((b,), step * dt, device=depth_map.device)
            v1 = model(x, depth_map, seg_encoding, t_cur, procedure_ids, site_ids, depth_mode_ids)
            if method == "heun" and step < num_steps - 1:
                t_next = torch.full((b,), (step + 1) * dt, device=depth_map.device)
                x_euler = x + v1 * dt
                v2 = model(x_euler, depth_map, seg_encoding, t_next, procedure_ids, site_ids, depth_mode_ids)
                x = x + 0.5 * (v1 + v2) * dt
            else:
                x = x + v1 * dt

        return x.clamp(-1.0, 1.0)
