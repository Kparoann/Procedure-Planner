"""Pixel-space ~100M parameter U-Net for depth-conditioned surgical flow matching.

Architecture specs:
- Operates directly in RGB pixel space (depth + noise + AeroPath mask -> velocity v_theta)
- ~100M parameters configured for CPU INT8 ONNX Runtime deployment
- Procedure & anatomical site conditioning via FiLM scale/shift + cross-attention bias
- Exponential Moving Average (EMA) weights with fine-tuning checkpoint resume
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


PROCEDURE_VOCAB: Dict[str, int] = {
    "bronchoscopy_rul": 0,
    "bronchoscopy_lul": 1,
    "coronary_pci_lad": 2,
    "percutaneous_lung_biopsy": 3,
    "ultrasound_vascular_access": 4,
    "neuro_endoscopic_biopsy": 5,
    "thoracic_vats_resection": 6,
    "hepato_biliary_drainage": 7,
}

SITE_VOCAB: Dict[str, int] = {
    "right_upper_lobe": 0,
    "left_upper_lobe": 1,
    "left_anterior_descending": 2,
    "carina_main_bronchus": 3,
    "subclavian_ijv": 4,
    "lateral_ventricle": 5,
    "pleural_cavity": 6,
    "hepatic_hilum": 7,
}


@dataclass(frozen=True)
class UNetConfig:
    in_channels: int = 6  # noisy RGB (3) + depth map (1) + AeroPath boundary/lumen encoding (2)
    out_channels: int = 3  # RGB velocity field
    base_channels: int = 192
    channel_mults: Tuple[int, ...] = (1, 2, 3, 4)
    num_res_blocks: int = 2
    attn_resolutions: Tuple[int, ...] = (16, 8)
    cond_dim: int = 512
    num_heads: int = 8
    dropout: float = 0.0
    image_size: int = 256


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
            / half
        )
        args = timesteps.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class ProcedureConditioningEncoder(nn.Module):
    """Encodes procedure ID, anatomical surgical site, and depth convention flag."""

    def __init__(self, cond_dim: int = 512) -> None:
        super().__init__()
        self.proc_emb = nn.Embedding(len(PROCEDURE_VOCAB), cond_dim // 2)
        self.site_emb = nn.Embedding(len(SITE_VOCAB), cond_dim // 2)
        # Depth convention: 0 = BREA disparity (near=high), 1 = metric wall distance (larger=farther)
        self.depth_mode_emb = nn.Embedding(2, cond_dim // 4)
        self.proj = nn.Sequential(
            nn.Linear(cond_dim + cond_dim // 4, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(
        self,
        procedure_ids: torch.Tensor,
        site_ids: torch.Tensor,
        depth_mode_ids: torch.Tensor,
    ) -> torch.Tensor:
        p = self.proc_emb(procedure_ids)
        s = self.site_emb(site_ids)
        d = self.depth_mode_emb(depth_mode_ids)
        return self.proj(torch.cat([p, s, d], dim=-1))


class FiLMResBlock(nn.Module):
    """Residual block with GroupNorm + SiLU + FiLM conditioning."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SpatialSelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = (c // self.num_heads) ** -0.5
        attn = torch.softmax(torch.einsum("bhcn,bhcm->bhnm", q, k) * scale, dim=-1)
        out = torch.einsum("bhnm,bhcm->bhcn", attn, v).reshape(b, c, h, w)
        return x + self.proj(out)


class PixelUNet100M(nn.Module):
    """~100M parameter pixel-space U-Net with intermediate feature taps for DINOv2 REPA."""

    def __init__(self, cfg: Optional[UNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or UNetConfig()
        c0 = self.cfg.base_channels
        cond_dim = self.cfg.cond_dim

        self.time_mlp = nn.Sequential(
            SinusoidalTimestepEmbedding(c0),
            nn.Linear(c0, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.profile_encoder = ProcedureConditioningEncoder(cond_dim)
        self.stem = nn.Conv2d(self.cfg.in_channels, c0, kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch_stack = [c0]
        cur_ch = c0
        cur_res = self.cfg.image_size

        for level, mult in enumerate(self.cfg.channel_mults):
            out_ch = c0 * mult
            level_blocks = nn.ModuleList()
            for _ in range(self.cfg.num_res_blocks):
                block = nn.ModuleDict({"res": FiLMResBlock(cur_ch, out_ch, cond_dim, self.cfg.dropout)})
                if cur_res in self.cfg.attn_resolutions:
                    block["attn"] = SpatialSelfAttention(out_ch, self.cfg.num_heads)
                level_blocks.append(block)
                cur_ch = out_ch
                ch_stack.append(cur_ch)
            self.down_blocks.append(level_blocks)
            if level < len(self.cfg.channel_mults) - 1:
                self.down_samples.append(nn.Conv2d(cur_ch, cur_ch, kernel_size=3, stride=2, padding=1))
                ch_stack.append(cur_ch)
                cur_res //= 2
            else:
                self.down_samples.append(nn.Identity())

        # Bottleneck (tapped for REPA DINOv2 representation alignment)
        self.mid_res1 = FiLMResBlock(cur_ch, cur_ch, cond_dim, self.cfg.dropout)
        self.mid_attn = SpatialSelfAttention(cur_ch, self.cfg.num_heads)
        self.mid_res2 = FiLMResBlock(cur_ch, cur_ch, cond_dim, self.cfg.dropout)

        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for level in reversed(range(len(self.cfg.channel_mults))):
            out_ch = c0 * self.cfg.channel_mults[level]
            level_blocks = nn.ModuleList()
            for _ in range(self.cfg.num_res_blocks + 1):
                skip_ch = ch_stack.pop()
                block = nn.ModuleDict(
                    {"res": FiLMResBlock(cur_ch + skip_ch, out_ch, cond_dim, self.cfg.dropout)}
                )
                if cur_res in self.cfg.attn_resolutions:
                    block["attn"] = SpatialSelfAttention(out_ch, self.cfg.num_heads)
                level_blocks.append(block)
                cur_ch = out_ch
            self.up_blocks.append(level_blocks)
            if level > 0:
                self.up_samples.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"),
                        nn.Conv2d(cur_ch, cur_ch, kernel_size=3, padding=1),
                    )
                )
                cur_res *= 2
            else:
                self.up_samples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(32, cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, self.cfg.out_channels, kernel_size=3, padding=1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        x_t: torch.Tensor,
        depth_map: torch.Tensor,
        seg_encoding: torch.Tensor,
        timesteps: torch.Tensor,
        procedure_ids: torch.Tensor,
        site_ids: torch.Tensor,
        depth_mode_ids: torch.Tensor,
        return_repa_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        cond = self.time_mlp(timesteps) + self.profile_encoder(procedure_ids, site_ids, depth_mode_ids)
        h = self.stem(torch.cat([x_t, depth_map, seg_encoding], dim=1))
        skips = [h]

        for level_blocks, down in zip(self.down_blocks, self.down_samples):
            for block in level_blocks:
                h = block["res"](h, cond)
                if "attn" in block:
                    h = block["attn"](h)
                skips.append(h)
            if not isinstance(down, nn.Identity):
                h = down(h)
                skips.append(h)

        h = self.mid_res1(h, cond)
        h = self.mid_attn(h)
        repa_feat = h
        h = self.mid_res2(h, cond)

        for level_blocks, up in zip(self.up_blocks, self.up_samples):
            for block in level_blocks:
                skip = skips.pop()
                h = block["res"](torch.cat([h, skip], dim=1), cond)
                if "attn" in block:
                    h = block["attn"](h)
            if not isinstance(up, nn.Identity):
                h = up(h)

        velocity = self.out_conv(F.silu(self.out_norm(h)))
        if return_repa_features:
            return velocity, repa_feat
        return velocity


class EMAModel:
    """Exponential Moving Average tracker supporting fine-tuning checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> None:
        self._backup = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup.clear()

    def state_dict(self) -> Dict[str, object]:
        return {"decay": self.decay, "shadow": copy.deepcopy(self.shadow)}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.decay = float(state["decay"])  # type: ignore[arg-type]
        shadow = state["shadow"]
        if isinstance(shadow, dict):
            self.shadow = {k: v.clone() for k, v in shadow.items()}
