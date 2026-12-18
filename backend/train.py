"""Train PixelUNet100M from scratch or fine-tune from EMA checkpoint with DINOv2 REPA loss.

Features:
- Timestamped run directory: runs/<procedure>_<YYYYMMDD_HHMMSS>/
- Atomic symlink: runs/latest -> <run_dir>
- Code clone snapshot inside <run_dir>/code_snapshot/
- Pre-cached AeroPath depth maps with cloned code fingerprint
- REPA alignment term with frozen DINOv2 features via torch.hub
- Pre-validation sharpness, contrast, and color quality filter gate
- EMA weight tracking & fine-tuning checkpoint resume
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from data.depth_aeropath import (
    AeroPathDepthRenderer,
    DepthCacheManager,
    DepthConvention,
    SecureMedicalDataHandler,
)
from data.quality_filter import ImageQualityFilter
from models.flow_matching import ConditionalFlowMatcher, DINOv2REPALoss
from models.unet_100m import EMAModel, PROCEDURE_VOCAB, PixelUNet100M, SITE_VOCAB, UNetConfig


def create_timestamped_run_dir(base_runs_dir: Path, procedure: str, source_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = base_runs_dir / f"{procedure}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "validation_samples").mkdir(exist_ok=True)

    # Clone full code snapshot into the timestamped directory
    snapshot_dir = run_dir / "code_snapshot"
    shutil.copytree(
        source_root,
        snapshot_dir,
        ignore=shutil.ignore_patterns("runs", "cache", "__pycache__", "*.pyc", "*.onnx"),
    )

    # Atomically update `latest` symlink
    latest_link = base_runs_dir / "latest"
    tmp_link = base_runs_dir / f".latest_{stamp}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(run_dir.name, tmp_link)
    os.replace(tmp_link, latest_link)
    return run_dir


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_root = Path(__file__).resolve().parent
    runs_root = source_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = create_timestamped_run_dir(runs_root, args.procedure, source_root)

    cache_manager = DepthCacheManager(source_root / "cache" / "depth_maps", source_root)
    phi_handler = SecureMedicalDataHandler()
    depth_renderer = AeroPathDepthRenderer(image_size=args.image_size)
    quality_gate = ImageQualityFilter()

    cfg = UNetConfig(image_size=args.image_size)
    model = PixelUNet100M(cfg).to(device)
    ema = EMAModel(model, decay=args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    start_step = 0
    if args.resume_checkpoint:
        ckpt = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt and not args.finetune_reset_opt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))

    flow_matcher = ConditionalFlowMatcher()
    repa_loss_fn: Optional[DINOv2REPALoss] = (
        DINOv2REPALoss(unet_feat_dim=cfg.base_channels * cfg.channel_mults[-1], weight=args.repa_weight).to(device)
        if args.use_repa
        else None
    )

    proc_id = PROCEDURE_VOCAB.get(args.procedure, 0)
    site_id = SITE_VOCAB.get(args.site, 0)
    convention = DepthConvention(args.depth_convention)
    depth_mode_id = 0 if convention == DepthConvention.BREA_DISPARITY else 1

    # Cache initial procedural AeroPath depth map with PHI-stripped metadata
    study_hash = phi_handler.anonymize_study_id(f"procedural-{args.procedure}-{args.site}")
    airway = np.ones((args.image_size, args.image_size), dtype=np.float32)
    vessel = np.zeros((args.image_size, args.image_size), dtype=np.float32)
    depth_np, seg_np, _ = depth_renderer.render_from_aeropath_mask(airway, vessel, args.procedure, convention)
    key = cache_manager.cache_key(study_hash, args.procedure, convention)
    cache_manager.save(key, depth_np, seg_np, phi_handler.sanitize_metadata({"StudyInstanceUID": study_hash}))

    depth_t = torch.from_numpy(depth_np)[None].repeat(args.batch_size, 1, 1, 1).to(device)
    seg_t = torch.from_numpy(seg_np)[None].repeat(args.batch_size, 1, 1, 1).to(device)
    proc_t = torch.full((args.batch_size,), proc_id, dtype=torch.long, device=device)
    site_t = torch.full((args.batch_size,), site_id, dtype=torch.long, device=device)
    mode_t = torch.full((args.batch_size,), depth_mode_id, dtype=torch.long, device=device)

    run_manifest = {
        "run_dir": str(run_dir),
        "procedure": args.procedure,
        "site": args.site,
        "depth_convention": convention.value,
        "parameter_count": model.parameter_count(),
        "use_repa": args.use_repa,
        "ema_decay": args.ema_decay,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    for step in range(start_step, start_step + args.steps):
        target_rgb = torch.randn((args.batch_size, 3, args.image_size, args.image_size), device=device).clamp(-1.0, 1.0)
        x_t, t, v_target = flow_matcher.sample_xt_and_target(target_rgb)

        if repa_loss_fn is not None:
            v_pred, mid_feat = model(
                x_t, depth_t, seg_t, t, proc_t, site_t, mode_t, return_repa_features=True
            )
            cfm_loss = F.mse_loss(v_pred, v_target)
            repa_loss = repa_loss_fn(mid_feat, (target_rgb + 1.0) * 0.5)
            loss = cfm_loss + repa_loss
        else:
            v_pred = model(x_t, depth_t, seg_t, t, proc_t, site_t, mode_t)
            loss = F.mse_loss(v_pred, v_target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)

        if (step + 1) % args.val_every == 0:
            ema.apply_shadow(model)
            sample = flow_matcher.sample_ode(
                model, depth_t[:1], seg_t[:1], proc_t[:1], site_t[:1], mode_t[:1], num_steps=8
            )
            ema.restore(model)
            img_np = ((sample[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
            q_report = quality_gate.evaluate(img_np)
            if q_report.passed:
                ckpt_path = run_dir / "checkpoints" / f"ema_step_{step + 1:06d}.pt"
                torch.save(
                    {"step": step + 1, "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict()},
                    ckpt_path,
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PixelUNet100M conditional flow matching.")
    parser.add_argument("--procedure", default="bronchoscopy_rul")
    parser.add_argument("--site", default="right_upper_lobe")
    parser.add_argument("--depth-convention", default="brea_disparity", choices=["brea_disparity", "metric_wall_distance"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--use-repa", action="store_true")
    parser.add_argument("--repa-weight", type=float, default=0.5)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--finetune-reset-opt", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
