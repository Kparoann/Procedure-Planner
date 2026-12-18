"""Export EMA PixelUNet100M to ONNX, quantize to INT8, and benchmark CPU ONNX Runtime latency."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from models.unet_100m import EMAModel, PixelUNet100M, UNetConfig


class VelocityExportWrapper(torch.nn.Module):
    def __init__(self, unet: PixelUNet100M) -> None:
        super().__init__()
        self.unet = unet

    def forward(
        self,
        x_t: torch.Tensor,
        depth_map: torch.Tensor,
        seg_encoding: torch.Tensor,
        timesteps: torch.Tensor,
        procedure_ids: torch.Tensor,
        site_ids: torch.Tensor,
        depth_mode_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.unet(x_t, depth_map, seg_encoding, timesteps, procedure_ids, site_ids, depth_mode_ids)


def export_and_quantize(checkpoint_path: Optional[str], out_dir: Path, image_size: int = 256) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    unet = PixelUNet100M(UNetConfig(image_size=image_size)).eval()

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        unet.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema = EMAModel(unet)
            ema.load_state_dict(ckpt["ema"])
            ema.apply_shadow(unet)

    wrapper = VelocityExportWrapper(unet).eval()
    fp32_path = out_dir / "pixel_unet_100m_fp32.onnx"
    int8_path = out_dir / "pixel_unet_100m_int8.onnx"

    dummy_inputs = (
        torch.randn(1, 3, image_size, image_size),
        torch.rand(1, 1, image_size, image_size),
        torch.zeros(1, 2, image_size, image_size),
        torch.tensor([0.5], dtype=torch.float32),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
    )

    torch.onnx.export(
        wrapper,
        dummy_inputs,
        str(fp32_path),
        opset_version=17,
        input_names=["x_t", "depth_map", "seg_encoding", "timesteps", "procedure_ids", "site_ids", "depth_mode_ids"],
        output_names=["velocity"],
        dynamic_axes={"x_t": {0: "batch"}, "depth_map": {0: "batch"}, "seg_encoding": {0: "batch"}},
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return int8_path


def benchmark_cpu_runtime(onnx_path: Path, image_size: int = 256, runs: int = 10) -> float:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    feeds = {
        "x_t": np.random.randn(1, 3, image_size, image_size).astype(np.float32),
        "depth_map": np.random.rand(1, 1, image_size, image_size).astype(np.float32),
        "seg_encoding": np.zeros((1, 2, image_size, image_size), dtype=np.float32),
        "timesteps": np.array([0.5], dtype=np.float32),
        "procedure_ids": np.array([0], dtype=np.int64),
        "site_ids": np.array([0], dtype=np.int64),
        "depth_mode_ids": np.array([0], dtype=np.int64),
    }
    session.run(["velocity"], feeds)  # warmup
    t0 = time.perf_counter()
    for _ in range(runs):
        session.run(["velocity"], feeds)
    elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    print(f"CPU INT8 step latency: {elapsed_ms:.2f} ms")
    return elapsed_ms


if __name__ == "__main__":
    from typing import Optional

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/latest/onnx"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--benchmark", action="store_true")
    cli_args = parser.parse_args()

    int8_model = export_and_quantize(cli_args.checkpoint, cli_args.out_dir, cli_args.image_size)
    if cli_args.benchmark:
        benchmark_cpu_runtime(int8_model, cli_args.image_size)
