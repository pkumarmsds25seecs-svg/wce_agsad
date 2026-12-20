"""Week-3 Efficiency Profiler: Params, exact GFLOPs (PyTorch FlopCounterMode), CPU & GPU latency.

Uses PyTorch 2.1+'s built-in `FlopCounterMode` instead of `thop` so ViT attention
matrix multiplications (`scaled_dot_product_attention` / `bmm`) are accurately counted.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.class_mapping import KVASIR_11_CLASSES
from src.utils import load_yaml, save_json


def count_gflops_exact(model: torch.nn.Module, x: torch.Tensor) -> float | None:
    """Count exact forward GFLOPs including ViT attention using PyTorch FlopCounterMode."""
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as flop_counter:
            with torch.no_grad():
                _ = model(x)
        return float(flop_counter.get_total_flops()) / 1e9
    except Exception:
        return None


def benchmark_model(
    model: torch.nn.Module,
    img_size: int,
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
) -> dict:
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    gflops = count_gflops_exact(model, x)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters

    return {
        "device": str(device),
        "params_M": round(params_m, 3),
        # FlopCounterMode counts a multiply-add as 2 FLOPs. Papers and timm model cards
        # usually quote GMACs, so both are reported: GMACs = GFLOPs / 2.
        "GFLOPs": round(gflops, 3) if gflops is not None else None,
        "GMACs": round(gflops / 2.0, 3) if gflops is not None else None,
        "latency_ms_per_img": round(elapsed_ms, 3),
        "fps": round(1000.0 / max(elapsed_ms, 1e-6), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile TinyViT-5M vs DINOv2-reg efficiency.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out", type=str, default="runs/efficiency_profile.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    img_size = int(cfg["models"]["img_size"])
    num_classes = len(KVASIR_11_CLASSES)

    # Pure deployment backbones (no training-only distillation projectors)
    student = timm.create_model(
        cfg["models"]["student_name"], pretrained=False, num_classes=num_classes
    )
    teacher = timm.create_model(
        cfg["models"]["teacher_name"],
        pretrained=False,
        num_classes=num_classes,
        img_size=img_size,
        dynamic_img_size=True,
    )

    report = {}
    for name, model in [("TinyViT-5M (11-class)", student), ("DINOv2-B14-reg (11-class)", teacher)]:
        report[name] = {"cpu": benchmark_model(model, img_size, torch.device("cpu"))}
        if torch.cuda.is_available():
            report[name]["cuda"] = benchmark_model(model, img_size, torch.device("cuda"))
        print(f"[{name}] {report[name]}")

    save_json(report, args.out)
    print(f"Saved efficiency profile to {args.out}")


if __name__ == "__main__":
    main()
