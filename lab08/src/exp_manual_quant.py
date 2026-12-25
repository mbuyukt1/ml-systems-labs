import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.model import OversizedCNN
from src.train import set_seed


def quantize_dequantize_symmetric_per_tensor(
    w: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor, float]:
    qmax = (1 << (bits - 1)) - 1
    max_abs = float(w.abs().max().item())
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int32)
    w_hat = q.to(torch.float32) * scale
    mse = float(torch.mean((w - w_hat) ** 2).item())
    return q, w_hat, mse


def quantize_dequantize_symmetric_per_channel(
    w: torch.Tensor, bits: int, ch_axis: int = 0
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Per-channel symmetric quantization along channel axis (e.g., dim=0 for Conv/Linear)."""
    qmax = (1 << (bits - 1)) - 1
    # Reshape max_abs per channel so it broadcasts cleanly across remaining dims
    reduce_dims = [d for d in range(w.ndim) if d != ch_axis]
    if reduce_dims:
        max_abs = w.abs().amax(dim=reduce_dims, keepdim=True)
    else:
        max_abs = w.abs()

    scale = torch.where(max_abs > 0.0, max_abs / qmax, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int32)
    w_hat = q.to(torch.float32) * scale
    mse = float(torch.mean((w - w_hat) ** 2).item())
    return q, w_hat, mse


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))

    out_dir = Path(cfg["runs_dir"]) / "step1_manual_quant"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load existing baseline if present, otherwise initialize fresh weights
    model = OversizedCNN(num_classes=10)
    ckpt_path = Path(cfg["checkpoints_dir"]) / "oversized_baseline.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        source_tag = str(ckpt_path)
    else:
        source_tag = "fresh_init_seed_" + str(cfg["seed"])

    # Pick first Conv2d weight tensor
    target_name = None
    target_tensor = None
    for name, param in model.named_parameters():
        if "features.0.weight" in name:
            target_name = name
            target_tensor = param.detach().clone().to(torch.float32)
            break
    if target_tensor is None:
        target_name, param = next(model.named_parameters())
        target_tensor = param.detach().clone().to(torch.float32)

    bit_widths = [8, 4, 2]
    rows: list[dict] = []

    for bits in bit_widths:
        q_pt, _, mse_pt = quantize_dequantize_symmetric_per_tensor(target_tensor, bits=bits)
        q_pc, _, mse_pc = quantize_dequantize_symmetric_per_channel(
            target_tensor, bits=bits, ch_axis=0
        )
        scale_pt = float(target_tensor.abs().max().item()) / ((1 << (bits - 1)) - 1)
        ratio_pc_to_pt = (mse_pc / mse_pt) if mse_pt > 0.0 else 1.0

        row = {
            "tensor_name": target_name,
            "shape": str(list(target_tensor.shape)),
            "bits": bits,
            "qmin": -((1 << (bits - 1)) - 1),
            "qmax": (1 << (bits - 1)) - 1,
            "zero_point": 0,
            "per_tensor_scale": round(scale_pt, 8),
            "per_tensor_mse": f"{mse_pt:.8e}",
            "per_channel_mse": f"{mse_pc:.8e}",
            "mse_ratio_pc_vs_pt": round(ratio_pc_to_pt, 6),
            "sample_q_int_vals": q_pt.flatten()[:6].tolist(),
        }
        rows.append(row)
        print(
            f"[{target_name}] {bits}-bit (zp=0) | "
            f"Per-Tensor MSE: {mse_pt:.6e} | Per-Channel MSE: {mse_pc:.6e}"
        )

    payload = {
        "weights_source": source_tag,
        "tensor_name": target_name,
        "shape": list(target_tensor.shape),
        "results": rows,
    }
    (out_dir / "manual_quant_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (out_dir / "manual_quant_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {out_dir / 'manual_quant_results.csv'} & manual_quant_results.json")


if __name__ == "__main__":
    main()