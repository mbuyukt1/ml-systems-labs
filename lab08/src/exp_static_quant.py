import copy
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import yaml

from src.model import OversizedCNN
from src.train import (
    evaluate,
    get_dataloaders,
    get_file_size_mb,
    measure_latency_ms_per_sample,
    set_seed,
)


def select_backend() -> str:
    supported = list(torch.backends.quantized.supported_engines)
    for pref in ("fbgemm", "qnnpack", "x86", "onednn"):
        if pref in supported:
            torch.backends.quantized.engine = pref
            return pref
    chosen = supported[0] if supported else "none"
    if chosen != "none":
        torch.backends.quantized.engine = chosen
    return chosen


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cpu")

    out_dir = Path(cfg["runs_dir"]) / "step3_static_quant"
    ckpt_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / "oversized_baseline.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing {ckpt_path}. Run `python -u -m src.exp_dynamic_quant` first."
        )

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=cfg["data_dir"],
        batch_size=int(cfg["batch_size"]),
        val_batch_size=int(cfg["val_batch_size"]),
        num_workers=int(cfg["num_workers"]),
        seed=seed,
    )

    criterion = nn.CrossEntropyLoss()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    fp32_model = OversizedCNN(num_classes=10).to(device)
    fp32_model.load_state_dict(copy.deepcopy(ckpt["model_state_dict"]))
    fp32_model.eval()

    fp32_val_loss, fp32_val_acc = evaluate(fp32_model, val_loader, criterion, device)
    fp32_test_loss, fp32_test_acc = evaluate(fp32_model, test_loader, criterion, device)
    fp32_lat_bs1 = measure_latency_ms_per_sample(fp32_model, device, batch_size=1)
    fp32_lat_bs128 = measure_latency_ms_per_sample(fp32_model, device, batch_size=128)
    fp32_size_mb = get_file_size_mb(ckpt_path)

    backend = select_backend()

    # Sample 500 random training images for static quantization calibration
    train_ds = train_loader.dataset
    rng = torch.Generator().manual_seed(seed)
    calib_indices = torch.randperm(len(train_ds), generator=rng)[:500].tolist()
    calib_subset = Subset(train_ds, calib_indices)
    calib_loader = DataLoader(calib_subset, batch_size=64, shuffle=False, num_workers=0)

    # Eager static quantization with QuantStub / DeQuantStub wrapper
    class QuantizableWrapper(nn.Module):
        def __init__(self, base: nn.Module) -> None:
            super().__init__()
            self.quant = torch.ao.quantization.QuantStub()
            self.base = base
            self.dequant = torch.ao.quantization.DeQuantStub()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.quant(x)
            x = self.base(x)
            return self.dequant(x)

    q_model = QuantizableWrapper(copy.deepcopy(fp32_model)).to(device)
    q_model.eval()
    q_model.qconfig = torch.ao.quantization.get_default_qconfig(backend)

    prepared = torch.ao.quantization.prepare(q_model)
    with torch.no_grad():
        for images, _ in calib_loader:
            _ = prepared(images.to(device))

    static_q_model = torch.ao.quantization.convert(prepared)
    static_q_model.eval()

    sq_val_loss, sq_val_acc = evaluate(static_q_model, val_loader, criterion, device)
    sq_test_loss, sq_test_acc = evaluate(static_q_model, test_loader, criterion, device)
    sq_lat_bs1 = measure_latency_ms_per_sample(static_q_model, device, batch_size=1)
    sq_lat_bs128 = measure_latency_ms_per_sample(static_q_model, device, batch_size=128)

    sq_ckpt_path = ckpt_dir / "oversized_static_int8.pt"
    torch.save(static_q_model.state_dict(), sq_ckpt_path)
    sq_size_mb = get_file_size_mb(sq_ckpt_path)

    calibration_rationale = (
        "Static quantization fixes activation scale and zero-point parameters prior to inference "
        "using observed min/max/histogram statistics. A 500-sample subset drawn from the training "
        "distribution captures realistic feature magnitudes and class/pattern variety without "
        "distortion; unrepresentative or noisy calibration data would mis-estimate clipping bounds, "
        "causing either severe activation clipping or unnecessarily wide quantization step sizes."
    )

    rows = [
        {
            "variant": "fp32_baseline",
            "backend": "fp32",
            "calibration_samples": 0,
            "val_acc": round(fp32_val_acc, 6),
            "test_acc": round(fp32_test_acc, 6),
            "test_loss": round(fp32_test_loss, 6),
            "size_mb": fp32_size_mb,
            "lat_bs1_ms": fp32_lat_bs1["ms_per_sample"],
            "lat_bs128_ms": fp32_lat_bs128["ms_per_sample"],
            "throughput_bs128": fp32_lat_bs128["samples_per_sec"],
        },
        {
            "variant": "static_quant_int8",
            "backend": backend,
            "calibration_samples": len(calib_indices),
            "val_acc": round(sq_val_acc, 6),
            "test_acc": round(sq_test_acc, 6),
            "test_loss": round(sq_test_loss, 6),
            "size_mb": sq_size_mb,
            "lat_bs1_ms": sq_lat_bs1["ms_per_sample"],
            "lat_bs128_ms": sq_lat_bs128["ms_per_sample"],
            "throughput_bs128": sq_lat_bs128["samples_per_sec"],
        },
    ]

    (out_dir / "static_quant_results.json").write_text(
        json.dumps(
            {
                "selected_backend": backend,
                "calibration_samples": len(calib_indices),
                "calibration_rationale": calibration_rationale,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (out_dir / "static_quant_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"[{r['variant']:18s}] backend={r['backend']:7s} | calib={r['calibration_samples']:3d} | "
            f"Test Acc: {r['test_acc']:.4f} | Size: {r['size_mb']:.4f} MB | "
            f"BS1: {r['lat_bs1_ms']:.5f} ms | BS128: {r['lat_bs128_ms']:.5f} ms"
        )
    print(f"[SAVED] {out_dir / 'static_quant_results.csv'} & static_quant_results.json")


if __name__ == "__main__":
    main()