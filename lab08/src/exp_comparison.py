import copy
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import yaml

from src.model import OversizedCNN, StudentCNN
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


def apply_unstructured_pruning(model: nn.Module, amount: float = 0.4) -> nn.Module:
    m = copy.deepcopy(model)
    for _, module in m.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return m


def train_distilled_student(
    teacher: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    cfg: dict,
    device: torch.device,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> tuple[nn.Module, dict]:
    student = StudentCNN(num_classes=10).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    epochs = int(cfg["epochs"])

    for _ in range(1, epochs + 1):
        student.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            s_logits = student(images)
            with torch.no_grad():
                t_logits = teacher(images)

            ce_loss = F.cross_entropy(s_logits, labels)
            kd_loss = F.kl_div(
                F.log_softmax(s_logits / temperature, dim=1),
                F.softmax(t_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)

            loss = alpha * ce_loss + (1.0 - alpha) * kd_loss
            loss.backward()
            optimizer.step()

    val_loss, val_acc = evaluate(student, val_loader, nn.CrossEntropyLoss(), device)
    test_loss, test_acc = evaluate(student, test_loader, nn.CrossEntropyLoss(), device)
    return student, {
        "val_acc": round(val_acc, 6),
        "test_acc": round(test_acc, 6),
        "test_loss": round(test_loss, 6),
    }


def quantize_model_for_eval(
    model: nn.Module,
    calib_loader,
    backend: str,
    device: torch.device,
    mode: str = "static",
) -> nn.Module:
    if mode == "dynamic":
        q_dyn = torch.quantization.quantize_dynamic(
            copy.deepcopy(model).to(device),
            {nn.Linear},
            dtype=torch.qint8,
        )
        q_dyn.eval()
        return q_dyn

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

    wrapped = QuantizableWrapper(copy.deepcopy(model).to(device))
    wrapped.eval()
    wrapped.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    prepared = torch.ao.quantization.prepare(wrapped)
    with torch.no_grad():
        for images, _ in calib_loader:
            _ = prepared(images.to(device))
    converted = torch.ao.quantization.convert(prepared)
    converted.eval()
    return converted


def record_variant(
    name: str,
    family: str,
    quant_mode: str,
    model: nn.Module,
    ckpt_path: Path,
    test_loader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    torch.save(model.state_dict(), ckpt_path)
    _, test_acc = evaluate(model, test_loader, criterion, device)
    lat_bs1 = measure_latency_ms_per_sample(model, device, batch_size=1)
    lat_bs128 = measure_latency_ms_per_sample(model, device, batch_size=128)
    size_mb = get_file_size_mb(ckpt_path)

    return {
        "variant": name,
        "family": family,
        "quant_mode": quant_mode,
        "test_acc": round(test_acc, 6),
        "size_mb": size_mb,
        "lat_bs1_ms": lat_bs1["ms_per_sample"],
        "lat_bs128_ms": lat_bs128["ms_per_sample"],
        "throughput_bs128": lat_bs128["samples_per_sec"],
    }


def plot_comparisons(rows: list[dict], out_dir: Path) -> None:
    labels = [r["variant"] for r in rows]
    accs = [r["test_acc"] * 100.0 for r in rows]
    lat_bs1 = [r["lat_bs1_ms"] for r in rows]
    sizes = [r["size_mb"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: Accuracy vs Latency (BS=1 ms/sample)
    axes[0].scatter(lat_bs1, accs, s=80)
    for lbl, x, y in zip(labels, lat_bs1, accs):
        axes[0].annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[0].set_title("Test Accuracy (%) vs Latency (BS=1, ms/sample)")
    axes[0].set_xlabel("Latency BS=1 (ms/sample)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Plot 2: Accuracy vs Model Size (MB)
    axes[1].scatter(sizes, accs, s=80)
    for lbl, x, y in zip(labels, sizes, accs):
        axes[1].annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[1].set_title("Test Accuracy (%) vs Checkpoint Size (MB)")
    axes[1].set_xlabel("Checkpoint Size (MB)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_vs_latency_and_size.png", dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cpu")

    out_dir = Path(cfg["runs_dir"]) / "step5_comparison"
    ckpt_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_ckpt_path = ckpt_dir / "oversized_baseline.pt"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing {base_ckpt_path}. Run `python -u -m src.exp_dynamic_quant` first."
        )

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=cfg["data_dir"],
        batch_size=int(cfg["batch_size"]),
        val_batch_size=int(cfg["val_batch_size"]),
        num_workers=int(cfg["num_workers"]),
        seed=seed,
    )

    # 500 random training samples for static calibration
    train_ds = train_loader.dataset
    rng = torch.Generator().manual_seed(seed)
    calib_indices = torch.randperm(len(train_ds), generator=rng)[:500].tolist()
    calib_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(train_ds, calib_indices),
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )

    criterion = nn.CrossEntropyLoss()
    backend = select_backend()

    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    baseline_model = OversizedCNN(num_classes=10).to(device)
    baseline_model.load_state_dict(copy.deepcopy(ckpt["model_state_dict"]))
    baseline_model.eval()

    pruned_model = apply_unstructured_pruning(baseline_model, amount=0.4)

    set_seed(seed)
    distilled_model, _ = train_distilled_student(
        teacher=baseline_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        device=device,
        temperature=4.0,
        alpha=0.5,
    )

    dyn_quant_model = quantize_model_for_eval(baseline_model, calib_loader, backend, device, mode="dynamic")
    static_quant_model = quantize_model_for_eval(baseline_model, calib_loader, backend, device, mode="static")
    pruned_quant_model = quantize_model_for_eval(pruned_model, calib_loader, backend, device, mode="static")
    distilled_quant_model = quantize_model_for_eval(distilled_model, calib_loader, backend, device, mode="static")

    variants_spec = [
        ("baseline", "oversized_cnn", "fp32", baseline_model, ckpt_dir / "cmp_baseline.pt"),
        ("pruned", "oversized_pruned_40pct", "fp32", pruned_model, ckpt_dir / "cmp_pruned.pt"),
        ("distilled", "student_cnn_kd", "fp32", distilled_model, ckpt_dir / "cmp_distilled.pt"),
        ("dynamic_quant", "oversized_cnn", "dynamic_int8", dyn_quant_model, ckpt_dir / "cmp_dynamic_quant.pt"),
        ("static_quant", "oversized_cnn", "static_int8", static_quant_model, ckpt_dir / "cmp_static_quant.pt"),
        ("pruned_quant", "oversized_pruned_40pct", "static_int8", pruned_quant_model, ckpt_dir / "cmp_pruned_quant.pt"),
        ("distilled_quant", "student_cnn_kd", "static_int8", distilled_quant_model, ckpt_dir / "cmp_distilled_quant.pt"),
    ]

    rows: list[dict] = []
    for v_name, fam, q_mode, m_obj, p_path in variants_spec:
        row = record_variant(v_name, fam, q_mode, m_obj, p_path, test_loader, criterion, device)
        rows.append(row)
        print(
            f"[{row['variant']:15s}] Acc: {row['test_acc']:.4f} | "
            f"Size: {row['size_mb']:.4f} MB | BS1: {row['lat_bs1_ms']:.5f} ms | BS128: {row['lat_bs128_ms']:.5f} ms"
        )

    deployment_recommendations = {
        "cloud": {
            "recommended_variant": "static_quant or baseline (with ONNX Runtime)",
            "rationale": "High batch throughput and accuracy matter most; static INT8 or ONNX Runtime accelerates batch inference while keeping accuracy high.",
        },
        "edge": {
            "recommended_variant": "static_quant or distilled_quant",
            "rationale": "Balances low latency, compact footprint, and strong accuracy on resource-constrained edge processors.",
        },
        "mobile": {
            "recommended_variant": "distilled_quant",
            "rationale": "Compact StudentCNN architecture (~100k params) combined with INT8 quantization minimizes memory and battery overhead on mobile devices.",
        },
        "tinyml": {
            "recommended_variant": "distilled_quant",
            "rationale": "Strict KB/MB SRAM and flash limits favor the smallest parameter footprint paired with integer quantization.",
        },
    }

    plot_comparisons(rows, out_dir)

    payload = {
        "backend": backend,
        "results": rows,
        "deployment_recommendations": deployment_recommendations,
    }
    (out_dir / "comparison_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "comparison_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {out_dir / 'comparison_results.csv'}, comparison_results.json & accuracy_vs_latency_and_size.png")


if __name__ == "__main__":
    main()