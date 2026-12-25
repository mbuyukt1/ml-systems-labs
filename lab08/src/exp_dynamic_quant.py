import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.model import OversizedCNN, StudentCNN
from src.train import (
    evaluate,
    get_dataloaders,
    get_device,
    get_file_size_mb,
    measure_latency_ms_per_sample,
    set_seed,
)


def train_and_save_baseline(
    model: nn.Module,
    ckpt_path: Path,
    train_loader,
    val_loader,
    test_loader,
    cfg: dict,
    device: torch.device,
) -> dict:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    epochs = int(cfg["epochs"])
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / total, 6),
            "train_acc": round(correct / total, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
        })

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "val_acc": history[-1]["val_acc"],
            "test_acc": round(test_acc, 6),
            "history": history,
        },
        ckpt_path,
    )
    return {
        "val_acc": history[-1]["val_acc"],
        "test_acc": round(test_acc, 6),
        "test_loss": round(test_loss, 6),
    }


def select_quant_backend() -> str:
    supported = list(torch.backends.quantized.supported_engines)
    # Prefer fbgemm on x86/desktop CPU, qnnpack on ARM/mobile/Apple Silicon
    for preferred in ("fbgemm", "qnnpack", "x86"):
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return preferred
    chosen = supported[0] if supported else "none"
    if chosen != "none":
        torch.backends.quantized.engine = chosen
    return chosen


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cpu")  # Quantized kernels run on CPU

    out_dir = Path(cfg["runs_dir"]) / "step2_dynamic_quant"
    ckpt_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=cfg["data_dir"],
        batch_size=int(cfg["batch_size"]),
        val_batch_size=int(cfg["val_batch_size"]),
        num_workers=int(cfg["num_workers"]),
        seed=seed,
    )

    criterion = nn.CrossEntropyLoss()
    base_ckpt_path = ckpt_dir / "oversized_baseline.pt"

    set_seed(seed)
    fp32_model = OversizedCNN(num_classes=10).to(device)
    if base_ckpt_path.exists():
        ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
        fp32_model.load_state_dict(ckpt["model_state_dict"])
    else:
        train_and_save_baseline(
            fp32_model, base_ckpt_path, train_loader, val_loader, test_loader, cfg, device
        )

    # Also ensure student baseline exists for later steps
    student_ckpt_path = ckpt_dir / "student_baseline.pt"
    if not student_ckpt_path.exists():
        set_seed(seed)
        stu_model = StudentCNN(num_classes=10).to(device)
        train_and_save_baseline(
            stu_model, student_ckpt_path, train_loader, val_loader, test_loader, cfg, device
        )

    fp32_model.eval()
    fp32_val_loss, fp32_val_acc = evaluate(fp32_model, val_loader, criterion, device)
    fp32_test_loss, fp32_test_acc = evaluate(fp32_model, test_loader, criterion, device)
    fp32_lat_bs1 = measure_latency_ms_per_sample(fp32_model, device, batch_size=1)
    fp32_lat_bs128 = measure_latency_ms_per_sample(fp32_model, device, batch_size=128)
    fp32_size_mb = get_file_size_mb(base_ckpt_path)

    backend = select_quant_backend()

    # Dynamic quantization targets Linear layers in PyTorch eager mode
    dyn_model = torch.quantization.quantize_dynamic(
        fp32_model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    dyn_model.eval()

    dyn_val_loss, dyn_val_acc = evaluate(dyn_model, val_loader, criterion, device)
    dyn_test_loss, dyn_test_acc = evaluate(dyn_model, test_loader, criterion, device)
    dyn_lat_bs1 = measure_latency_ms_per_sample(dyn_model, device, batch_size=1)
    dyn_lat_bs128 = measure_latency_ms_per_sample(dyn_model, device, batch_size=128)

    dyn_ckpt_path = ckpt_dir / "oversized_dynamic_int8.pt"
    torch.save(dyn_model.state_dict(), dyn_ckpt_path)
    dyn_size_mb = get_file_size_mb(dyn_ckpt_path)

    rows = [
        {
            "variant": "fp32_baseline",
            "backend": "fp32",
            "dtype": "torch.float32",
            "val_acc": round(fp32_val_acc, 6),
            "test_acc": round(fp32_test_acc, 6),
            "test_loss": round(fp32_test_loss, 6),
            "size_mb": fp32_size_mb,
            "lat_bs1_ms": fp32_lat_bs1["ms_per_sample"],
            "lat_bs128_ms": fp32_lat_bs128["ms_per_sample"],
            "throughput_bs128": fp32_lat_bs128["samples_per_sec"],
        },
        {
            "variant": "dynamic_quant_int8",
            "backend": backend,
            "dtype": "torch.qint8",
            "val_acc": round(dyn_val_acc, 6),
            "test_acc": round(dyn_test_acc, 6),
            "test_loss": round(dyn_test_loss, 6),
            "size_mb": dyn_size_mb,
            "lat_bs1_ms": dyn_lat_bs1["ms_per_sample"],
            "lat_bs128_ms": dyn_lat_bs128["ms_per_sample"],
            "throughput_bs128": dyn_lat_bs128["samples_per_sec"],
        },
    ]

    (out_dir / "dynamic_quant_results.json").write_text(
        json.dumps(
            {
                "selected_backend": backend,
                "supported_engines": list(torch.backends.quantized.supported_engines),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (out_dir / "dynamic_quant_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"[{r['variant']:18s}] backend={r['backend']:7s} | "
            f"Test Acc: {r['test_acc']:.4f} | Size: {r['size_mb']:.4f} MB | "
            f"BS1: {r['lat_bs1_ms']:.5f} ms | BS128: {r['lat_bs128_ms']:.5f} ms"
        )
    print(f"[SAVED] {out_dir / 'dynamic_quant_results.csv'} & dynamic_quant_results.json")


if __name__ == "__main__":
    main()