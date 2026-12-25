import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import yaml

from src.model import OversizedCNN
from src.train import get_dataloaders, get_file_size_mb, measure_latency_ms_per_sample, set_seed


def measure_ort_latency(
    session: ort.InferenceSession,
    input_name: str,
    batch_size: int = 1,
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    dummy_np = np.random.randn(batch_size, 1, 28, 28).astype(np.float32)

    for _ in range(warmup_runs):
        _ = session.run(None, {input_name: dummy_np})

    start = time.perf_counter()
    for _ in range(timed_runs):
        _ = session.run(None, {input_name: dummy_np})
    elapsed = time.perf_counter() - start

    total_samples = timed_runs * batch_size
    return {
        "batch_size": batch_size,
        "ms_per_batch": round((elapsed / timed_runs) * 1000.0, 4),
        "ms_per_sample": round((elapsed / total_samples) * 1000.0, 5),
        "samples_per_sec": round(total_samples / elapsed, 2),
    }


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cpu")

    ckpt_path = Path(cfg["checkpoints_dir"]) / "oversized_baseline.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing {ckpt_path}. Run `python -u -m src.exp_dynamic_quant` first."
        )

    out_dir = Path(cfg["runs_dir"]) / "step4_onnx"
    onnx_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    _, _, test_loader = get_dataloaders(
        data_dir=cfg["data_dir"],
        batch_size=int(cfg["batch_size"]),
        val_batch_size=int(cfg["val_batch_size"]),
        num_workers=int(cfg["num_workers"]),
        seed=seed,
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = OversizedCNN(num_classes=10).to(device)
    model.load_state_dict(copy.deepcopy(ckpt["model_state_dict"]))
    model.eval()

    onnx_path = onnx_dir / "oversized_baseline.onnx"
    sample_input = torch.randn(1, 1, 28, 28, device=device)

    torch.onnx.export(
        model,
        sample_input,
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    onnx_size_mb = get_file_size_mb(onnx_path)
    pt_size_mb = get_file_size_mb(ckpt_path)

    sess_options = ort.SessionOptions()
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    # Numerical agreement check across test batches (tolerance 1e-4)
    max_abs_diffs: list[float] = []
    ort_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in test_loader:
            pt_out = model(images.to(device)).cpu().numpy()
            ort_out = session.run(None, {input_name: images.numpy()})[0]

            diff = float(np.max(np.abs(pt_out - ort_out)))
            max_abs_diffs.append(diff)

            preds = ort_out.argmax(axis=1)
            ort_correct += int((preds == labels.numpy()).sum())
            total_samples += int(labels.size(0))

    max_abs_diff = max(max_abs_diffs) if max_abs_diffs else 0.0
    within_1e4 = bool(max_abs_diff < 1e-4)
    ort_test_acc = round(ort_correct / total_samples, 6)

    pt_lat_bs1 = measure_latency_ms_per_sample(model, device, batch_size=1)
    pt_lat_bs128 = measure_latency_ms_per_sample(model, device, batch_size=128)
    ort_lat_bs1 = measure_ort_latency(session, input_name, batch_size=1)
    ort_lat_bs128 = measure_ort_latency(session, input_name, batch_size=128)

    summary = {
        "onnx_path": str(onnx_path),
        "providers": session.get_providers(),
        "pt_checkpoint_mb": pt_size_mb,
        "onnx_model_mb": onnx_size_mb,
        "max_abs_diff_vs_pytorch": max_abs_diff,
        "within_1e_4_tolerance": within_1e4,
        "ort_test_acc": ort_test_acc,
        "pytorch_latency_bs1": pt_lat_bs1,
        "pytorch_latency_bs128": pt_lat_bs128,
        "onnxruntime_latency_bs1": ort_lat_bs1,
        "onnxruntime_latency_bs128": ort_lat_bs128,
    }

    (out_dir / "onnx_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    csv_row = {
        "pt_checkpoint_mb": pt_size_mb,
        "onnx_model_mb": onnx_size_mb,
        "max_abs_diff": f"{max_abs_diff:.8e}",
        "within_1e_4": within_1e4,
        "ort_test_acc": ort_test_acc,
        "pt_bs1_ms": pt_lat_bs1["ms_per_sample"],
        "ort_bs1_ms": ort_lat_bs1["ms_per_sample"],
        "pt_bs128_ms": pt_lat_bs128["ms_per_sample"],
        "ort_bs128_ms": ort_lat_bs128["ms_per_sample"],
    }
    with (out_dir / "onnx_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_row.keys()))
        writer.writeheader()
        writer.writerow(csv_row)

    print(
        f"[ONNX] Max Abs Diff: {max_abs_diff:.6e} (< 1e-4: {within_1e4}) | "
        f"ORT Test Acc: {ort_test_acc:.4f} | ONNX Size: {onnx_size_mb:.4f} MB"
    )
    print(
        f"[LATENCY] BS=1 -> PyTorch: {pt_lat_bs1['ms_per_sample']:.5f} ms | "
        f"ORT: {ort_lat_bs1['ms_per_sample']:.5f} ms | "
        f"BS=128 -> PyTorch: {pt_lat_bs128['ms_per_sample']:.5f} ms | "
        f"ORT: {ort_lat_bs128['ms_per_sample']:.5f} ms"
    )
    print(f"[SAVED] {out_dir / 'onnx_results.csv'} & onnx_results.json")


if __name__ == "__main__":
    main()