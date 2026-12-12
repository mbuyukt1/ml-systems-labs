import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from src.exp_latency_percentiles import get_loaders, quick_train_model, set_seed
from src.model import FashionCNN


def measure_pytorch_single_sample(
    model: torch.nn.Module, x: torch.Tensor, warmup: int, reps: int
) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)

    lats: list[float] = []
    with torch.inference_mode():
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(x)
            lats.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lats, dtype=np.float64)


def measure_ort_single_sample(
    session: ort.InferenceSession, input_name: str, x_np: np.ndarray, warmup: int, reps: int
) -> np.ndarray:
    for _ in range(warmup):
        _ = session.run(None, {input_name: x_np})

    lats: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: x_np})
        lats.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lats, dtype=np.float64)


def summarize_array(arr: np.ndarray) -> dict:
    mean_ms = float(np.mean(arr))
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 5),
        "p95_ms": round(float(np.percentile(arr, 95)), 5),
        "p99_ms": round(float(np.percentile(arr, 99)), 5),
        "mean_ms": round(mean_ms, 5),
        "std_ms": round(float(np.std(arr)), 5),
        "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 5),
        "throughput_samples_per_sec": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def main() -> None:
    cfg = yaml.safe_load(Path("configs/bench.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    warmup = int(cfg["warmup_runs"])
    reps = int(cfg["repetitions"])

    set_seed(seed)
    device = torch.device("cpu")

    out_dir = Path(cfg["runs_dir"]) / "step7_ort_comparison"
    ckpt_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, _, _ = get_loaders(cfg["data_dir"], seed=seed)
    model = FashionCNN(num_classes=10).to(device)
    ckpt_path = ckpt_dir / "fashion_cnn_fp32.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
    else:
        quick_train_model(model, train_loader, epochs=3)
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    model.eval()
    onnx_path = ckpt_dir / "fashion_cnn_fp32.onnx"
    dummy_x = torch.randn(1, 1, 28, 28, device=device)

    torch.onnx.export(
        model,
        dummy_x,
        str(onnx_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = torch.get_num_threads()
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    # Run 3 independent protocol blocks to quantify run-to-run variation
    blocks = 3
    pt_block_means: list[float] = []
    ort_block_means: list[float] = []
    pt_all: list[np.ndarray] = []
    ort_all: list[np.ndarray] = []

    for b in range(blocks):
        x_b = torch.randn(1, 1, 28, 28, device=device)
        x_b_np = x_b.numpy()

        pt_arr = measure_pytorch_single_sample(model, x_b, warmup=warmup, reps=reps)
        ort_arr = measure_ort_single_sample(session, input_name, x_b_np, warmup=warmup, reps=reps)

        pt_all.append(pt_arr)
        ort_all.append(ort_arr)
        pt_block_means.append(float(np.mean(pt_arr)))
        ort_block_means.append(float(np.mean(ort_arr)))

    pt_combined = np.concatenate(pt_all)
    ort_combined = np.concatenate(ort_all)

    pt_summary = summarize_array(pt_combined)
    ort_summary = summarize_array(ort_combined)

    diff_mean_ms = abs(pt_summary["mean_ms"] - ort_summary["mean_ms"])
    diff_p50_ms = abs(pt_summary["p50_ms"] - ort_summary["p50_ms"])

    # Combined run-to-run variation: standard deviation across block means and within-runtime std
    pt_run_to_run_std = float(np.std(pt_block_means))
    ort_run_to_run_std = float(np.std(ort_block_means))
    combined_run_to_run_variation_ms = float(
        np.sqrt(pt_run_to_run_std ** 2 + ort_run_to_run_std ** 2 + (pt_summary["std_ms"] / np.sqrt(len(pt_combined))) ** 2 + (ort_summary["std_ms"] / np.sqrt(len(ort_combined))) ** 2)
    )
    raw_spread_ref_ms = max(pt_summary["std_ms"], ort_summary["std_ms"])
    exceeds_variation = bool(diff_mean_ms > raw_spread_ref_ms)

    report = {
        "protocol": {
            "seed": seed,
            "warmup_runs": warmup,
            "repetitions_per_block": reps,
            "blocks": blocks,
            "batch_size": 1,
        },
        "pytorch_cpu": {
            **pt_summary,
            "block_means_ms": [round(v, 5) for v in pt_block_means],
            "run_to_run_block_std_ms": round(pt_run_to_run_std, 5),
        },
        "onnx_runtime_cpu": {
            **ort_summary,
            "block_means_ms": [round(v, 5) for v in ort_block_means],
            "run_to_run_block_std_ms": round(ort_run_to_run_std, 5),
        },
        "comparison": {
            "abs_diff_mean_ms": round(diff_mean_ms, 5),
            "abs_diff_p50_ms": round(diff_p50_ms, 5),
            "max_single_runtime_std_ms": round(raw_spread_ref_ms, 5),
            "combined_uncertainty_ms": round(combined_run_to_run_variation_ms, 5),
            "exceeds_run_to_run_variation": exceeds_variation,
        },
    }

    (out_dir / "pytorch_vs_onnxruntime.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    csv_rows = [
        {"runtime": "pytorch_cpu", **pt_summary, "run_to_run_block_std_ms": round(pt_run_to_run_std, 5)},
        {"runtime": "onnx_runtime_cpu", **ort_summary, "run_to_run_block_std_ms": round(ort_run_to_run_std, 5)},
    ]
    with (out_dir / "pytorch_vs_onnxruntime.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(
        f"[PYTORCH CPU] p50={pt_summary['p50_ms']:.5f} ms | p95={pt_summary['p95_ms']:.5f} ms | "
        f"Mean={pt_summary['mean_ms']:.5f} ms | TP={pt_summary['throughput_samples_per_sec']:.2f} sps"
    )
    print(
        f"[ONNX RT CPU] p50={ort_summary['p50_ms']:.5f} ms | p95={ort_summary['p95_ms']:.5f} ms | "
        f"Mean={ort_summary['mean_ms']:.5f} ms | TP={ort_summary['throughput_samples_per_sec']:.2f} sps"
    )
    print(
        f"[DIFF] |Mean Diff|={diff_mean_ms:.5f} ms | |p50 Diff|={diff_p50_ms:.5f} ms | "
        f"Max Std={raw_spread_ref_ms:.5f} ms | Exceeds run-to-run variation: {exceeds_variation}"
    )
    print(f"[SAVED] {out_dir / 'pytorch_vs_onnxruntime.csv'} & pytorch_vs_onnxruntime.json")


if __name__ == "__main__":
    main()