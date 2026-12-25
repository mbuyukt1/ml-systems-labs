import csv
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.exp_latency_percentiles import set_seed


def bench_matmul(n: int, warmup: int = 5, reps: int = 25) -> tuple[float, float]:
    a = torch.randn(n, n, dtype=torch.float32)
    b = torch.randn(n, n, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = a @ b

    times_s: list[float] = []
    with torch.inference_mode():
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = a @ b
            times_s.append(time.perf_counter() - t0)

    median_t = float(np.median(times_s))
    flops = 2.0 * (float(n) ** 3)
    achieved_flops_per_s = flops / median_t if median_t > 0 else 0.0
    # Arithmetic intensity for n x n matmul: 2*n^3 FLOPs over ~3*4*n^2 bytes read/written
    bytes_moved = 3.0 * 4.0 * (float(n) ** 2)
    arith_intensity = flops / bytes_moved
    return median_t, achieved_flops_per_s, arith_intensity


def bench_elemwise_add(num_elements: int, warmup: int = 10, reps: int = 50) -> tuple[float, float, float]:
    a = torch.randn(num_elements, dtype=torch.float32)
    b = torch.randn(num_elements, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = a + b

    times_s: list[float] = []
    with torch.inference_mode():
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = a + b
            times_s.append(time.perf_counter() - t0)

    median_t = float(np.median(times_s))
    # Formula from Lab 9 manual: 3 * 4 * N / time (2 reads + 1 write of 4-byte float32)
    bytes_moved = 3.0 * 4.0 * float(num_elements)
    achieved_bw_bps = bytes_moved / median_t if median_t > 0 else 0.0
    achieved_gflops_per_s = (float(num_elements) / median_t) / 1e9 if median_t > 0 else 0.0
    return median_t, achieved_bw_bps, achieved_gflops_per_s


def main() -> None:
    cfg = yaml.safe_load(Path("configs/bench.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)

    out_dir = Path(cfg["runs_dir"]) / "step5_roofline"
    out_dir.mkdir(parents=True, exist_ok=True)

    matmul_sizes = [int(n) for n in cfg["matmul_sizes"]]
    elemwise_n = int(cfg["elemwise_n"])

    matmul_rows: list[dict] = []
    for n in matmul_sizes:
        med_t, flops_s, ai = bench_matmul(n)
        gflops_s = flops_s / 1e9
        row = {
            "n": n,
            "median_time_ms": round(med_t * 1000.0, 5),
            "flops_per_sec": f"{flops_s:.4e}",
            "gflops_per_sec": round(gflops_s, 3),
            "arithmetic_intensity_flops_per_byte": round(ai, 3),
            "classification": "compute-bound" if n >= 512 else "transition / cache-to-compute",
        }
        matmul_rows.append(row)
        print(
            f"[MatMul {n:4d}x{n:4d}] Time: {med_t*1000.0:8.4f} ms | "
            f"Achieved: {gflops_s:7.2f} GFLOP/s | AI: {ai:6.1f} FLOP/B | {row['classification']}"
        )

    add_t, bw_bps, add_gflops = bench_elemwise_add(elemwise_n)
    bw_gbps = bw_bps / 1e9
    add_row = {
        "num_elements": elemwise_n,
        "tensor_bytes_per_array": elemwise_n * 4,
        "median_time_ms": round(add_t * 1000.0, 5),
        "bytes_per_sec": f"{bw_bps:.4e}",
        "gb_per_sec": round(bw_gbps, 3),
        "achieved_gflops_per_sec": round(add_gflops, 4),
        "arithmetic_intensity_flops_per_byte": round(1.0 / 12.0, 5),
        "classification": "memory-bound",
    }
    print(
        f"[Elemwise Add N={elemwise_n}] Time: {add_t*1000.0:8.4f} ms | "
        f"Bandwidth: {bw_gbps:6.2f} GB/s | AI: {1.0/12.0:.3f} FLOP/B | memory-bound"
    )

    # Plot MatMul GFLOP/s across matrix sizes
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ns = [r["n"] for r in matmul_rows]
    gflops_vals = [r["gflops_per_sec"] for r in matmul_rows]
    ax.plot(ns, gflops_vals, marker="o", linewidth=2)
    ax.set_title("Achieved MatMul Throughput (2*n^3 / time) vs. Matrix Size n")
    ax.set_xlabel("Matrix Dimension n (n x n)")
    ax.set_ylabel("Achieved GFLOP/s")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "roofline_matmul_gflops.png", dpi=180)
    plt.close(fig)

    payload = {
        "system_info": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "torch_num_threads": torch.get_num_threads(),
        },
        "published_cpu_peak_note": (
            "Fill in exact vendor-published theoretical peak GFLOP/s and peak memory bandwidth (GB/s) "
            "for your specific CPU model to compare achieved vs. published peak directly."
        ),
        "matmul_results": matmul_rows,
        "elementwise_add_result": add_row,
    }
    (out_dir / "roofline_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (out_dir / "roofline_matmul.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matmul_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matmul_rows)

    with (out_dir / "roofline_elemwise_add.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(add_row.keys()))
        writer.writeheader()
        writer.writerow(add_row)

    print(f"[SAVED] {out_dir / 'roofline_results.json'}, CSVs & roofline_matmul_gflops.png")


if __name__ == "__main__":
    main()