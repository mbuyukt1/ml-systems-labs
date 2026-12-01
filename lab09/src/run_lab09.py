import os
import time
import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt

from model_and_data import (
    SEED,
    set_seed,
    get_system_specs,
    FashionMNISTCNN,
    train_fashion_cnn,
)

os.makedirs("outputs", exist_ok=True)

def benchmark_inference_latencies(
    infer_fn,
    warmup: int = 10,
    repetitions: int = 100,
    capture_cold_start: bool = False
) -> dict:
    cold_ms = []
    for _ in range(warmup):
        t0 = time.perf_counter()
        infer_fn()
        t1 = time.perf_counter()
        if capture_cold_start:
            cold_ms.append((t1 - t0) * 1000.0)

    steady_ms = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        infer_fn()
        t1 = time.perf_counter()
        steady_ms.append((t1 - t0) * 1000.0)

    arr = np.array(steady_ms)
    res = {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
        "steady_runs_ms": [round(float(v), 4) for v in steady_ms],
    }
    if capture_cold_start:
        res["cold_start_runs_ms"] = [round(float(v), 4) for v in cold_ms]
        res["first_run_ms"] = round(float(cold_ms[0]), 4)
        res["cold_to_p50_ratio"] = round(float(cold_ms[0] / max(res["p50_ms"], 1e-9)), 2)
    return res

def run_task2_single_sample(model: torch.nn.Module):
    print("\n=== Task 2: Single-Sample Latency (Warmup=10, Reps=100, Seed=42) ===")
    set_seed(SEED)
    # Create fresh model instance to capture true first-inference cold-start behavior
    fresh_model = FashionMNISTCNN()
    fresh_model.load_state_dict(model.state_dict())
    fresh_model.eval()
    x1 = torch.randn(1, 1, 28, 28)

    with torch.no_grad():
        stats = benchmark_inference_latencies(
            lambda: fresh_model(x1),
            warmup=10,
            repetitions=100,
            capture_cold_start=True
        )

    print(f"  First Cold-Start Run: {stats['first_run_ms']:.4f} ms ({stats['cold_to_p50_ratio']}x p50)")
    print(f"  Steady-State p50: {stats['p50_ms']:.4f} ms | p95: {stats['p95_ms']:.4f} ms | p99: {stats['p99_ms']:.4f} ms")

    # Plot histogram (steady-state distribution + cold-start run 1 callout)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(stats["steady_runs_ms"], bins=20, color="#1E3A8A", alpha=0.85, edgecolor="white", label="Steady-State (100 runs)")
    ax.axvline(stats["p50_ms"], color="#10B981", linestyle="--", linewidth=2, label=f"p50 = {stats['p50_ms']:.3f} ms")
    ax.axvline(stats["p95_ms"], color="#F59E0B", linestyle="--", linewidth=2, label=f"p95 = {stats['p95_ms']:.3f} ms")
    ax.axvline(stats["p99_ms"], color="#EF4444", linestyle="--", linewidth=2, label=f"p99 = {stats['p99_ms']:.3f} ms")
    ax.set_title(f"Single-Sample CPU Latency Histogram (Cold-Start Run 1 = {stats['first_run_ms']:.3f} ms)")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/task2_latency_histogram.png", dpi=200)
    plt.close()
    return stats

def run_task3_batch_throughput(model: torch.nn.Module):
    print("\n=== Task 3: Throughput vs. Batch Size [1..128] ===")
    model.eval()
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    results = []

    with torch.no_grad():
        for bs in batch_sizes:
            xb = torch.randn(bs, 1, 28, 28)
            lat = benchmark_inference_latencies(lambda: model(xb), warmup=10, repetitions=100)
            throughput_sps = round(bs / (lat["p50_ms"] / 1000.0), 2)
            results.append({
                "batch_size": bs,
                "p50_ms": lat["p50_ms"],
                "p95_ms": lat["p95_ms"],
                "throughput_samples_per_sec": throughput_sps
            })
            print(f"  Batch {bs:>3}: p50 = {lat['p50_ms']:>7.4f} ms | Throughput = {throughput_sps:>10.2f} samples/s")

    # Identify saturation point (<5% relative gain over previous batch size)
    saturation_bs = batch_sizes[-1]
    for i in range(1, len(results)):
        prev_tp = results[i - 1]["throughput_samples_per_sec"]
        curr_tp = results[i]["throughput_samples_per_sec"]
        rel_gain = (curr_tp - prev_tp) / max(prev_tp, 1e-9)
        if rel_gain < 0.05:
            saturation_bs = results[i - 1]["batch_size"]
            break

    fig, ax = plt.subplots(figsize=(8, 4.5))
    tps = [r["throughput_samples_per_sec"] for r in results]
    ax.plot(batch_sizes, tps, marker="o", linewidth=2, color="#1E3A8A")
    ax.axvline(saturation_bs, color="#DC2626", linestyle="--", label=f"Saturation knee ≈ Batch {saturation_bs}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_title("CPU Inference Throughput vs. Batch Size (Fashion-MNIST CNN)")
    ax.set_xlabel("Batch Size (log2 scale)")
    ax.set_ylabel("Throughput (samples / sec)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/task3_batch_throughput.png", dpi=200)
    plt.close()

    return {"saturation_batch_size": saturation_bs, "scaling": results}

def run_task4_thread_scaling(model: torch.nn.Module):
    print("\n=== Task 4: CPU Thread Scaling [1, 2, 4, 8, max] ===")
    model.eval()
    max_threads = os.cpu_count() or 4
    thread_counts = sorted(list(set([t for t in [1, 2, 4, 8, max_threads] if t <= max_threads])))
    xb = torch.randn(32, 1, 28, 28)  # Batch 32 highlights parallel thread scaling clearly
    orig_threads = torch.get_num_threads()

    results = []
    with torch.no_grad():
        for t in thread_counts:
            torch.set_num_threads(t)
            lat = benchmark_inference_latencies(lambda: model(xb), warmup=10, repetitions=100)
            results.append({"threads": t, "p50_ms": lat["p50_ms"], "p95_ms": lat["p95_ms"]})

    torch.set_num_threads(orig_threads)
    t1_ms = results[0]["p50_ms"]
    for r in results:
        r["measured_speedup"] = round(t1_ms / max(r["p50_ms"], 1e-9), 3)
        r["ideal_linear_speedup"] = float(r["threads"])
        print(f"  Threads {r['threads']:>2}: p50 = {r['p50_ms']:>7.4f} ms | "
              f"Measured Speedup = {r['measured_speedup']:>5.2f}x (Ideal = {r['ideal_linear_speedup']:.1f}x)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [r["threads"] for r in results]
    measured = [r["measured_speedup"] for r in results]
    ideal = [r["ideal_linear_speedup"] for r in results]
    ax.plot(xs, ideal, linestyle="--", color="#6B7280", marker="s", label="Ideal Linear Speedup (y = x)")
    ax.plot(xs, measured, linewidth=2, color="#047857", marker="o", label="Measured Speedup (Batch=32)")
    ax.set_title("CPU Thread Scaling: Measured vs. Ideal Linear Speedup")
    ax.set_xlabel("Number of CPU Threads")
    ax.set_ylabel("Speedup Ratio (T1 / Tn)")
    ax.set_xticks(xs)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/task4_thread_scaling.png", dpi=200)
    plt.close()

    return {"max_logical_cores": max_threads, "thread_results": results}

def run_task5_roofline():
    print("\n=== Task 5: Roofline-Style Experiment (GEMM vs. Element-Wise Add) ===")
    sizes = [128, 256, 512, 1024, 2048]
    gemm_results = []
    add_results = []

    for n in sizes:
        A = torch.randn(n, n, dtype=torch.float32)
        B = torch.randn(n, n, dtype=torch.float32)

        # Warmup
        for _ in range(10):
            _ = torch.matmul(A, B)
        times_s = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = torch.matmul(A, B)
            t1 = time.perf_counter()
            times_s.append(t1 - t0)
        med_s = float(np.median(times_s))
        flops = 2.0 * (n ** 3)
        gflops = (flops / med_s) / 1e9
        # Operational intensity for FP32 GEMM: 2*N^3 FLOPs / (3 * 4 * N^2 bytes) = N / 6 FLOP/byte
        oi_gemm = round(n / 6.0, 2)
        gemm_results.append({
            "matrix_n": n,
            "median_ms": round(med_s * 1000.0, 4),
            "achieved_gflops": round(gflops, 3),
            "operational_intensity_flop_per_byte": oi_gemm,
            "classification": "Compute-bound (at large N >= 512)" if n >= 512 else "Cache/Launch-bound (small N)"
        })

        # Element-wise add: N_elem = n*n; 2 reads + 1 write = 3 * 4 bytes * N_elem
        N_elem = n * n
        for _ in range(10):
            _ = A + B
        add_times_s = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = A + B
            t1 = time.perf_counter()
            add_times_s.append(t1 - t0)
        med_add_s = float(np.median(add_times_s))
        bytes_moved = 3.0 * 4.0 * N_elem
        bw_gbps = (bytes_moved / med_add_s) / 1e9
        # Operational intensity for FP32 vector add: N_elem FLOPs / (12 * N_elem bytes) = 0.0833 FLOP/byte
        add_results.append({
            "matrix_n": n,
            "num_elements": N_elem,
            "median_ms": round(med_add_s * 1000.0, 5),
            "achieved_bandwidth_gb_per_sec": round(bw_gbps, 3),
            "operational_intensity_flop_per_byte": round(1.0 / 12.0, 4),
            "classification": "Memory-bound"
        })

    peak_gflops = max(r["achieved_gflops"] for r in gemm_results)
    peak_bw = max(r["achieved_bandwidth_gb_per_sec"] for r in add_results)
    ridge_point = round(peak_gflops / max(peak_bw, 1e-9), 2)

    print(f"  Peak Achieved GEMM Compute: {peak_gflops:.2f} GFLOP/s (Compute-Bound)")
    print(f"  Peak Achieved Add Bandwidth: {peak_bw:.2f} GB/s (Memory-Bound)")
    print(f"  Empirical Ridge Point: {ridge_point} FLOP/byte")

    # Plot Roofline diagram
    fig, ax = plt.subplots(figsize=(8.5, 5))
    oi_grid = np.logspace(-1.5, 3, 200)
    roof = np.minimum(peak_gflops, peak_bw * oi_grid)
    ax.loglog(oi_grid, roof, color="#111827", linewidth=2.5, label=f"Empirical Roofline (Peak={peak_gflops:.1f} GF/s, BW={peak_bw:.1f} GB/s)")

    ax.scatter(
        [r["operational_intensity_flop_per_byte"] for r in gemm_results],
        [r["achieved_gflops"] for r in gemm_results],
        color="#1E3A8A", s=80, zorder=4, label="GEMM (Compute-Bound)"
    )
    for r in gemm_results:
        ax.annotate(f"GEMM {r['matrix_n']}", (r["operational_intensity_flop_per_byte"], r["achieved_gflops"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)

    add_gflops = [(r["num_elements"] / (r["median_ms"] / 1000.0)) / 1e9 for r in add_results]
    ax.scatter(
        [r["operational_intensity_flop_per_byte"] for r in add_results],
        add_gflops,
        color="#DC2626", s=80, marker="^", zorder=4, label="Element-wise Add (Memory-Bound)"
    )

    ax.axvline(ridge_point, color="#6B7280", linestyle=":", label=f"Ridge Point ({ridge_point} FLOP/B)")
    ax.set_title("Roofline Model: GEMM (Compute-Bound) vs. Element-wise Add (Memory-Bound)")
    ax.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax.set_ylabel("Attainable Performance (GFLOP / sec)")
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("outputs/task5_roofline.png", dpi=200)
    plt.close()

    return {
        "empirical_peak_gflops": peak_gflops,
        "empirical_peak_bandwidth_gbps": peak_bw,
        "empirical_ridge_point_flop_per_byte": ridge_point,
        "gemm_experiments": gemm_results,
        "elementwise_add_experiments": add_results,
    }

def run_task6_codecarbon(train_loader, test_loader):
    print("\n=== Task 6: Energy & Carbon Estimation with CodeCarbon ===")
    try:
        from codecarbon import EmissionsTracker
        has_cc = True
    except ImportError:
        has_cc = False

    set_seed(SEED)
    model = FashionMNISTCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    if has_cc:
        train_tracker = EmissionsTracker(project_name="fashion_mnist_train", output_dir="outputs", log_level="error", save_to_file=False)
        train_tracker.start()
        t0 = time.perf_counter()
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        train_sec = time.perf_counter() - t0
        train_co2_kg = float(train_tracker.stop() or 0.0)
        train_kwh = float(getattr(train_tracker, "_total_energy", None).kWh if getattr(train_tracker, "_total_energy", None) else 0.0)

        infer_tracker = EmissionsTracker(project_name="fashion_mnist_inference", output_dir="outputs", log_level="error", save_to_file=False)
        infer_tracker.start()
        t0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            for x, _ in test_loader:
                _ = model(x)
        infer_sec = time.perf_counter() - t0
        infer_co2_kg = float(infer_tracker.stop() or 0.0)
        infer_kwh = float(getattr(infer_tracker, "_total_energy", None).kWh if getattr(infer_tracker, "_total_energy", None) else 0.0)
    else:
        train_sec, train_kwh, train_co2_kg = 0.0, 0.0, 0.0
        infer_sec, infer_kwh, infer_co2_kg = 0.0, 0.0, 0.0

    print(f"  1 Training Epoch: {train_sec:.2f} s | Energy: {train_kwh:.6f} kWh | Carbon: {train_co2_kg * 1000:.4f} gCO2eq")
    print(f"  1 Test Inference Pass (10k samples): {infer_sec:.2f} s | Energy: {infer_kwh:.6f} kWh | Carbon: {infer_co2_kg * 1000:.4f} gCO2eq")

    return {
        "codecarbon_available": has_cc,
        "one_epoch_training": {
            "duration_sec": round(train_sec, 4),
            "energy_kwh": round(train_kwh, 8),
            "emissions_gco2eq": round(train_co2_kg * 1000.0, 6),
        },
        "one_full_test_inference_10k": {
            "duration_sec": round(infer_sec, 4),
            "energy_kwh": round(infer_kwh, 8),
            "emissions_gco2eq": round(infer_co2_kg * 1000.0, 6),
        },
        "estimation_limitations": [
            "Software TDP modeling: On laptops/CPUs without direct hardware RAPL privileges, CodeCarbon estimates CPU/RAM power from Thermal Design Power (TDP) and utilization rather than wall-plug meter readings.",
            "Grid carbon intensity averages: CO2eq relies on regional/national annual average grid emission factors rather than real-time marginal power generation mix.",
            "Excluded lifecycle scope: Embodied carbon of hardware manufacturing, cooling overhead (PUE), and background OS power draw are excluded."
        ]
    }

def run_task7_pytorch_vs_onnx(model: torch.nn.Module):
    print("\n=== Task 7: PyTorch vs. ONNX Runtime Under Identical Protocol ===")
    set_seed(SEED)
    model.eval()
    x1 = torch.randn(1, 1, 28, 28)
    onnx_path = "outputs/fashion_mnist_cnn.onnx"

    torch.onnx.export(
        model,
        x1,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    onnx.checker.check_model(onnx.load(onnx_path))

    # Match thread configuration between PyTorch and ONNX Runtime
    threads = torch.get_num_threads()
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = threads
    sess_opts.inter_op_num_threads = 1
    ort_session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    x1_np = x1.numpy()

    with torch.no_grad():
        pt_out = model(x1).numpy()
    ort_out = ort_session.run(None, {"input": x1_np})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Repeat full 100-rep protocol 5 independent blocks to measure run-to-run variation
    pt_block_p50s = []
    ort_block_p50s = []
    pt_last, ort_last = None, None
    with torch.no_grad():
        for _ in range(5):
            pt_last = benchmark_inference_latencies(lambda: model(x1), warmup=10, repetitions=100)
            ort_last = benchmark_inference_latencies(lambda: ort_session.run(None, {"input": x1_np}), warmup=10, repetitions=100)
            pt_block_p50s.append(pt_last["p50_ms"])
            ort_block_p50s.append(ort_last["p50_ms"])

    pt_mean_p50 = float(np.mean(pt_block_p50s))
    pt_std_p50 = float(np.std(pt_block_p50s))
    ort_mean_p50 = float(np.mean(ort_block_p50s))
    ort_std_p50 = float(np.std(ort_block_p50s))

    diff_ms = abs(pt_mean_p50 - ort_mean_p50)
    combined_noise_ms = float(np.sqrt(pt_std_p50 ** 2 + ort_std_p50 ** 2))
    exceeds_variation = bool(diff_ms > 2.0 * max(combined_noise_ms, 1e-6))

    print(f"  Max Numerical Diff: {max_diff:.8f}")
    print(f"  PyTorch p50 (5 blocks): {pt_mean_p50:.4f} ± {pt_std_p50:.4f} ms")
    print(f"  ONNX RT p50 (5 blocks): {ort_mean_p50:.4f} ± {ort_std_p50:.4f} ms")
    print(f"  Mean Difference: {diff_ms:.4f} ms vs. Run-to-Run Noise (2σ): {2*combined_noise_ms:.4f} ms -> Exceeds variation: {exceeds_variation}")

    return {
        "max_numerical_diff": round(max_diff, 8),
        "pytorch_p50_mean_ms": round(pt_mean_p50, 4),
        "pytorch_p50_std_ms": round(pt_std_p50, 4),
        "pytorch_last_block": {k: pt_last[k] for k in ["p50_ms", "p95_ms", "p99_ms", "iqr_ms"]},
        "onnxruntime_p50_mean_ms": round(ort_mean_p50, 4),
        "onnxruntime_p50_std_ms": round(ort_std_p50, 4),
        "onnxruntime_last_block": {k: ort_last[k] for k in ["p50_ms", "p95_ms", "p99_ms", "iqr_ms"]},
        "abs_difference_ms": round(diff_ms, 4),
        "combined_run_to_run_std_ms": round(combined_noise_ms, 4),
        "exceeds_run_to_run_variation": exceeds_variation,
    }

def main():
    specs = get_system_specs()
    print("=== System & Protocol Environment ===")
    print(json.dumps(specs, indent=2))

    print("\n=== Training Compact Fashion-MNIST CNN (3 Epochs, Seed=42) ===")
    model, train_loader, test_loader, test_acc, norm_stats = train_fashion_cnn(epochs=3)
    print(f"  Fashion-MNIST Test Accuracy: {test_acc:.2f}% | Norm Stats: {norm_stats}")

    t2 = run_task2_single_sample(model)
    t3 = run_task3_batch_throughput(model)
    t4 = run_task4_thread_scaling(model)
    t5 = run_task5_roofline()
    t6 = run_task6_codecarbon(train_loader, test_loader)
    t7 = run_task7_pytorch_vs_onnx(model)

    full_report = {
        "system_specs": specs,
        "model_test_accuracy_pct": test_acc,
        "normalization_stats": norm_stats,
        "task2_single_sample_latency": {k: v for k, v in t2.items() if k != "steady_runs_ms"},
        "task3_batch_throughput": t3,
        "task4_thread_scaling": t4,
        "task5_roofline": t5,
        "task6_codecarbon": t6,
        "task7_pytorch_vs_onnx": t7,
    }
    with open("outputs/lab09_full_results.json", "w") as f:
        json.dump(full_report, f, indent=2)

    print("\nAll Lab 09 outputs and plots saved to ./outputs/.")

if __name__ == "__main__":
    main()
