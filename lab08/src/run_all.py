import os
import copy
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt

from utils import (
    SEED,
    set_seed,
    get_quantization_backend,
    get_environment_info,
    get_mnist_dataloaders,
    get_model_size_bytes,
    evaluate_accuracy,
    measure_cpu_latency_ms,
)
from models import CompactMNISTCNN
from task1_manual_quant import run_task1

os.makedirs("outputs", exist_ok=True)
os.makedirs("project_milestone/artifacts", exist_ok=True)

def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 4, lr: float = 1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        val_acc, _ = evaluate_accuracy(model, val_loader)
        print(f"  Epoch {epoch}/{epochs} | Val Accuracy: {val_acc:.2f}%")
    return model

def train_distilled_student(
    teacher: nn.Module,
    student: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 4,
    temperature: float = 3.0,
    alpha: float = 0.7
):
    teacher.eval()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    for epoch in range(1, epochs + 1):
        student.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            loss_soft = kl_loss(
                F.log_softmax(s_logits / temperature, dim=1),
                F.softmax(t_logits / temperature, dim=1)
            ) * (temperature ** 2)
            loss_hard = ce_loss(s_logits, y)
            loss = alpha * loss_soft + (1.0 - alpha) * loss_hard
            loss.backward()
            optimizer.step()
        val_acc, _ = evaluate_accuracy(student, val_loader)
        print(f"  [Distillation] Epoch {epoch}/{epochs} | Val Accuracy: {val_acc:.2f}%")
    return student

def apply_static_quantization(fp32_model: nn.Module, calib_loader: DataLoader, backend: str) -> nn.Module:
    q_model = copy.deepcopy(fp32_model).eval()
    q_model.fuse_model()
    q_model.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(q_model, inplace=True)
    with torch.no_grad():
        for x, _ in calib_loader:
            q_model(x)
    torch.ao.quantization.convert(q_model, inplace=True)
    return q_model

def export_and_verify_onnx(fp32_model: nn.Module, sample_input: torch.Tensor, onnx_path: str):
    fp32_model.eval()
    torch.onnx.export(
        fp32_model,
        sample_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        torch_out = fp32_model(sample_input).numpy()
    ort_out = ort_session.run(None, {"input": sample_input.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    matches_1e4 = bool(max_abs_diff < 1e-4)

    # Measure ONNX Runtime single-sample CPU latency
    import time
    for _ in range(50):
        _ = ort_session.run(None, {"input": sample_input.numpy()})
    latencies = []
    for _ in range(300):
        t0 = time.perf_counter()
        _ = ort_session.run(None, {"input": sample_input.numpy()})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    arr = np.array(latencies)

    return {
        "onnx_file": onnx_path,
        "onnx_size_bytes": os.path.getsize(onnx_path),
        "max_abs_diff": round(max_abs_diff, 8),
        "within_1e_4": matches_1e4,
        "ort_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "ort_p95_ms": round(float(np.percentile(arr, 95)), 4),
    }

def main():
    set_seed(SEED)
    backend = get_quantization_backend()
    env_info = get_environment_info()
    print("=== Environment & Backend ===")
    print(json.dumps(env_info, indent=2))

    train_loader, val_loader, test_loader, train_subset, _, data_stats = get_mnist_dataloaders()
    sample_input, _ = next(iter(test_loader))
    sample_input = sample_input[:1].cpu()

    # ---------------------------------------------------------
    # Baseline FP32 Training (Also used for Task 6 Milestone)
    # ---------------------------------------------------------
    print("\n=== Training Baseline FP32 Compact CNN ===")
    baseline = CompactMNISTCNN(c1=16, c2=32, fc_dim=64)
    baseline = train_model(baseline, train_loader, val_loader, epochs=4, lr=1e-3)
    base_acc, base_recall = evaluate_accuracy(baseline, test_loader)
    base_size = get_model_size_bytes(baseline)
    base_lat = measure_cpu_latency_ms(baseline, sample_input)

    # Save Task 6 Project Milestone artifacts
    confusion = [[0 for _ in range(10)] for _ in range(10)]
    baseline.eval()
    with torch.no_grad():
        for x, y in test_loader:
            pred = baseline(x).argmax(dim=1)
            for true_label, predicted_label in zip(y.tolist(), pred.tolist()):
                confusion[true_label][predicted_label] += 1
    torch.save(baseline.state_dict(), "project_milestone/artifacts/baseline_fp32.pt")
    milestone_metrics = {
        "project": "Individual Project Milestone - Recognizing Handwritten Digits (Lab 06)",
        "student": "Miray Büyüktepe (73681)",
        "data_pipeline": data_stats,
        "environment": env_info,
        "baseline_fp32": {
            "test_accuracy_pct": base_acc,
            "per_class_recall_pct": {str(i): base_recall[i] for i in range(10)},
            "serialized_size_bytes": base_size,
            "serialized_size_mb": round(base_size / (1024 * 1024), 4),
            "latency_p50_ms": base_lat["p50_ms"],
            "latency_p95_ms": base_lat["p95_ms"],
            "meets_5mb_constraint": base_size <= 5 * 1024 * 1024,
            "meets_50ms_constraint": base_lat["p95_ms"] <= 50.0,
            "confusion_matrix": confusion,
        }
    }
    with open("project_milestone/artifacts/metrics.json", "w") as f:
        json.dump(milestone_metrics, f, indent=2)

    # ---------------------------------------------------------
    # Task 1: Manual Quantization (8-bit, 4-bit, 2-bit; Per-Tensor vs Per-Channel)
    # ---------------------------------------------------------
    print("\n=== Task 1: Manual Quantization Analysis ===")
    task1_results = run_task1(baseline)
    with open("outputs/task1_manual_quant.json", "w") as f:
        json.dump(task1_results, f, indent=2)
    for exp in task1_results["experiments"]:
        print(f"  {exp['bits']}-bit | Per-Tensor MSE: {exp['per_tensor']['mse']:.8f} | "
              f"Per-Channel MSE: {exp['per_channel']['mse']:.8f} "
              f"(-{exp['mse_reduction_per_channel_pct']}%)")

    # ---------------------------------------------------------
    # Task 2: Post-Training Dynamic Quantization (Linear layers -> INT8)
    # ---------------------------------------------------------
    print(f"\n=== Task 2: Dynamic Quantization (Backend: {backend}) ===")
    dyn_model = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(baseline).eval(),
        {nn.Linear},
        dtype=torch.qint8
    )
    dyn_acc, dyn_recall = evaluate_accuracy(dyn_model, test_loader)
    dyn_size = get_model_size_bytes(dyn_model)
    dyn_lat = measure_cpu_latency_ms(dyn_model, sample_input)

    # ---------------------------------------------------------
    # Task 3: Post-Training Static Quantization (Calibrated on 500 random train images)
    # ---------------------------------------------------------
    print(f"\n=== Task 3: Static Quantization (500 Random Train Calibration Samples) ===")
    g = torch.Generator().manual_seed(SEED)
    calib_indices = torch.randperm(len(train_subset), generator=g)[:500].tolist()
    calib_loader = DataLoader(Subset(train_subset, calib_indices), batch_size=50, shuffle=False)

    stat_model = apply_static_quantization(baseline, calib_loader, backend)
    stat_acc, stat_recall = evaluate_accuracy(stat_model, test_loader)
    stat_size = get_model_size_bytes(stat_model)
    stat_lat = measure_cpu_latency_ms(stat_model, sample_input)

    # ---------------------------------------------------------
    # Task 4: ONNX Export & Numerical Verification (within 1e-4) + ONNX Runtime Latency
    # ---------------------------------------------------------
    print("\n=== Task 4: ONNX Export & Verification ===")
    onnx_results = export_and_verify_onnx(baseline, sample_input, "outputs/baseline_mnist.onnx")
    print(" ", onnx_results)

    # ---------------------------------------------------------
    # Task 5: Combined Compression Variants (Pruned, Distilled, Pruned+Quant, Distilled+Quant)
    # ---------------------------------------------------------
    print("\n=== Task 5: Pruning, Distillation & Combined Quantization Variants ===")
    # 5a. Pruned (40% unstructured L1 pruning made permanent)
    pruned_model = copy.deepcopy(baseline)
    for module in [pruned_model.conv1, pruned_model.conv2, pruned_model.fc1, pruned_model.fc2]:
        prune.l1_unstructured(module, name="weight", amount=0.40)
        prune.remove(module, "weight")
    # Fine-tune 2 epochs after pruning
    pruned_model = train_model(pruned_model, train_loader, val_loader, epochs=2, lr=5e-4)
    pruned_acc, _ = evaluate_accuracy(pruned_model, test_loader)
    pruned_size = get_model_size_bytes(pruned_model)
    pruned_lat = measure_cpu_latency_ms(pruned_model, sample_input)

    # 5b. Pruned + Static INT8 Quantized
    pruned_quant_model = apply_static_quantization(pruned_model, calib_loader, backend)
    pq_acc, _ = evaluate_accuracy(pruned_quant_model, test_loader)
    pq_size = get_model_size_bytes(pruned_quant_model)
    pq_lat = measure_cpu_latency_ms(pruned_quant_model, sample_input)

    # 5c. Distilled Compact Student (c1=8, c2=16, fc_dim=32)
    student_model = CompactMNISTCNN(c1=8, c2=16, fc_dim=32)
    student_model = train_distilled_student(baseline, student_model, train_loader, val_loader, epochs=4)
    dist_acc, _ = evaluate_accuracy(student_model, test_loader)
    dist_size = get_model_size_bytes(student_model)
    dist_lat = measure_cpu_latency_ms(student_model, sample_input)

    # 5d. Distilled + Static INT8 Quantized
    dist_quant_model = apply_static_quantization(student_model, calib_loader, backend)
    dq_acc, _ = evaluate_accuracy(dist_quant_model, test_loader)
    dq_size = get_model_size_bytes(dist_quant_model)
    dq_lat = measure_cpu_latency_ms(dist_quant_model, sample_input)

    variants = [
        {"variant": "Baseline (FP32)", "accuracy_pct": base_acc, "size_bytes": base_size, "size_kb": round(base_size / 1024, 2), "p50_ms": base_lat["p50_ms"], "p95_ms": base_lat["p95_ms"]},
        {"variant": "Pruned (40% L1)", "accuracy_pct": pruned_acc, "size_bytes": pruned_size, "size_kb": round(pruned_size / 1024, 2), "p50_ms": pruned_lat["p50_ms"], "p95_ms": pruned_lat["p95_ms"]},
        {"variant": "Distilled (Student)", "accuracy_pct": dist_acc, "size_bytes": dist_size, "size_kb": round(dist_size / 1024, 2), "p50_ms": dist_lat["p50_ms"], "p95_ms": dist_lat["p95_ms"]},
        {"variant": "Dynamic Quant (INT8)", "accuracy_pct": dyn_acc, "size_bytes": dyn_size, "size_kb": round(dyn_size / 1024, 2), "p50_ms": dyn_lat["p50_ms"], "p95_ms": dyn_lat["p95_ms"]},
        {"variant": "Static Quant (INT8)", "accuracy_pct": stat_acc, "size_bytes": stat_size, "size_kb": round(stat_size / 1024, 2), "p50_ms": stat_lat["p50_ms"], "p95_ms": stat_lat["p95_ms"]},
        {"variant": "Pruned + Static Quant", "accuracy_pct": pq_acc, "size_bytes": pq_size, "size_kb": round(pq_size / 1024, 2), "p50_ms": pq_lat["p50_ms"], "p95_ms": pq_lat["p95_ms"]},
        {"variant": "Distilled + Static Quant", "accuracy_pct": dq_acc, "size_bytes": dq_size, "size_kb": round(dq_size / 1024, 2), "p50_ms": dq_lat["p50_ms"], "p95_ms": dq_lat["p95_ms"]},
    ]

    full_report = {
        "environment": env_info,
        "dataset_hygiene": data_stats,
        "task1_manual_quantization": task1_results,
        "task2_dynamic_quant": {"backend": backend, "accuracy_pct": dyn_acc, "per_class_recall": dyn_recall, "size_bytes": dyn_size, **dyn_lat},
        "task3_static_quant": {"backend": backend, "calibration_samples": 500, "accuracy_pct": stat_acc, "per_class_recall": stat_recall, "size_bytes": stat_size, **stat_lat},
        "task4_onnx_export": onnx_results,
        "task5_variant_comparison": variants,
    }
    with open("outputs/lab08_full_results.json", "w") as f:
        json.dump(full_report, f, indent=2)

    # Generate Accuracy vs Latency and Size Plot (Task 5)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = [v["variant"] for v in variants]
    accs = [v["accuracy_pct"] for v in variants]
    p50s = [v["p50_ms"] for v in variants]
    sizes_kb = [v["size_kb"] for v in variants]

    axes[0].scatter(p50s, accs, s=90, color="#1E3A8A", zorder=3)
    for i, txt in enumerate(names):
        axes[0].annotate(txt, (p50s[i], accs[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[0].set_title("Test Accuracy vs. Single-Sample CPU Latency (p50)")
    axes[0].set_xlabel("Median CPU Latency p50 (ms)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].scatter(sizes_kb, accs, s=90, color="#047857", zorder=3)
    for i, txt in enumerate(names):
        axes[1].annotate(txt, (sizes_kb[i], accs[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[1].set_title("Test Accuracy vs. Serialized Model Size (KB)")
    axes[1].set_xlabel("Serialized Model Size (KB)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("outputs/accuracy_vs_latency_size.png", dpi=200)
    plt.close()

    print("\n=== Summary Table (Task 5) ===")
    print(f"{'Variant':<26} | {'Acc (%)':>8} | {'Size (KB)':>10} | {'p50 (ms)':>9} | {'p95 (ms)':>9}")
    print("-" * 74)
    for v in variants:
        print(f"{v['variant']:<26} | {v['accuracy_pct']:>8.2f} | {v['size_kb']:>10.2f} | {v['p50_ms']:>9.4f} | {v['p95_ms']:>9.4f}")
    print("\nAll outputs saved to ./outputs/ and ./project_milestone/artifacts/.")

if __name__ == "__main__":
    main()
