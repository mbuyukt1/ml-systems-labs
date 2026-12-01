# Benchmark Protocol: Fashion-MNIST CNN CPU Inference & Acceleration
**Student:** Miray Büyüktepe (`73681`) | **Course:** Machine Learning / AI Systems (Lab 09)
**Status:** Written and locked **prior** to collecting benchmark measurements (following Reddi Ch. 12, §12.4 Benchmark Components Checklist).

---

## 1. Benchmark Objective & Scope
Evaluate single-sample and batched CPU inference latency, throughput scaling, thread scaling, roofline compute vs. memory characteristics, energy/carbon footprint, and runtime parity (PyTorch vs. ONNX Runtime) for a compact Fashion-MNIST Convolutional Neural Network (CNN).

---

## 2. Ch. 12.4 Benchmark Components Checklist

| Component | Specification & Controlled Setting |
| :--- | :--- |
| **Workload & Model** | Compact 2-Layer CNN (`Conv2d(1,16,3) -> ReLU -> MaxPool -> Conv2d(16,32,3) -> ReLU -> MaxPool -> Linear(1568,64) -> ReLU -> Linear(64,10)`), FP32 precision. |
| **Dataset & Input Shape** | Fashion-MNIST (`28x28` grayscale, 10 classes). Single-sample tensor shape `(1, 1, 28, 28)` (`float32`), normalized strictly with training split `mean` and `std` (`seed=42`). |
| **Primary Metrics** | Single-sample latency percentiles (`p50`, `p95`, `p99` in ms), throughput (`samples/sec`), multi-thread speedup ratio, achieved `GFLOP/s` & memory bandwidth (`GB/s`), and estimated `kWh` / `gCO2eq`. |
| **Warm-up & Repetitions** | **Warm-up:** `10` unrecorded iterations before steady-state timing (plus separate cold-start capture for Runs 1–10).<br>**Repetitions:** `100` timed iterations per measurement point. |
| **Random Seed & Determinism** | `SEED = 42` fixed across Python `random`, `numpy`, and `torch` (`torch.manual_seed(42)`). |
| **Controlled Hardware / OS State** | 1. Laptop plugged into AC wall power (High Performance / Best Performance power mode).<br>2. Background user applications (browsers, IDEs, cloud sync, updates) closed.<br>3. Thermal steady state verified before timed runs; CPU architecture, logical/physical core count, RAM, Python, PyTorch, and ONNX Runtime versions logged automatically. |
| **Thread Configuration** | Fixed default thread count during baseline/batch/runtime comparisons; explicitly swept across `[1, 2, 4, 8, max]` in Task 4 via `torch.set_num_threads(t)`. |
| **Statistical Honesty Rules** | Report full distributions (`p50`, `p95`, `p99`, `mean`, `std`, `IQR`) rather than single-run minimums; compare PyTorch vs. ONNX Runtime using multi-run variance (`mean ± std` and `IQR`) to verify whether observed differences exceed run-to-run noise. |
