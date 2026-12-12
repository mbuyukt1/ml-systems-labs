# Lab 9: Benchmarking and Acceleration Concepts

This repository contains the reproducible benchmarking pipeline, scripts, generated metrics, and visual artifacts for **Lab 9: Benchmarking and Acceleration Concepts** on **Fashion-MNIST** (`FashionCNN`, CPU execution).

## Repository Structure

```text
lab09/
├── configs/
│   └── bench.yaml
├── src/
│   ├── model.py
│   ├── exp_latency_percentiles.py
│   ├── exp_batch_scaling.py
│   ├── exp_thread_scaling.py
│   ├── exp_roofline.py
│   ├── exp_carbon.py
│   └── exp_onnx_vs_pytorch.py
├── runs/
│   ├── step1_2_latency/
│   │   ├── latency_percentiles.json
│   │   ├── latency_repetitions.csv
│   │   └── latency_histogram.png
│   ├── step3_batch_scaling/
│   │   ├── batch_scaling.json
│   │   ├── batch_scaling.csv
│   │   └── throughput_vs_batch_size.png
│   ├── step4_thread_scaling/
│   │   ├── thread_scaling.json
│   │   ├── thread_scaling.csv
│   │   └── thread_speedup_vs_ideal.png
│   ├── step5_roofline/
│   │   ├── roofline_results.json
│   │   ├── roofline_matmul.csv
│   │   ├── roofline_elemwise_add.csv
│   │   └── roofline_matmul_gflops.png
│   ├── step6_carbon/
│   │   ├── carbon_estimates.json
│   │   └── carbon_estimates.csv
│   └── step7_ort_comparison/
│       ├── pytorch_vs_onnxruntime.json
│       └── pytorch_vs_onnxruntime.csv
└── README.md
```

---

## Step 1: Benchmark Protocol (Reddi Ch. 12.4 Checklist)

Following Reddi Chapter 12.4 benchmarking guidelines, all latency and throughput evaluations use a fixed, documented protocol:

* **Workload & Precision:** `FashionCNN` (`FP32`) evaluated on Fashion-MNIST input shape `(batch_size, 1, 28, 28)` under `model.eval()` and `torch.inference_mode()`.
* **Reproducibility:** Fixed random seed (`seed = 42`) across Python, NumPy, and PyTorch.
* **Warm-up & Repetitions:** `10` untimed warm-up iterations to stabilize oneDNN kernel selection, memory allocation, and thread pool initialization, followed by `100` timed repetitions using `time.perf_counter()`.
* **Reported Metrics:** Full latency distribution (`p50`, `p95`, `p99`, mean, standard deviation) alongside throughput (`samples/sec`) and run-to-run variability.

---

## Step 2: Single-Sample Latency Percentiles & Cold-Start Behavior

Measured for `FashionCNN` at `batch_size = 1` (`10` warm-up runs, `100` timed repetitions):

| Metric | Value |
| :--- | :---: |
| **First Call (Cold-Start)** | `5.30790 ms` |
| **Warm-up Mean (10 runs)** | `0.34129 ms` |
| **p50 Latency (Median)** | `0.42800 ms` |
| **p95 Latency** | `0.50703 ms` |
| **p99 Latency** | `0.67746 ms` |
| **Mean Latency** | `0.39686 ms` |
| **Throughput** | `2519.80 samples/s` |

### Cold-Start Analysis
The very first inference call takes **`5.30790 ms`**, which is roughly **13–15x slower** than steady-state warm-up (`0.34129 ms`) and measurement (`0.39686 ms`) means. This cold-start spike occurs because PyTorch/oneDNN performs first-time primitive descriptor creation, workspace memory allocation, and CPU thread pool initialization on the initial forward pass.

---

## Step 3: Batch Size Scaling & Throughput Plateau

Throughput (`samples/sec`) and latency across batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]`:

| Batch Size | Batch Mean Latency (ms) | Per-Sample Latency (ms) | Throughput (samples/sec) |
| :---: | :---: | :---: | :---: |
| **1** | `0.3314` | `0.33139` | `3017.59` |
| **2** | `0.8016` | `0.40082` | `2494.87` |
| **4** | `0.9586` | `0.23964` | `4172.88` |
| **8** | `1.5044` | `0.18805` | `5317.72` |
| **16** | `2.5954` | `0.16221` | `6164.78` |
| **32** | `4.5556` | `0.14236` | `7024.37` |
| **64** | `8.7654` | `0.13696` | **`7301.42`** |
| **128** | `19.1463` | `0.14958` | `6685.37` |

* **Peak Throughput:** Achieved at **`BS = 64`** (`7301.42 samples/sec`, `0.13696 ms/sample`).
* **Where Improvement Stops:** After a minor scheduling fluctuation at `BS = 2`, throughput scales rapidly up to `BS = 32` (`7024.37 samples/s`), exhibits diminishing returns between `BS = 32` and `BS = 64` (`+3.9%`), and **degrades at `BS = 128`** (`6685.37 samples/s`) as working sets spill beyond L2/L3 cache capacity and per-batch latency rises to `19.1463 ms`.

---

## Step 4: CPU Thread Scaling vs. Ideal Linear Speedup

Single-sample (`BS = 1`) latency and speedup across `[1, 2, 4, 8, 12 (max)]` CPU threads:

| Threads | Mean Latency (ms) | Measured Speedup | Ideal Linear Speedup | Parallel Efficiency (%) |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `0.64589` | `1.000x` | `1.0x` | `100.0%` |
| **2** | `0.52145` | `1.239x` | `2.0x` | `61.9%` |
| **4** | `0.30743` | `2.101x` | `4.0x` | `52.5%` |
| **8** | `0.24449` | **`2.642x`** | `8.0x` | `33.0%` |
| **12 (max)** | `0.33204` | `1.945x` | `12.0x` | `16.2%` |

* **Comparison to Ideal Linear Speedup:** Measured speedup scales sub-linearly and peaks at **8 threads (`2.642x`)** rather than scaling linearly to `12.0x`.
* **Contention at Max Threads:** At `12` threads (`max`), mean latency worsens from `0.24449 ms` to `0.33204 ms` (`1.945x` speedup) because the per-layer tensor workload for `BS = 1` is too small to amortize thread wake-up, barrier synchronization, and cache coherence overhead.

---

## Step 5: Roofline-Style Microbenchmarks (`MatMul` & `Element-wise Add`)

### Matrix Multiplication ($A \times B$, $n \times n$, $\text{FLOP/s} = 2n^3 / t$)

| Matrix Size ($n \times n$) | Median Time (ms) | Achieved GFLOP/s | Arithmetic Intensity ($\text{FLOP/Byte}$) | Workload Regime |
| :---: | :---: | :---: | :---: | :--- |
| **128 x 128** | `0.0307` | `136.62` | `21.3` | Cache / transition |
| **256 x 256** | `0.2579` | `130.11` | `42.7` | Cache / transition |
| **512 x 512** | `0.9456` | `283.88` | `85.3` | **Compute-bound** |
| **1024 x 1024** | `7.5577` | **`284.15`** | `170.7` | **Compute-bound** |
| **2048 x 2048** | `69.9576` | `245.58` | `341.3` | **Compute-bound** |

### Element-wise Addition ($c = a + b$, $N = 16,777,216$ `float32`, $\text{BW} = 3 \times 4 \times N / t$)

| Operation | Median Time (ms) | Achieved Bandwidth | Arithmetic Intensity ($\text{FLOP/Byte}$) | Workload Regime |
| :--- | :---: | :---: | :---: | :--- |
| **Elemwise Add (`N=16,777,216`)** | `7.6104` | **`26.45 GB/s`** | `0.083` | **Memory-bound** |

* **Classification Summary:** Large square matrix multiplications (`512x512` to `2048x2048`) have high arithmetic intensity (`85.3` to `341.3 FLOP/Byte`) and saturate compute units near **`~284 GFLOP/s`**, making them **compute-bound**. Conversely, element-wise vector addition performs 1 FLOP per 12 bytes transferred (`0.083 FLOP/Byte`) and is capped by DRAM transfer speed (`26.45 GB/s`), making it **memory-bound**. (Compare these measured ceilings directly against your specific CPU model's datasheet peak FP32 GFLOP/s and DRAM bandwidth GB/s.)

---

## Step 6: Energy and Carbon Estimation (`CodeCarbon`)

Tracked using `CodeCarbon` for one training epoch and one full test-set inference pass (`10,000` samples across `40` batches):

| Run Type | Workload Scope | Estimated Energy (`kWh`) | Estimated Emissions (`kg CO2eq`) |
| :--- | :--- | :---: | :---: |
| **One Training Run** | 1 epoch on Fashion-MNIST | `0.000272` | `0.000160` |
| **One Inference Run** | 10,000 test samples (40 batches) | `0.000034` | `0.000020` |

### Why These Figures Are Estimates
1. **Software/TDP Modeling:** Without dedicated hardware energy counters (e.g., RAPL/NVML), `CodeCarbon` estimates power from CPU utilization and nominal TDP profiles rather than direct wall-power instrumentation.
2. **Average Grid Carbon Intensity:** Emissions (`kg CO2eq`) apply regional/national average grid emission factors rather than real-time marginal electricity generation mixes.
3. **Short-Window Noise:** Brief CPU inference runs have limited timer/power-sampling resolution and share system baseline power with background OS tasks.
4. **System Boundary:** Operational estimates exclude embodied manufacturing emissions and facility cooling overhead.

---

## Step 7: PyTorch vs. ONNX Runtime Comparison (Same Protocol)

Evaluated on CPU (`batch_size = 1`, `seed = 42`, `10` warm-up runs, `100` repetitions across `3` independent blocks):

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Std Dev (ms) | Throughput (samples/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch CPU** | `0.74375` | `1.72479` | `3.21890` | `0.95708` | `0.83645` | `1044.85` |
| **ONNX Runtime CPU** | **`0.12425`** | **`0.14394`** | **`0.18150`** | **`0.12736`** | **`0.01610`** | **`7851.70`** |

* **Run-to-Run Variation Analysis:** The absolute mean difference between PyTorch and ONNX Runtime is **`0.82972 ms`** (`|p50 diff| = 0.61950 ms`), while the maximum single-runtime standard deviation (`PyTorch CPU`) is **`0.83645 ms`**. Because `0.82972 ms < 0.83645 ms`, the mean difference falls just inside PyTorch's wide run-to-run jitter (`Exceeds run-to-run variation: False`), whereas ONNX Runtime eliminates tail latency spikes (`std = 0.01610 ms`, `p95 = 0.14394 ms`) and delivers **~6.0x lower median latency**.

---

## How to Reproduce

```bash
python -m pip install -r requirements.txt codecarbon
python -u -m src.exp_latency_percentiles
python -u -m src.exp_batch_scaling
python -u -m src.exp_thread_scaling
python -u -m src.exp_roofline
python -u -m src.exp_carbon
python -u -m src.exp_onnx_vs_pytorch
```