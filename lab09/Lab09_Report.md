# Lab 09 Report: Benchmarking and Acceleration Concepts
**Student:** Miray Büyüktepe | **Student ID:** 73681 | **Course:** Machine Learning / AI Systems (Lab 09)

---

## 1. Written Benchmark Protocol (Pre-Measurement)
The full pre-measurement protocol following **Reddi Chapter 12 (§12.4 Benchmark Components)** is documented in `BENCHMARK_PROTOCOL.md`:
* **Workload:** Single-sample FP32 inference (`(1, 1, 28, 28)`) on a compact 2-layer Fashion-MNIST CNN.
* **Metrics:** Latency percentiles (`p50`, `p95`, `p99` in ms) and throughput (`samples/sec`).
* **Controls:** `warm-up = 10`, `repetitions = 100`, `seed = 42`, laptop plugged into AC power, background applications closed.

---

## 2. Single-Sample Latency & Cold-Start Effects
* Running `python src/run_lab09.py` records `p50`, `p95`, and `p99` latency across 100 steady-state runs and plots `outputs/task2_latency_histogram.png`.
* **Cold-Start Identification:** The very first inference call (`Run 1` before warm-up) exhibits substantially higher latency than steady-state `p50` due to one-time initialization overhead:
  * Lazy allocation of CPU memory buffers and PyTorch thread-pool spin-up.
  * Instruction/weight cache misses (cold L1/L2/L3 caches) and one-time kernel dispatch setup.
  * Excluding the first 10 warm-up runs isolates true steady-state serving latency.

---

## 3. Throughput vs. Batch Size Scaling `[1, 2, 4, 8, 16, 32, 64, 128]`
* Generated plot: `outputs/task3_batch_throughput.png`.
* **Why Throughput Improves Initially:** Increasing batch size amortizes fixed per-call Python/C++ dispatch overhead and improves SIMD vectorization and cache reuse across input images.
* **Where & Why It Stops Improving (Saturation Knee):** Once batch size reaches the saturation knee (typically around `batch_size = 32` or `64` on a laptop CPU), vector execution units are fully utilized and activation tensors exceed L1/L2 cache capacity, shifting execution toward memory bandwidth limits where throughput plateaus.

---

## 4. CPU Thread Scaling `[1, 2, 4, 8, max]` vs. Ideal Linear Speedup
* Generated plot: `outputs/task4_thread_scaling.png`.
* **Analysis:** Measured speedup scales sub-linearly compared to the ideal $y = x$ line because of:
  1. **Amdahl's Law:** Non-parallelizable sequential tensor setup and dispatch steps.
  2. **OpenMP Synchronization Overhead:** Thread barrier synchronization between small convolution/linear layers.
  3. **Memory Bandwidth Contention & Hyper-Threading:** Beyond physical core count (`logical > physical`), hyper-threads share execution ports and memory controllers, causing diminishing or slightly negative returns at `max` threads.

---

## 5. Roofline-Style Experiment: Compute-Bound vs. Memory-Bound
* Generated plot: `outputs/task5_roofline.png`.
* **Workload Formulas:**
  * **Matrix Multiplication (GEMM, $N \times N$):** $\text{FLOP/s} = \frac{2N^3}{t}$, Operational Intensity $= \frac{2N^3}{3 \cdot 4 \cdot N^2} = \frac{N}{6}\text{ FLOP/byte}$.
  * **Element-wise Add ($N_{\text{elem}} = N^2$, 2 reads + 1 write):** $\text{Bandwidth} = \frac{3 \cdot 4 \cdot N_{\text{elem}}}{t}\text{ bytes/s}$, Operational Intensity $= \frac{N_{\text{elem}}}{12 N_{\text{elem}}} = 0.0833\text{ FLOP/byte}$.
* **CPU Published Peak Reference & Classification:**
  * Compare the achieved peak `GFLOP/s` and `GB/s` in `outputs/lab09_full_results.json` against your CPU's theoretical FP32 AVX2 peak ($\text{Cores} \times \text{Boost GHz} \times 16\text{ FLOPs/cycle}$ for FMA) and dual-channel DDR4/DDR5 memory bandwidth ($\approx 38\text{–}68\text{ GB/s}$).
  * **Classification:**
    * **Large Matrix Multiplication ($N \ge 512$):** High operational intensity ($85\text{–}341\text{ FLOP/byte} > \text{Ridge Point}$) $\rightarrow$ **Compute-bound**.
    * **Element-wise Addition:** Extremely low operational intensity ($0.0833\text{ FLOP/byte} \ll \text{Ridge Point}$) $\rightarrow$ **Memory-bound** (stalled waiting on DRAM/cache loads and stores).

---

## 6. Energy & Carbon Estimation (CodeCarbon) & Limitations
* `python src/run_lab09.py` tracks energy (`kWh`) and carbon emissions (`gCO2eq`) separately for **1 training epoch** and **1 full test inference pass (10,000 samples)** using `CodeCarbon`.
* **Why These Values Are Estimates (Reddi Ch. 12 §12.8 & Ch. 18 §18.3):**
  1. **Software Power Modeling vs. Physical Meter:** Without root/hardware RAPL counters, CodeCarbon estimates power from CPU TDP tables and utilization percentages rather than direct wall-outlet power measurement.
  2. **Static Regional Carbon Intensity:** Emissions are computed using regional/national average grid carbon intensity ($\text{gCO}_2\text{/kWh}$), ignoring time-of-day fluctuations in renewable vs. fossil generation.
  3. **Incomplete System Boundary:** Embodied carbon of chip fabrication, battery charging losses, display/peripheral draw, and cooling overhead are not captured.

---

## 7. Honest Runtime Comparison: PyTorch vs. ONNX Runtime
* Both runtimes execute the exact same exported FP32 Fashion-MNIST CNN with identical CPU thread settings, `warm-up = 10`, and `repetitions = 100` repeated across 5 independent measurement blocks (`outputs/lab09_full_results.json`).
* **Statistical Honesty Check:** Rather than claiming a speedup from a single lucky run, `run_lab09.py` compares the mean difference $|\mu_{\text{PyTorch}} - \mu_{\text{ONNX}}|$ against the combined run-to-run standard deviation $2\sqrt{\sigma_{\text{PyTorch}}^2 + \sigma_{\text{ONNX}}^2}$ and reports `exceeds_run_to_run_variation` (`true`/`false`) alongside `p50`, `p95`, `p99`, and `IQR`.
