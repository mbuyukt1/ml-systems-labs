# Lab 09: Benchmarking and Acceleration Concepts
**Student:** Miray Büyüktepe (`73681`) | **Course:** Machine Learning / AI Systems

## Folder Structure
```text
Lab09_Benchmarking_Acceleration_Miray_Buyuktepe_73681/
├── BENCHMARK_PROTOCOL.md   # Task 1: Pre-measurement benchmark protocol (Ch. 12.4 checklist)
├── Lab09_Report.md         # Complete technical write-up covering Tasks 1–7
├── README.md
├── requirements.txt
├── src/
│   ├── model_and_data.py   # Fashion-MNIST data pipeline (seed=42, no leakage) & Compact CNN
│   └── run_lab09.py        # Executes Tasks 2–7, logs JSON metrics, and generates all 4 plots
└── outputs/                # Generated JSON results, ONNX model, and PNG plots
```

## Controlled Execution Instructions (Task 1 Protocol)
1. Plug laptop into AC power and close unnecessary background applications.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete benchmark suite:
   ```bash
   python src/run_lab09.py
   ```
4. Inspect generated artifacts in `outputs/`:
   - `lab09_full_results.json` (all percentiles, throughput, thread speedups, roofline GFLOP/s & GB/s, CodeCarbon energy/CO2, and PyTorch vs. ONNX Runtime statistical comparison)
   - `task2_latency_histogram.png`
   - `task3_batch_throughput.png`
   - `task4_thread_scaling.png`
   - `task5_roofline.png`
   - `fashion_mnist_cnn.onnx`
