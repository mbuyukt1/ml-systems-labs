# Lab 08: Quantization, ONNX Export & Project Milestone
**Student:** Miray Büyüktepe (`73681`) | **Course:** Machine Learning / AI Systems

## Folder Structure
```text
Lab08_Quantization_Export_Miray_Buyuktepe_73681/
├── README.md
├── Lab08_Report.md
├── requirements.txt
├── src/
│   ├── utils.py               # Seed, strict train-only normalization, backend detection, latency/size profiler
│   ├── models.py              # Compact 2-layer CNN with QuantStub/DeQuantStub & module fusion
│   ├── task1_manual_quant.py  # Task 1: Manual 8/4/2-bit symmetric quantization (per-tensor vs per-channel)
│   └── run_all.py             # Runs Tasks 1–6 end-to-end, generates JSON metrics & accuracy-latency-size plot
├── project_milestone/         # Task 6: Individual Project Milestone deliverables
│   ├── src/run_milestone.py
│   └── artifacts/             # Generated baseline_fp32.pt & metrics.json
└── outputs/                   # Generated lab08_full_results.json, baseline_mnist.onnx, accuracy_vs_latency_size.png
```

## How to Run (Step-by-Step)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the complete Lab 08 pipeline (executes Tasks 1 through 6 and saves all artifacts):
   ```bash
   python src/run_all.py
   ```
3. Verify generated files:
   - `outputs/task1_manual_quant.json` (Task 1 manual quantization MSE & scales)
   - `outputs/baseline_mnist.onnx` (Task 4 verified ONNX model)
   - `outputs/lab08_full_results.json` (Tasks 1–5 complete benchmark metrics & hardware/backend log)
   - `outputs/accuracy_vs_latency_size.png` (Task 5 trade-off plots)
   - `project_milestone/artifacts/baseline_fp32.pt` & `project_milestone/artifacts/metrics.json` (Task 6 milestone)

## Task 6 Git Commit Commands
```bash
git add project_milestone/src/run_milestone.py project_milestone/artifacts/baseline_fp32.pt project_milestone/artifacts/metrics.json
git commit -m "Milestone: add reproducible MNIST data pipeline, FP32 baseline model, and metrics.json"
```
