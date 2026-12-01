# Lab 08 — Quantization, ONNX Export & Individual Project Milestone

**Student:** Miray Büyüktepe (`73681`)  
**Project:** Lab 06 — Recognizing Handwritten Digits (MNIST)

## Contents
- `src/`: CNN, MNIST data pipeline, manual quantization, and full Lab 8 runner.
- `project_milestone/src/run_milestone.py`: standalone FP32 baseline + metrics generator.
- `Lab08_Report.md`: task-by-task report and evidence checklist.
- `Individual_Project_Lab08_Updated.pdf`: updated project document connecting the Lab 6 proposal to Lab 8.
- `outputs/` and `project_milestone/artifacts/`: generated at runtime; they are not pre-filled with invented metrics.

## Run the complete lab
Run from this directory:

```bash
python -m pip install -r requirements.txt
python src/run_all.py
```

The script downloads MNIST when needed, trains the FP32 baseline, runs manual/dynamic/static quantization, exports and validates ONNX, trains pruning/distillation variants, and writes the result JSON and plot.

## Run only the Individual Project milestone
```bash
python project_milestone/src/run_milestone.py
```

This writes `project_milestone/artifacts/baseline_fp32.pt` and `metrics.json`. Paths are resolved relative to the project directory, so the command works when launched from the project root.

## Generated evidence to check before submission
- `outputs/task1_manual_quant.json`
- `outputs/baseline_mnist.onnx`
- `outputs/lab08_full_results.json`
- `outputs/accuracy_vs_latency_size.png`
- `project_milestone/artifacts/baseline_fp32.pt`
- `project_milestone/artifacts/metrics.json`

## Git milestone
The Lab 8 handout explicitly asks for a commit of the Lab 4 data pipeline, trained baseline, and `metrics.json`. After running the pipeline and verifying the artifacts:

```bash
git add project_milestone/src/run_milestone.py project_milestone/artifacts/baseline_fp32.pt project_milestone/artifacts/metrics.json
git commit -m "Milestone: add MNIST data pipeline, FP32 baseline, and metrics"
```

**Do not claim the commit is complete until it has actually been pushed/recorded in your course repository.** Also ensure the data pipeline matches the exact Lab 4 implementation if your instructor expects that original code; the Lab 4 files were not included in the materials supplied for this review.
