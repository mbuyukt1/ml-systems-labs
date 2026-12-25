# Lab 6 Report: Training Performance, Profiling, Hyperparameters, Gradient Accumulation, and Checkpoint Resumption

## 1. Setup and Environment Notes
* **Model & Dataset:** `SpatialConvolutionalModel` CNN (~20k parameters) trained on Fashion-MNIST (55,000 training samples, 5,000 validation samples, `seed=73681`).
* **Project Layout:** `configs/train.yaml`, `src/model.py`, `src/train.py`, and experiment scripts (`src/profile_epoch.py`, `src/exp_workers.py`, `src/exp_batch_size.py`, `src/exp_sched_optim.py`, `src/exp_grad_accum.py`, `src/exp_resume.py`).
* **Environment Details:** Because Windows App Control blocked SQLite/SQLAlchemy C extensions (`_collections_cy`, `_immutabledict_cy`), experiment logs were recorded locally to JSON/CSV under `runs/` instead of MLflow; peak memory was measured via `torch.cuda.max_memory_allocated` on CUDA and `tracemalloc` on CPU.

---

## 2. Step 1 — Baseline Training and Logging
* Running the 5-epoch baseline defined in `configs/train.yaml` increased training accuracy from **81.54%** to **90.51%** and validation accuracy from **85.98%** to **90.28%** (`Val Loss: 0.2798`).
* Configurations, per-epoch metrics (`metrics.csv`, `metrics.json`), and checkpoints (`checkpoints/`) were saved automatically to establish a reproducible baseline.

---

## 3. Step 2 — One-Epoch Profiling with `torch.profiler`
Time share across the four instrumented (`record_function`) training stages:

| Stage | Duration (ms) | Share (%) |
| :--- | :---: | :---: |
| `data_loading` | 16.46 ms | 4.23% |
| `forward_pass` | 173.61 ms | 44.58% |
| `backward_pass` | 179.25 ms | 46.03% |
| `optimizer_step` | 20.13 ms | 5.17% |

* **Discussion:** Among the labeled training phases, `forward_pass` (44.58%) and `backward_pass` (46.03%) account for most of the time, while at the operator level `DataLoader` iteration (`_next_data`) also represents a substantial share of CPU time.

---

## 4. Step 3 — `num_workers` Sweep and Bottleneck Analysis (`[0, 1, 2, 4, 8]`)

| `num_workers` | Epoch Time (s) | Throughput (samples/s) | Notes |
| :---: | :---: | :---: | :--- |
| **0** | **16.708 s** | **3291.91** | **Highest throughput / fastest epoch** |
| 1 | 16.722 s | 3288.99 | Nearly identical to `num_workers=0` |
| 2 | 19.061 s | 2885.49 | Slight multi-process overhead appears |
| 4 | 29.810 s | 1845.03 | Clear slowdown |
| 8 | 50.817 s | 1082.31 | **Bottleneck:** high worker count inflates IPC/spawn overhead |

* **Discussion:** On Windows with a lightweight CNN and Fashion-MNIST, increasing `num_workers` adds inter-process communication (IPC), process spawn, and serialization overhead that outweighs parallel data fetching. Therefore, the bottleneck at higher worker counts is multi-process IPC/coordination overhead, and `num_workers=0` is optimal.

---

## 5. Step 4 — Batch-Size Study (`[32, 64, 128, 256, 512]`, 5 Epochs)

| Batch Size | Throughput (samples/s) | Peak Memory (`CPU_tracemalloc_peak_MB`) | Final Train Acc | Final Val Acc |
| :---: | :---: | :---: | :---: | :---: |
| 32 | 1518.93 | 2.54 MB | 0.9209 | **0.9058** |
| 64 | 1662.31 | 2.18 MB | 0.9138 | 0.9022 |
| 128 | 1822.68 | 2.19 MB | 0.9051 | 0.9028 |
| 256 | 1586.50 | 2.22 MB | 0.8973 | 0.8926 |
| 512 | **1866.50** | 2.25 MB | 0.8875 | 0.8818 |

* **Discussion:** Within a fixed 5-epoch budget, larger batch sizes (`256`, `512`) perform fewer parameter updates per epoch, resulting in lower final validation accuracy (`0.8926` and `0.8818`), whereas `BS=32` reaches **0.9058** validation accuracy due to more frequent updates. `BS=128` provides a strong balance between throughput (`1822.68 samples/s`) and validation accuracy (`0.9028`).

---

## 6. Step 5 — Scheduler and Optimizer Comparison (Equal 10-Epoch Budget)

| Scenario | Optimizer | Scheduler | Final Train Acc | Final Val Acc | Best Val Acc | Final Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Adam_None` | Adam | None | 0.9245 | **0.9112** | 0.9112 | 0.2630 |
| `Adam_StepLR` | Adam | StepLR | 0.9155 | 0.9072 | 0.9078 | 0.2713 |
| `Adam_CosineAnnealingLR` | Adam | CosineAnnealingLR | 0.9247 | 0.9108 | 0.9116 | **0.2589** |
| `Adam_ReduceLROnPlateau` | Adam | ReduceLROnPlateau | **0.9267** | 0.9108 | **0.9130** | 0.2609 |
| `SGD_Momentum_None` | SGD+Momentum | None | 0.9202 | 0.9016 | 0.9030 | 0.2846 |
| `SGD_Momentum_Cosine` | SGD+Momentum | CosineAnnealingLR | 0.9217 | 0.9104 | 0.9114 | 0.2610 |

* **Discussion:**
  * **LR Schedulers (`Adam`):** `ReduceLROnPlateau` achieved the highest `Best Val Acc` (**0.9130**), while `CosineAnnealingLR` achieved the lowest `Final Val Loss` (**0.2589**) alongside **0.9116** `Best Val Acc`. `StepLR` decayed the learning rate too early for a 10-epoch run, ending at **0.9072** final validation accuracy.
  * **Optimizers:** With constant LR, `Adam` (**0.9112**) outperformed `SGD+Momentum` (**0.9016**), while pairing `SGD+Momentum` with `CosineAnnealingLR` improved final validation accuracy to **0.9104**, closely matching `Adam`.

---

## 7. Step 6 — Gradient Accumulation (`BS=64` + `accum=4` vs. `BS=256`)
Emulating an effective batch size of `256` using `batch_size=64` and `grad_accum_steps=4` produced training trajectories closely matching direct `batch_size=256` training:

| Epoch | Direct BS=256 Val Acc | Accum (64×4) Val Acc | `\|ΔValAcc\|` | `\|ΔTrainLoss\|` |
| :---: | :---: | :---: | :---: | :---: |
| 01 | 0.8548 | 0.8554 | 0.0006 | 0.0000 |
| 02 | 0.8784 | 0.8780 | 0.0004 | 0.0001 |
| 03 | 0.8884 | 0.8850 | 0.0034 | 0.0002 |
| 04 | 0.8938 | 0.8932 | 0.0006 | 0.0011 |
| 05 | 0.8926 | 0.8938 | 0.0012 | 0.0007 |

* **Discussion:** Averaging gradients across `4` accumulation steps preserved nearly identical loss and accuracy progression to direct batch size `256`, demonstrating how smaller micro-batches can emulate larger batch sizes under memory constraints.

---

## 8. Step 7 — Resuming from Checkpoint and Curve Continuity
Training for 6 epochs was interrupted after epoch 3 (`epoch_3.pt`) and resumed from that checkpoint for epochs 4–6:

| Epoch | Phase | Train Loss | Train Acc | Val Loss | Val Acc |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | `BEFORE_STOP` | 0.5234 | 0.8154 | 0.3889 | 0.8598 |
| 02 | `BEFORE_STOP` | 0.3457 | 0.8776 | 0.3281 | 0.8842 |
| 03 | `BEFORE_STOP` | 0.3070 | 0.8906 | 0.2941 | 0.9016 |
| 04 | `RESUMED` | 0.2822 | 0.8980 | 0.2883 | 0.9036 |
| 05 | `RESUMED` | 0.2659 | 0.9052 | 0.2859 | 0.8992 |
| 06 | `RESUMED` | 0.2492 | 0.9109 | 0.2635 | 0.9108 |

* **Discussion:** Restoring both model and optimizer states at epoch 3 allowed training to continue smoothly into epochs 4–6 without discontinuities or spikes, reaching `Train Acc: 0.9109` and `Val Acc: 0.9108` (`Val Loss: 0.2635`) at epoch 6.