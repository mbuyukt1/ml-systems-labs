"""
Individual Project Milestone (Lab 06 -> Lab 08 Task 6)
Student: Miray Büyüktepe (73681)
Reproducible data pipeline + baseline FP32 CNN training + metrics.json export.
"""
import os
import sys
import json
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from utils import SEED, set_seed, get_environment_info, get_mnist_dataloaders, get_model_size_bytes, evaluate_accuracy, measure_cpu_latency_ms
from models import CompactMNISTCNN

def run_milestone():
    set_seed(SEED)
    artifacts_dir = PROJECT_ROOT / "project_milestone" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader, _, _, data_stats = get_mnist_dataloaders(data_dir=str(PROJECT_ROOT / "data"))

    model = CompactMNISTCNN(c1=16, c2=32, fc_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(1, 5):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    acc, recall = evaluate_accuracy(model, test_loader)
    size_bytes = get_model_size_bytes(model, temp_path=str(artifacts_dir / "_tmp.pt"))
    # Benchmark on a real, normalized test image rather than random noise.
    sample_input, _ = next(iter(test_loader))
    sample_input = sample_input[:1].cpu()
    lat = measure_cpu_latency_ms(model, sample_input)

    confusion = [[0 for _ in range(10)] for _ in range(10)]
    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x).argmax(dim=1)
            for true_label, predicted_label in zip(y.tolist(), pred.tolist()):
                confusion[true_label][predicted_label] += 1

    torch.save(model.state_dict(), artifacts_dir / "baseline_fp32.pt")
    metrics = {
        "student": "Miray Büyüktepe",
        "student_id": "73681",
        "data_pipeline": data_stats,
        "environment": get_environment_info(),
        "baseline_fp32": {
            "test_accuracy_pct": acc,
            "per_class_recall_pct": {str(i): recall[i] for i in range(10)},
            "serialized_size_bytes": size_bytes,
            "latency_p50_ms": lat["p50_ms"],
            "latency_p95_ms": lat["p95_ms"],
            "meets_5mb_constraint": size_bytes <= 5 * 1024 * 1024,
            "meets_50ms_constraint": lat["p95_ms"] <= 50.0,
            "confusion_matrix": confusion,
        }
    }
    with open(artifacts_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {artifacts_dir / 'baseline_fp32.pt'} and {artifacts_dir / 'metrics.json'}")

if __name__ == "__main__":
    run_milestone()
