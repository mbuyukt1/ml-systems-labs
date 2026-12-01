"""
Individual Project Milestone (Lab 06 -> Lab 08 Task 6)
Student: Miray Büyüktepe (73681)
Reproducible data pipeline + baseline FP32 CNN training + metrics.json export.
"""
import os
import sys
import json
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))
from utils import SEED, set_seed, get_environment_info, get_mnist_dataloaders, get_model_size_bytes, evaluate_accuracy, measure_cpu_latency_ms
from models import CompactMNISTCNN

def run_milestone():
    set_seed(SEED)
    os.makedirs("artifacts", exist_ok=True)
    train_loader, val_loader, test_loader, _, _, data_stats = get_mnist_dataloaders(data_dir="../../data")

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
    size_bytes = get_model_size_bytes(model, temp_path="artifacts/_tmp.pt")
    lat = measure_cpu_latency_ms(model, torch.randn(1, 1, 28, 28))

    torch.save(model.state_dict(), "artifacts/baseline_fp32.pt")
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
        }
    }
    with open("artifacts/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved artifacts/baseline_fp32.pt and artifacts/metrics.json")

if __name__ == "__main__":
    run_milestone()
