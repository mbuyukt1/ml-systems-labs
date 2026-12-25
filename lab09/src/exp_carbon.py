import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.exp_latency_percentiles import get_loaders, set_seed
from src.model import FashionCNN

try:
    from codecarbon import EmissionsTracker
    CODECARBON_AVAILABLE = True
except ImportError:
    CODECARBON_AVAILABLE = False


def run_tracked_training(model: nn.Module, train_loader, out_dir: Path, epochs: int = 1) -> dict:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tracker = None
    emissions_kg = None
    if CODECARBON_AVAILABLE:
        tracker = EmissionsTracker(
            project_name="lab09_fashion_cnn_train",
            output_dir=str(out_dir),
            save_to_file=False,
            log_level="error",
        )
        tracker.start()

    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    if tracker is not None:
        emissions_kg = float(tracker.stop() or 0.0)

    energy_kwh = (
        float(getattr(tracker._total_energy, "kWh", 0.0))
        if tracker is not None and hasattr(tracker, "_total_energy")
        else None
    )
    return {
        "epochs": epochs,
        "emissions_kg_co2eq": emissions_kg,
        "energy_kwh": energy_kwh,
    }


def run_tracked_inference(
    model: nn.Module, test_loader, out_dir: Path, max_batches: int = 50
) -> dict:
    tracker = None
    emissions_kg = None
    if CODECARBON_AVAILABLE:
        tracker = EmissionsTracker(
            project_name="lab09_fashion_cnn_infer",
            output_dir=str(out_dir),
            save_to_file=False,
            log_level="error",
        )
        tracker.start()

    model.eval()
    processed = 0
    with torch.inference_mode():
        for idx, (x, _) in enumerate(test_loader):
            if idx >= max_batches:
                break
            _ = model(x)
            processed += int(x.size(0))

    if tracker is not None:
        emissions_kg = float(tracker.stop() or 0.0)

    energy_kwh = (
        float(getattr(tracker._total_energy, "kWh", 0.0))
        if tracker is not None and hasattr(tracker, "_total_energy")
        else None
    )
    return {
        "batches_evaluated": min(max_batches, len(test_loader)),
        "samples_evaluated": processed,
        "emissions_kg_co2eq": emissions_kg,
        "energy_kwh": energy_kwh,
    }


def main() -> None:
    cfg = yaml.safe_load(Path("configs/bench.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)

    out_dir = Path(cfg["runs_dir"]) / "step6_carbon"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, _, test_loader = get_loaders(cfg["data_dir"], seed=seed)

    set_seed(seed)
    train_model = FashionCNN(num_classes=10)
    train_metrics = run_tracked_training(train_model, train_loader, out_dir, epochs=1)

    infer_model = FashionCNN(num_classes=10)
    infer_model.load_state_dict(train_model.state_dict())
    infer_metrics = run_tracked_inference(infer_model, test_loader, out_dir, max_batches=50)

    limitations = [
        "CodeCarbon relies on software/TDP/utilization estimation when dedicated hardware power counters are unavailable on the host system.",
        "Carbon emissions (kg CO2eq) use regional or fallback grid carbon intensity averages rather than real-time marginal grid mix.",
        "Short benchmark windows (especially fast CPU inference runs) have lower measurement resolution and share CPU/OS power with background processes.",
        "Operational estimates exclude embodied hardware manufacturing emissions and cooling/datacenter overhead unless explicitly modeled.",
    ]

    payload = {
        "codecarbon_available": CODECARBON_AVAILABLE,
        "one_training_run": train_metrics,
        "one_inference_run": infer_metrics,
        "why_these_are_estimates": limitations,
    }
    (out_dir / "carbon_estimates.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    csv_rows = [
        {
            "run_type": "one_training_run",
            "energy_kwh": train_metrics["energy_kwh"],
            "emissions_kg_co2eq": train_metrics["emissions_kg_co2eq"],
        },
        {
            "run_type": "one_inference_run",
            "energy_kwh": infer_metrics["energy_kwh"],
            "emissions_kg_co2eq": infer_metrics["emissions_kg_co2eq"],
        },
    ]
    with (out_dir / "carbon_estimates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run_type", "energy_kwh", "emissions_kg_co2eq"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"[CODECCARBON AVAILABLE] {CODECARBON_AVAILABLE}")
    print(f"[TRAIN RUN] {train_metrics}")
    print(f"[INFER RUN] {infer_metrics}")
    print(f"[SAVED] {out_dir / 'carbon_estimates.json'} & carbon_estimates.csv")


if __name__ == "__main__":
    main()