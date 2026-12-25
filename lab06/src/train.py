import csv
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import yaml

from src.model import SpatialConvolutionalModel

try:
    import mlflow as _mlflow
    _MLFLOW_AVAILABLE = True
except Exception as exc:
    _mlflow = None
    _MLFLOW_AVAILABLE = False
    _MLFLOW_IMPORT_ERROR = exc


class ExperimentTracker:
    """MLflow çalışırsa MLflow'a, App Control engellerse yerel JSON/CSV'ye loglar."""

    def __init__(self, tracking_uri: str, experiment_name: str, run_name: str, run_dir: Path):
        self.run_name = run_name
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_rows = []
        self.use_mlflow = False
        self._ctx = nullcontext()

        if _MLFLOW_AVAILABLE:
            try:
                _mlflow.set_tracking_uri(tracking_uri)
                _mlflow.set_experiment(experiment_name)
                self._ctx = _mlflow.start_run(run_name=run_name)
                self.use_mlflow = True
            except Exception as exc:
                print(f"[WARN] MLflow devre dışı (yerel loga geçildi): {exc}")
        else:
            print(f"[WARN] MLflow yüklenemedi (yerel loga geçildi): {_MLFLOW_IMPORT_ERROR}")

    def __enter__(self):
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._flush_local()
        return self._ctx.__exit__(exc_type, exc_val, exc_tb)

    def log_params(self, params: dict) -> None:
        params_path = self.run_dir / "params.json"
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2, default=str)

        if self.use_mlflow:
            try:
                _mlflow.log_params(params)
            except Exception as exc:
                print(f"[WARN] MLflow log_params atlandı: {exc}")

    def log_metrics(self, metrics: dict, step: int) -> None:
        row = {"step": step, **metrics}
        self.metrics_rows.append(row)

        if self.use_mlflow:
            try:
                _mlflow.log_metrics(metrics, step=step)
            except Exception as exc:
                print(f"[WARN] MLflow log_metrics atlandı: {exc}")

    def log_artifact(self, file_path: str, artifact_path: str | None = None) -> None:
        if self.use_mlflow:
            try:
                _mlflow.log_artifact(file_path, artifact_path=artifact_path)
            except Exception as exc:
                print(f"[WARN] MLflow log_artifact atlandı: {exc}")

    def _flush_local(self) -> None:
        if not self.metrics_rows:
            return
        csv_path = self.run_dir / "metrics.csv"
        fieldnames = list(self.metrics_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.metrics_rows)

        json_path = self.run_dir / "metrics.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics_rows, f, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def get_dataloaders(cfg: dict):
    mean = cfg["data"]["mean"]
    std = cfg["data"]["std"]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,)),
    ])

    full_train = datasets.FashionMNIST(
        root=cfg["data"]["data_dir"],
        train=True,
        download=True,
        transform=transform,
    )

    train_size = cfg["data"]["train_size"]
    val_size = cfg["data"]["val_size"]
    train_ds, val_ds = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    pin_mem = torch.cuda.is_available()
    num_workers = cfg["data"]["num_workers"]
    batch_size = cfg["data"]["batch_size"]

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    return train_loader, val_loader


def build_optimizer(model: nn.Module, cfg: dict):
    opt_name = cfg["training"]["optimizer"].lower()
    lr = cfg["training"]["lr"]
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=cfg["training"].get("momentum", 0.9),
        )
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def build_scheduler(optimizer, cfg: dict):
    sched_name = cfg["training"].get("scheduler", "none").lower()
    epochs = cfg["training"]["epochs"]
    if sched_name == "none":
        return None
    if sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if sched_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=1
        )
    raise ValueError(f"Unsupported scheduler: {sched_name}")


def save_checkpoint(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, correct / total


def run_training(cfg: dict):
    set_seed(cfg["seed"])
    device = get_device(cfg["training"]["device"])

    train_loader, val_loader = get_dataloaders(cfg)
    model = SpatialConvolutionalModel(num_classes=cfg["model"]["num_classes"]).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    resume_path = cfg["training"].get("resume_from")
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        print(f"[RESUME] Loaded {resume_path} -> starting from epoch {start_epoch}")

    mlflow_cfg = cfg.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    log_artifacts = mlflow_cfg.get("log_artifacts", True)

    run_name = cfg.get("run_name", "run")
    ckpt_dir = Path(cfg["checkpoint"]["dir"]) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir = Path("runs") / run_name

    accum_steps = max(1, int(cfg["training"].get("grad_accum_steps", 1)))
    stop_after = cfg["training"].get("stop_after_epoch")
    history = []

    tracker = ExperimentTracker(
        tracking_uri=tracking_uri,
        experiment_name=cfg.get("experiment_name", "lab6"),
        run_name=run_name,
        run_dir=run_log_dir,
    )

    with tracker:
        tracker.log_params({
            "seed": cfg["seed"],
            "model": cfg["model"]["name"],
            "batch_size": cfg["data"]["batch_size"],
            "num_workers": cfg["data"]["num_workers"],
            "lr": cfg["training"]["lr"],
            "optimizer": cfg["training"]["optimizer"],
            "scheduler": cfg["training"].get("scheduler", "none"),
            "grad_accum_steps": accum_steps,
            "epochs": cfg["training"]["epochs"],
            "device": str(device),
        })

        for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
            model.train()
            optimizer.zero_grad()

            running_loss, correct, total = 0.0, 0, 0
            num_batches = len(train_loader)

            for step_idx, (x, y) in enumerate(train_loader, start=1):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                out = model(x)
                loss = criterion(out, y) / accum_steps
                loss.backward()

                if (step_idx % accum_steps == 0) or (step_idx == num_batches):
                    optimizer.step()
                    optimizer.zero_grad()

                batch_loss = loss.item() * accum_steps
                running_loss += batch_loss * x.size(0)
                correct += (out.argmax(dim=1) == y).sum().item()
                total += y.size(0)

            train_loss = running_loss / total
            train_acc = correct / total
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]
            tracker.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
            }, step=epoch)

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
            }
            history.append(row)

            print(
                f"Epoch {epoch:02d}/{cfg['training']['epochs']:02d} | "
                f"LR: {current_lr:.6f} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
            )

            if epoch % cfg["checkpoint"]["save_every"] == 0:
                ckpt_path = ckpt_dir / f"epoch_{epoch}.pt"
                save_checkpoint({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler else None,
                    "config": cfg,
                }, ckpt_path)
                if log_artifacts:
                    tracker.log_artifact(str(ckpt_path), artifact_path="checkpoints")

            if stop_after is not None and epoch >= stop_after:
                print(f"[STOP] Simulated interruption at epoch {epoch}.")
                break

        if log_artifacts:
            cfg_save_path = ckpt_dir / "resolved_config.yaml"
            with open(cfg_save_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f)
            tracker.log_artifact(str(cfg_save_path), artifact_path="config")

    return history, model


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run_training(config)