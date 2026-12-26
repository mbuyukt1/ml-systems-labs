from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
LAB10_ROOT = ROOT.parent / "lab10"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(LAB10_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB10_ROOT))

from src.bit_flips import simulate_bit_flip_sensitivity


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    from app.model_utils import FashionCNN  # type: ignore

    model = FashionCNN().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    elif isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--num-flips", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    device = torch.device(cfg.get("device", "cpu"))

    ckpt_path = (ROOT / cfg["checkpoint_path"]).resolve()
    batch_size = int(cfg.get("batch_size", 128))
    num_eval = min(int(cfg.get("num_eval_samples", 1000)), 1000)

    ds = datasets.FashionMNIST(
        root=str(ROOT / "data"),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    images = torch.stack([ds[i][0] for i in range(num_eval)])
    labels = torch.tensor([ds[i][1] for i in range(num_eval)], dtype=torch.long)

    model = load_model(ckpt_path, device)
    report = simulate_bit_flip_sensitivity(
        model=model,
        images=images,
        labels=labels,
        num_flips=args.num_flips,
        trials=args.trials,
        batch_size=batch_size,
        seed=seed,
    )

    out_path = ROOT / "runs" / "stretch_bit_flips" / "bit_flip_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()