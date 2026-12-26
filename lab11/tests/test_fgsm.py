from pathlib import Path
import sys
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fgsm import fgsm_attack


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(28 * 28, 10)

    def forward(self, x):
        return self.fc(self.flatten(x))


def test_fgsm_attack_linf_bound():
    model = _TinyNet()
    x = torch.rand(4, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3])
    epsilon = 0.1
    adv = fgsm_attack(model, x, y, epsilon=epsilon)
    assert adv.shape == x.shape
    assert torch.isfinite(adv).all()
    assert torch.max(torch.abs(adv - x)).item() <= epsilon + 1e-6