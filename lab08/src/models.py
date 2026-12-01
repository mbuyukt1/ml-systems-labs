import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub

class CompactMNISTCNN(nn.Module):
    """
    Compact 2-Layer CNN for MNIST (28x28 grayscale -> 10 classes).
    Includes QuantStub/DeQuantStub and explicit fuse_model() for clean static quantization.
    """
    def __init__(self, c1: int = 16, c2: int = 32, fc_dim: int = 64):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1, bias=True)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28 -> 14x14

        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=True)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14 -> 7x7

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c2 * 7 * 7, fc_dim)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(fc_dim, 10)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x

    def fuse_model(self):
        torch.ao.quantization.fuse_modules(
            self,
            [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]],
            inplace=True
        )
