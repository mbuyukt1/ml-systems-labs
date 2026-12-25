import torch.nn as nn


class SpatialConvolutionalModel(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv_stage = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.linear_head = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        return self.linear_head(self.conv_stage(x))