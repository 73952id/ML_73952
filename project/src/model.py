"""One compact CNN, three excerpts, one genre distribution per track."""
import torch
from torch import nn

class GenreCNN(nn.Module):

    def __init__(self, mean=0.0, std=1.0):
        super().__init__()
        self.register_buffer('mean', torch.tensor(float(mean)))
        self.register_buffer('std', torch.tensor(float(std)))
        self.features = nn.Sequential(nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 8))

    def forward(self, x):
        batch, segments = x.shape[:2]
        z = (x.flatten(0, 1) - self.mean) / self.std.clamp_min(1e-06)
        z = self.features(z).reshape(batch, segments, 512).mean(1)
        return self.head(z)
