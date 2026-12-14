"""Small CNN; train-only normalization is saved inside the model."""
import torch
from torch import nn


class GenreCNN(nn.Module):
    def __init__(self, mean=0.0, std=1.0, classes=8):
        super().__init__()
        self.register_buffer('mean', torch.tensor(float(mean)))
        self.register_buffer('std', torch.tensor(float(std)))
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(64, classes)

    def forward(self, x):
        return self.classifier(self.features((x - self.mean) / self.std.clamp_min(1e-6)))


class NormalizedNetwork(nn.Module):
    """Keep normalization FP32 while allowing an INT8 feature/classifier graph."""
    def __init__(self, network, mean, std):
        super().__init__()
        self.network=network
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32).reshape(1,1,64,1))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32).reshape(1,1,64,1))

    def normalize(self,x):
        return (x-self.mean)/self.std.clamp_min(1e-6)

    def forward(self,x):
        return self.network(self.normalize(x))


class FullGenreCNN(NormalizedNetwork):
    """Frequency-aware small CNN; fixed before full test-set evaluation."""
    def __init__(self,mean,std,classes=8):
        network=nn.Sequential(
            nn.Conv2d(1,24,5,stride=(1,2),padding=2),nn.BatchNorm2d(24),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(24,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(48,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Dropout(.3),
            nn.Linear(64*4*4,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,classes))
        super().__init__(network,mean,std)
