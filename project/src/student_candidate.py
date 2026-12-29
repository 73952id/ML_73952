"""Residual CNN architecture; activation is controlled explicitly by the model registry."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.path=nn.Sequential(nn.Conv2d(cin,cout,3,stride=stride,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(),nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if cin==cout and stride==1 else nn.Sequential(nn.Conv2d(cin,cout,1,stride=stride,bias=False),nn.BatchNorm2d(cout))

    def forward(self,x):return torch.relu(self.path(x)+self.skip(x))


class StudentCNNV2(nn.Module):
    def __init__(self,mean=0.,std=1.):
        super().__init__()
        self.register_buffer('mean',torch.tensor(float(mean)));self.register_buffer('std',torch.tensor(float(std)))
        self.features=nn.Sequential(nn.Conv2d(1,32,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),ResidualBlock(32,32),ResidualBlock(32,64,2),ResidualBlock(64,128,2),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(2048,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,8))

    def forward(self,x):
        n,clips=x.shape[:2]
        x=(x.flatten(0,1)-self.mean)/self.std.clamp_min(1e-6)
        return self.head(self.features(x).reshape(n,clips,2048).mean(1))
