"""Pretrained MN10 student with a frozen prefix and trainable final modules."""
import hashlib
import torch
from torch import nn
from .vendor.efficientat.models.mn.model import get_model

PRETRAINED_SHA256 = '50d004a4d0bb2dc7bad63a9196b6117f4a3df528b3e8ffd7ec4350cf4a9fbf5c'
PRETRAINED_URL = 'https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mels_64_mAP_461.pt'


class MN10Student(nn.Module):
    def __init__(self, pretrained_path):
        super().__init__()
        if hashlib.sha256(pretrained_path.read_bytes()).hexdigest() != PRETRAINED_SHA256:
            raise ValueError('Pretrained MN10 checksum mismatch')
        original = get_model(width_mult=1., input_dim_f=64, input_dim_t=500)
        original.load_state_dict(torch.load(pretrained_path, map_location='cpu', weights_only=True), strict=True)
        self.prefix = original.features[:14]
        self.tail = original.features[14:]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, 128), nn.ReLU(), nn.Dropout(.25), nn.Linear(128, 8))
        self.prefix.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.prefix.eval()
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def from_maps(self, maps):
        n, clips = maps.shape[:2]
        features = self.pool(self.tail(maps.flatten(0, 1))).flatten(1).reshape(n, clips, 960)
        return self.head(features.mean(1)), features

    def forward(self, x):
        n, clips = x.shape[:2]
        maps = self.prefix(x.flatten(0, 1))
        return self.from_maps(maps.reshape(n, clips, 160, 2, 16))[0]
