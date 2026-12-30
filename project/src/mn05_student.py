"""Single MN05 student with the same three native 64-band inputs as MN10."""
import hashlib
import torch
from torch import nn
from .vendor.efficientat.models.mn.model import get_model, pretrained_models
from .mn10_qat import prepare, convert

WEIGHTS_URL = pretrained_models['mn05_as']
WEIGHTS_SHA = '97f00bb717ce957dbdf60c26d4de8b161dd7c2593fbe6424859fad7e5569fd7f'


class Student(nn.Module):
    def __init__(self, path):
        super().__init__()
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA:
            raise ValueError('Unexpected MN05 checkpoint')
        net = get_model(width_mult=.5, input_dim_f=64, input_dim_t=500)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.prefix = net.features[:14]
        self.tail = net.features[14:]
        self.head = nn.Sequential(nn.LayerNorm(480), nn.Linear(480,128), nn.ReLU(),
                                  nn.Dropout(.25), nn.Linear(128,8))

    def forward(self, x):
        n, clips = x.shape[:2]
        features = self.tail(self.prefix(x.flatten(0, 1).contiguous(memory_format=torch.channels_last)))
        return self.head(features.mean((-2,-1)).reshape(n, clips, 480).mean(1))
