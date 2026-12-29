"""Train-only feature matching without changing the deployed residual CNN."""
import torch
from torch.nn import functional as F


def teacher_clip_features(layers, layer_logits):
    if layers.ndim != 4 or tuple(layers.shape[1:]) != (3, 13, 768):
        raise ValueError('Expected tracks x3 clips x13 layers x768 features')
    with torch.no_grad():
        normalized = F.layer_norm(layers, (768,))
        return (normalized * layer_logits.detach().softmax(0)[None, None, :, None]).sum(2)


def forward_with_features(student, x):
    if x.ndim != 5 or tuple(x.shape[1:]) != (3, 1, 64, 216):
        raise ValueError('Expected tracks x3 clips x1 channel x64 bands x216 frames')
    n, clips = x.shape[:2]
    normalized = (x.flatten(0, 1) - student.mean) / student.std.clamp_min(1e-6)
    features = student.features(normalized).reshape(n, clips, 2048)
    return student.head(features.mean(1)), features


def feature_loss(projected, target):
    if projected.shape != target.shape or projected.ndim != 3 or projected.shape[1:] != (3, 768):
        raise ValueError('Expected aligned per-clip features: tracks x3 x768')
    return (1.0 - F.cosine_similarity(projected, target.detach(), dim=-1, eps=1e-8)).mean()
