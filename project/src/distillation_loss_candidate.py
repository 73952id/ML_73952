"""Proposed training-label-aware KD correction; not used in any fitted model."""
import torch
from torch.nn import functional as F


def teacher_correct_only_kd(logits,teacher_logits,labels):
    teacher_logits=teacher_logits.detach()
    reliable=teacher_logits.argmax(1).eq(labels)
    hard=F.cross_entropy(logits,labels,label_smoothing=.05,reduction='none')
    soft=F.kl_div(F.log_softmax(logits/4.,1),F.softmax(teacher_logits/4.,1),reduction='none').sum(1)*16.
    return torch.where(reliable,.5*hard+.5*soft,hard).mean()
