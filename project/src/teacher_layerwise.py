"""Task-trainable layer aggregation; preparation only, no fitted teacher yet."""
import torch
from torch import nn
from .teacher_encoder import Encoder


class LayerEncoder(Encoder):
    def encode_layers(self, raw):
        captured=[]
        def capture(module,args,output):
            captured.append(torch.stack([layer.mean(1) for layer in output.hidden_states],dim=1).detach().numpy().copy())
        handle=self.model.register_forward_hook(capture)
        try:
            # Reuse the verified waveform preparation and one frozen forward pass.
            super().encode(raw)
        finally:
            handle.remove()
        assert len(captured)==1 and captured[0].shape==(3,13,768)
        return captured[0]


class LayerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_logits=nn.Parameter(torch.zeros(13))
        self.classifier=nn.Sequential(nn.Linear(768,128),nn.ReLU(),nn.Dropout(.5),nn.Linear(128,8))

    def forward(self, x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(3,13,768):
            raise ValueError('Expected tracks x3 excerpts x13 layers x768 features')
        normalized=nn.functional.layer_norm(x,(768,))
        clips=(normalized*self.layer_logits.softmax(0)[None,None,:,None]).sum(2)
        return self.classifier(clips).mean(1)
