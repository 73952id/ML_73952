"""Same three verified baseline mel inputs; no test rows are extracted."""
import io
import torch
from .audio import load_segment,spectrogram


class SpectrogramEncoder:
    def __init__(self):
        torch.set_num_threads(4)

    def encode(self,raw):
        result=torch.stack([spectrogram(load_segment(io.BytesIO(raw),p)) for p in [.1,.5,.9]])
        assert tuple(result.shape)==(3,1,64,216) and torch.isfinite(result).all()
        return result.numpy()
