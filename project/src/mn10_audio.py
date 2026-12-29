"""Preprocessing for the pretrained EfficientAT backbone (32 kHz, 64 mel bands)."""
import io
import math
from time import perf_counter

import numpy as np
import torch
from scipy.signal import resample_poly

from .audio import sf

POSITIONS = [.1, .5, .9]


def waveforms(source):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with sf.SoundFile(source) as audio:
        rate = audio.samplerate
        signal = audio.read(dtype='float32', always_2d=True).mean(axis=1)
    if not len(signal) or not np.isfinite(signal).all():
        raise ValueError('The file has no finite audio samples.')
    values = []
    for position in POSITIONS:
        start = max(0, int((len(signal) - 5 * rate) * position))
        part = signal[start:start + 5 * rate]
        if rate != 32000:
            divisor = math.gcd(rate, 32000)
            part = resample_poly(part, 32000 // divisor, rate // divisor)
        part = np.pad(part[:160000], (0, max(0, 160000 - len(part))))
        values.append(part.astype(np.float32))
    return torch.from_numpy(np.stack(values))


def mel_transform(n_mels=64):
    from .vendor.efficientat.models.preprocess import AugmentMelSTFT
    return AugmentMelSTFT(n_mels=n_mels,fmax=15000).eval()


def prepare(source, transform):
    start = perf_counter()
    samples = waveforms(source)
    decoded = perf_counter()
    with torch.inference_mode():
        batch = transform(samples).unsqueeze(1)
    return batch, {'audio_loading_ms': (decoded-start)*1000,
                   'spectrogram_ms': (perf_counter()-decoded)*1000}
