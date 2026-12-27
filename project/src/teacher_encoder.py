"""Frozen MERT with the exact preprocessing/pooling verified by the short probe."""
import importlib
import io
import math
import sys
import types

from .teacher_preflight import configure_environment, sha256, REVISION


class Encoder:
    def __init__(self, folder, checksums):
        configure_environment()
        import torch
        from transformers import Wav2Vec2FeatureExtractor
        for name, digest in checksums.items():
            if sha256(folder / name) != digest:
                raise ValueError('Pinned MERT checksum mismatch: ' + name)
        torch.set_num_threads(4)
        torch.manual_seed(42)
        package = types.ModuleType('_pinned_mert_extract')
        package.__path__ = [str(folder)]
        sys.modules[package.__name__] = package
        config_class = importlib.import_module(package.__name__ + '.configuration_MERT').MERTConfig
        model_class = importlib.import_module(package.__name__ + '.modeling_MERT').MERTModel
        config = config_class.from_json_file(str(folder / 'config.json'))
        assert config.hidden_size == 768 and config.num_hidden_layers == 12
        assert config.sample_rate == 24000 and not config.feature_extractor_cqt
        self.model = model_class(config)
        self.model.load_state_dict(torch.load(folder / 'pytorch_model.bin', map_location='cpu', weights_only=True), strict=True)
        self.model.eval().requires_grad_(False)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(str(folder), local_files_only=True)
        assert self.processor.sampling_rate == 24000 and self.processor.do_normalize

    def encode(self, raw):
        import numpy as np
        import torch
        from scipy.signal import resample_poly
        from .audio import sf
        with sf.SoundFile(io.BytesIO(raw)) as audio:
            rate = audio.samplerate
            signal = audio.read(dtype='float32', always_2d=True).mean(axis=1)
        if not len(signal) or not np.isfinite(signal).all():
            raise ValueError('Invalid decoded waveform')
        excerpts = []
        for position in [.1, .5, .9]:
            offset = max(0, int((len(signal) - 5 * rate) * position))
            part = signal[offset:offset + 5 * rate]
            if rate != 24000:
                divisor = math.gcd(rate, 24000)
                part = resample_poly(part, 24000 // divisor, rate // divisor)
            part = np.pad(part[:120000], (0, max(0, 120000 - len(part))))
            excerpts.append(part.astype(np.float32))
        inputs = self.processor(excerpts, sampling_rate=24000, return_tensors='pt', padding=True)
        assert tuple(inputs['input_values'].shape) == (3, 120000)
        assert torch.isfinite(inputs['input_values']).all()
        with torch.inference_mode():
            output = self.model(**inputs, output_hidden_states=True, return_dict=True)
            assert len(output.hidden_states) == 13
            per_clip = torch.stack([layer.mean(1) for layer in output.hidden_states]).mean(0)
            result = per_clip.mean(0).numpy().copy()
        if result.shape != (768,) or not np.isfinite(result).all():
            raise ValueError('Invalid MERT vector')
        return result
