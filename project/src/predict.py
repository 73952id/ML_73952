"""Load the saved CPU model and suggest a genre for a local audio file."""
import argparse
import json
from time import perf_counter

import torch

from .audio import ROOT, prepare, load_segment, spectrogram


class Predictor:
    def __init__(self, variant=None, hardening=False):
        torch.set_num_threads(2)
        self.config = json.loads((ROOT / 'results' / 'model_config.json').read_text(encoding='utf-8'))
        self.hardening = None
        if hardening:
            self.hardening = json.loads((ROOT / 'results/hardening/selection.json').read_text())
        if variant is not None:
            settings = self.config.get('variants', {}).get(variant)
            if settings is None:
                raise ValueError(f'No saved variant: {variant}')
            self.config = dict(self.config, **settings, selected_variant=variant)
        if self.config.get('selected_variant') == 'int8':
            if 'fbgemm' not in torch.backends.quantized.supported_engines:
                raise RuntimeError('The selected INT8 model requires fbgemm on Intel/AMD CPU.')
            torch.backends.quantized.engine = 'fbgemm'
        artifact = self.config.get('artifact', 'results/genre_cnn.pt')
        self.model = torch.jit.load(str(ROOT / artifact), map_location='cpu').eval()
        with torch.inference_mode():
            for _ in range(20):
                self.model(torch.zeros(1, 1, 64, 216))

    def predict(self, path):
        start = perf_counter()
        if self.config.get('aggregation') == 'mean3':
            decode_ms = 0.; mel_ms = 0.; features = []
            for position in self.config['positions']:
                tick = perf_counter(); signal = load_segment(path, position)
                if self.hardening and self.hardening['chosen_strategy'] == 'rms':
                    reference = self.hardening['reference_training_rms']
                    gain = min(10., reference / max(float(signal.square().mean().sqrt()), 1e-6))
                    signal = (signal * gain).clamp(-1, 1)
                decoded = perf_counter(); features.append(spectrogram(signal))
                decode_ms += 1000 * (decoded - tick)
                mel_ms += 1000 * (perf_counter() - decoded)
            batch = torch.stack(features)
            timing = {'audio_loading_ms': decode_ms, 'spectrogram_ms': mel_ms}
        else:
            feature, timing = prepare(path)
            batch = feature.unsqueeze(0)
        forward_start = perf_counter()
        with torch.inference_mode():
            probabilities = self.model(batch).softmax(1).mean(0)
        timing['forward_ms'] = 1000 * (perf_counter() - forward_start)
        confidence, index = probabilities.max(0)
        value = float(confidence)
        result = {'suggested_genre': self.config['genres'][int(index)], 'confidence': value,
                  'status': 'auto_tag' if value >= self.config['threshold'] else 'needs_review',
                  'threshold': self.config['threshold'],
                  'scores': dict(zip(self.config['genres'], probabilities.tolist())), **timing}
        result['total_ms'] = 1000 * (perf_counter() - start)
        if self.hardening:
            # The original confidence threshold was calibrated without this
            # preprocessing. Keep hardened predictions subject to review.
            result['status'] = 'needs_review'
            result['hardening'] = self.hardening['chosen_strategy']
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--variant', choices=['fp32','int8'])
    parser.add_argument('--hardening', action='store_true', help='Use validation-selected robust preprocessing; manual review required')
    args = parser.parse_args()
    print(json.dumps(Predictor(args.variant, hardening=args.hardening).predict(args.audio), indent=2))
