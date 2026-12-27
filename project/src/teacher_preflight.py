"""CPU compatibility and runtime check on three training tracks, not model fitting."""
import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import types
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/teacher'
REVISION = '11578f29d5e7d7630ffa613f850abe1dbcd6141b'
WEIGHT_SHA256 = 'a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def configure_environment():
    """Keep optional imports and all possible caches inside this project."""
    sys.path.insert(0, str(ROOT / '.runtime/teacher_lib'))
    os.environ['HF_HOME'] = str(ROOT / 'data/mert95/hf_cache')
    os.environ['HF_MODULES_CACHE'] = str(ROOT / 'data/mert95/hf_modules')
    os.environ['TRANSFORMERS_CACHE'] = str(ROOT / 'data/mert95/hf_cache')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=Path('C:/Users/maria/Downloads/fma_small.zip'))
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'data/mert95')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--synthetic', action='store_true', help='Use generated noise tensors; never open user audio')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    if not OUT.is_relative_to(ROOT):
        raise ValueError('Preflight output must stay inside project/')
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'preflight.json').exists():
        print('Completed technical preflight preserved; no automatic repeat.')
        return
    configure_environment()
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor
    from .audio import sf
    from .data import manifest

    torch.set_num_threads(4)
    torch.manual_seed(42)
    model_dir = args.model_dir.resolve()
    info = json.loads((model_dir / 'model_info.json').read_text())
    assert info['sha'] == REVISION
    assert sha256(model_dir / 'pytorch_model.bin') == WEIGHT_SHA256
    assert (model_dir / 'pytorch_model.bin').stat().st_size == 377552987
    baseline_paths = [p for p in [ROOT / 'results/model.pt', ROOT / 'results/config.json', ROOT / 'manifest.csv'] if p.exists()]
    baseline_before = {str(p.relative_to(ROOT)): sha256(p) for p in baseline_paths}
    frame = manifest()
    if args.synthetic:
        import pandas as pd
        tracks = pd.DataFrame({'track_id':[1,2,3], 'split':['synthetic']*3})
    else:
        tracks = frame.loc[frame.split == 'training'].sample(n=3, random_state=42).sort_values('track_id')
        assert len(tracks) == 3 and tracks.split.eq('training').all()
    tracks.to_csv(OUT / 'preflight_tracks.csv', index=False)
    write('preflight_provenance.json', {
        'model': 'm-a-p/MERT-v1-95M', 'revision': REVISION,
        'source': 'https://huggingface.co/m-a-p/MERT-v1-95M',
        'license': 'CC-BY-NC-4.0; retain attribution and noncommercial conditions',
        'files_sha256': {name: sha256(model_dir / name) for name in
                         ['modeling_MERT.py', 'configuration_MERT.py', 'config.json',
                          'preprocessor_config.json', 'pytorch_model.bin']},
        'implementation_review': 'Pinned files inspected before local import; model definitions and library imports; no code or example audio downloaded at inference',
        'weight_loading': 'torch.load(map_location=cpu, weights_only=True), strict state-dict loading',
        'dependencies': {name: importlib.metadata.version(name) for name in
                         ['torch', 'transformers', 'huggingface_hub', 'tokenizers', 'safetensors', 'numpy']},
    })

    # Import the two inspected local modules, without trust_remote_code downloads.
    package = types.ModuleType('_pinned_mert_preflight')
    package.__path__ = [str(model_dir)]
    sys.modules[package.__name__] = package
    config_class = importlib.import_module(package.__name__ + '.configuration_MERT').MERTConfig
    model_class = importlib.import_module(package.__name__ + '.modeling_MERT').MERTModel
    start = time.perf_counter()
    config = config_class.from_json_file(str(model_dir / 'config.json'))
    assert config.hidden_size == 768 and config.num_hidden_layers == 12
    assert config.sample_rate == 24000 and not config.feature_extractor_cqt
    model = model_class(config)
    state = torch.load(model_dir / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().requires_grad_(False)
    load_seconds = time.perf_counter() - start
    processor = Wav2Vec2FeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    assert processor.sampling_rate == 24000 and processor.do_normalize
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    synthetic_rng = np.random.default_rng(42)
    def prepare_track(row, archive):
        start = time.perf_counter()
        if args.synthetic:
            excerpts = synthetic_rng.normal(0,.1,(3,120000)).astype(np.float32)
            inputs = processor(list(excerpts), sampling_rate=24000, return_tensors='pt', padding=True)
            assert tuple(inputs['input_values'].shape)==(3,120000) and torch.isfinite(inputs['input_values']).all()
            return inputs, time.perf_counter()-start, 24000
        track = int(row.track_id)
        raw = archive.read(f'fma_small/{track // 1000:03d}/{track:06d}.mp3')
        with sf.SoundFile(io.BytesIO(raw)) as audio:
            rate = audio.samplerate
            signal = audio.read(dtype='float32', always_2d=True).mean(axis=1)
        assert len(signal) and np.isfinite(signal).all()
        excerpts = []
        for position in [.1, .5, .9]:
            offset = max(0, int((len(signal) - 5 * rate) * position))
            part = signal[offset:offset + 5 * rate]
            if rate != 24000:
                divisor = math.gcd(rate, 24000)
                part = resample_poly(part, 24000 // divisor, rate // divisor)
            part = np.pad(part[:120000], (0, max(0, 120000 - len(part))))
            excerpts.append(part.astype(np.float32))
        inputs = processor(excerpts, sampling_rate=24000, return_tensors='pt', padding=True)
        assert tuple(inputs['input_values'].shape) == (3, 120000)
        assert torch.isfinite(inputs['input_values']).all()
        return inputs, time.perf_counter() - start, rate

    def encode(inputs):
        output = model(**inputs, output_hidden_states=True, return_dict=True)
        assert len(output.hidden_states) == 13
        shape = list(output.hidden_states[0].shape)
        assert shape[0] == 3 and shape[2] == 768
        # Fixed equal layer average; never choose layers using these tracks.
        per_clip = torch.stack([layer.mean(1) for layer in output.hidden_states]).mean(0)
        assert tuple(per_clip.shape) == (3, 768) and torch.isfinite(per_clip).all()
        return per_clip.mean(0).numpy().copy(), shape

    measurements = []
    embeddings = []
    with contextlib.ExitStack() as stack, torch.inference_mode():
        archive = None if args.synthetic else stack.enter_context(zipfile.ZipFile(args.archive))
        first_inputs, _, _ = prepare_track(next(tracks.itertuples()), archive)
        start = time.perf_counter()
        encode(first_inputs)
        warmup_seconds = time.perf_counter() - start
        for row in tracks.itertuples():
            inputs, prep_seconds, rate = prepare_track(row, archive)
            durations, repeated = [], []
            for _ in range(3):
                start = time.perf_counter()
                vector, shape = encode(inputs)
                durations.append(time.perf_counter() - start)
                repeated.append(vector)
            for vector in repeated[1:]:
                np.testing.assert_allclose(vector, repeated[0], atol=1e-5, rtol=1e-4)
            difference = max(float(np.max(np.abs(vector - repeated[0]))) for vector in repeated[1:])
            embeddings.append(repeated[0])
            measurement = dict(track_id=int(row.track_id), split='synthetic' if args.synthetic else 'training', original_sample_rate=int(rate),
                               input_shape=[3, 120000], hidden_state_shape=shape,
                               output_shape=[768], preparation_seconds=prep_seconds,
                               inference_seconds=durations, median_inference_seconds=float(np.median(durations)),
                               repeat_max_absolute_difference=difference)
            measurements.append(measurement)
            print('Track', json.dumps(measurement), flush=True)
    assert baseline_before == {str(p.relative_to(ROOT)): sha256(p) for p in baseline_paths}
    np.save(ROOT / ('data/mert95/synthetic_preflight_embeddings.npy' if args.synthetic else 'data/mert95/preflight_embeddings.npy'), np.stack(embeddings))
    pd = importlib.import_module('psutil')
    process_memory = pd.Process().memory_info()
    median_model = float(np.median([m['median_inference_seconds'] for m in measurements]))
    median_prep = float(np.median([m['preparation_seconds'] for m in measurements]))
    seconds_per_track = median_model + median_prep
    result = dict(status='passed', input_kind='synthetic_noise_no_user_audio' if args.synthetic else 'user_training_audio',
                  baseline_files_checked=list(baseline_before), model='m-a-p/MERT-v1-95M', revision=REVISION,
                  device='cpu', threads=4, torch_version=torch.__version__, python_version=platform.python_version(),
                  parameters=parameter_count, model_file_bytes=(model_dir / 'pytorch_model.bin').stat().st_size,
                  load_seconds=load_seconds, warmup_calls=1, warmup_seconds=warmup_seconds,
                  tracks=measurements, median_model_seconds_per_track=median_model,
                  median_preparation_seconds_per_track=median_prep,
                  approximate_training_validation_hours=seconds_per_track * 7194 / 3600,
                  approximate_all_splits_hours=seconds_per_track * 7994 / 3600,
                  pooled_feature_cache_bytes=7994 * 768 * 4,
                  process_rss_bytes=process_memory.rss,
                  process_peak_working_set_bytes=getattr(process_memory, 'peak_wset', None),
                  estimates_caveat='Only three training tracks and three repeats each; extrapolation, not a latency p95 or guaranteed full-run duration. Excludes classifier fitting, storage overhead, long-run thermal effects and model download.',
                  baseline_unchanged=True, weights_frozen=True, training_performed=False,
                  validation_scored=False, test_scored=False, genre_quality_measured=False)
    write('preflight.json', result)
    protocol = json.loads((ROOT / 'results/teacher/protocol.json').read_text())
    protocol['technical_preflight']['status'] = 'synthetic_passed' if args.synthetic else 'passed'
    protocol['status'] = 'synthetic_preflight_passed_quality_not_run' if args.synthetic else 'technical_preflight_passed_quality_not_run'
    protocol['teacher_downloaded'] = True
    write('protocol.json', protocol)
    print('PREFLIGHT', json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        OUT.mkdir(exist_ok=True)
        write('preflight_failure.json', {'status': 'failed', 'error': repr(error),
                                         'training_performed': False, 'test_scored': False})
        raise
