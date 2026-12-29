"""Build frozen-prefix maps from authorized encrypted train/validation audio only."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from .data import ROOT, manifest
from .teacher_shards import validate_catalog
from .runner_preflight import download
from .mn10_student import MN10Student, PRETRAINED_URL, PRETRAINED_SHA256
from .mn10_audio import waveforms, mel_transform


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    from nacl.secret import SecretBox
    out = ROOT / 'results/student_mn10_distillation'
    folder = ROOT / 'data/student_mn10_distillation'
    out.mkdir(exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    if (out / 'prefix_complete.json').exists():
        raise RuntimeError('Prefix preparation already completed; inspect rather than overwrite')
    token = os.environ.pop('GITHUB_TOKEN')
    box = SecretBox(base64.b64decode(os.environ.pop('PROJECT_MERT_DATA_KEY')))
    catalog = json.loads((ROOT / 'teacher_inputs/catalog.json').read_text())
    full_manifest = manifest()
    parts = validate_catalog(catalog, full_manifest)
    frame = full_manifest.query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    assert len(frame) == 7194
    indices = {int(track): i for i, track in enumerate(frame.track_id)}
    weights = folder / 'pretrained.pt'
    download(PRETRAINED_URL, weights)
    if sha256(weights) != PRETRAINED_SHA256:
        raise ValueError('Pretrained model digest mismatch')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = MN10Student(weights).eval()
    mel = mel_transform(64).eval()
    cache = np.lib.format.open_memmap(folder / 'prefix_maps.npy', mode='w+', dtype=np.float32, shape=(7194, 3, 160, 2, 16))
    done = np.zeros(7194, dtype=bool)
    started = time.perf_counter()
    receipts = []
    for name in catalog['extract_ids']:
        part = parts[name]
        assert part['split'] in ['training', 'validation']
        encrypted = folder / (name + '.encrypted')
        download(part['asset_api_url'], encrypted, token)
        if encrypted.stat().st_size != part['encrypted_bytes'] or sha256(encrypted) != part['encrypted_sha256']:
            raise ValueError('Encrypted audio digest mismatch')
        plain = box.decrypt(encrypted.read_bytes())
        if hashlib.sha256(plain).hexdigest() != part['archive_sha256']:
            raise ValueError('Authorized audio archive digest mismatch')
        with zipfile.ZipFile(io.BytesIO(plain)) as archive, torch.inference_mode():
            if set(archive.namelist()) != set(part['members']):
                raise ValueError('Unexpected audio members')
            for number, (track, member) in enumerate(zip(part['track_ids'], part['members']), 1):
                assert member == f'fma_small/{track//1000:03d}/{track:06d}.mp3'
                index = indices[track]
                if done[index]:
                    raise ValueError('Duplicate training/validation track')
                samples = waveforms(archive.read(member))
                x = mel(samples).unsqueeze(1)
                if x.shape != (3, 1, 64, 500):
                    raise ValueError('MN10 input shape mismatch')
                if part['split'] == 'training' and not (folder / 'training_example_mel.npy').exists():
                    np.save(folder / 'training_example_mel.npy', x.unsqueeze(0).numpy())
                    (out / 'training_example.json').write_text(json.dumps({'track_id': track, 'split': 'training'}) + '\n')
                value = model.prefix(x).numpy()
                if value.shape != (3, 160, 2, 16) or not np.isfinite(value).all():
                    raise ValueError('Invalid frozen-prefix activations')
                cache[index] = value
                done[index] = True
                if number % 100 == 0:
                    print('MN10 prefix', name, number, '/', len(part['track_ids']), flush=True)
        del plain
        encrypted.unlink()
        cache.flush()
        receipts.append({'shard': name, 'split': part['split'], 'tracks': len(part['track_ids']),
            'authorized_archive_sha256': part['archive_sha256']})
        (out / 'prefix_progress.json').write_text(json.dumps({'completed': int(done.sum()), 'total': 7194,
            'test_processed': False, 'cnn_training_started': False, 'parts': receipts}, indent=2) + '\n')
        print('MN10 prefix complete part', name, int(done.sum()), '/7194', flush=True)
    assert done.all()
    del cache
    np.save(folder / 'track_ids.npy', frame.track_id.to_numpy())
    report = {'status': 'complete', 'tracks': 7194, 'training': 6394, 'validation': 800,
        'shape': [7194, 3, 160, 2, 16], 'dtype': 'float32', 'pretrained_sha256': PRETRAINED_SHA256,
        'prefix_maps_sha256': sha256(folder / 'prefix_maps.npy'), 'parts': receipts,
        'manifest_identity_sha256': catalog['manifest_identity_sha256'],
        'producer_source_sha256': {name: sha256(ROOT / 'src' / name) for name in ['mn10_audio.py', 'mn10_student.py', 'mn10_prepare.py']},
        'github_run_id': os.environ.get('GITHUB_RUN_ID'), 'github_sha': os.environ.get('GITHUB_SHA'),
        'seconds': time.perf_counter() - started, 'test_processed': False,
        'storage': 'runner-local ignored cache; not published or uploaded as plaintext'}
    (out / 'prefix_complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print('MN10 frozen-prefix cache ready; no fit or test performed', flush=True)


if __name__ == '__main__':
    main()
