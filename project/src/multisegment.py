"""Independent three-segment experiment; production results remain unchanged."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from .audio import ROOT, load_segment, spectrogram
from .full_train import quality, choose_threshold, train_stats, augment, loader
from .pilot_train import selective
from .model import FullGenreCNN
from .quantize import static_int8

OUT = ROOT / 'results/multisegment'
POSITIONS = [0.1, 0.5, 0.9]


class Clips(Dataset):
    def __init__(self, features, indices, labels, mode='random'):
        self.features, self.indices, self.labels, self.mode = features, indices, labels, mode

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        segment = (i % 3 if self.mode == 'all' else
                   int(torch.randint(3, ()).item()) if self.mode == 'random' else 1)
        return torch.from_numpy(self.features[self.indices[i], segment].copy()), int(self.labels[i])


def probabilities(model, data, mode):
    values = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(data), 32):
            ids = data.indices[start:start + 32]
            x = torch.from_numpy(np.array(data.features[ids], copy=True))
            if mode == 'center':
                p = model(x[:, 1]).softmax(1)
            else:
                p = model(x.flatten(0, 1)).softmax(1).reshape(len(ids), 3, 8).mean(1)
            values.append(p.numpy())
    return np.concatenate(values)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT / 'results/manifest_full.csv')
    genres = sorted(frame.genre.unique())
    features = np.lib.format.open_memmap(ROOT / 'data/multisegment.npy', mode='w+',
                                         dtype='float32', shape=(len(frame), 3, 1, 64, 216))
    valid, excluded = [], []
    for i, row in enumerate(frame.itertuples()):
        try:
            for j, position in enumerate(POSITIONS):
                feature = spectrogram(load_segment(ROOT / row.path, position)).numpy()
                if not np.isfinite(feature).all():
                    raise ValueError('Non-finite spectrogram')
                features[i, j] = feature
            valid.append(i)
        except (RuntimeError, ValueError, OSError) as error:
            excluded.append({'track_id': row.track_id, 'reason': str(error)})
        if (i + 1) % 100 == 0:
            features.flush(); print('Prepared', i + 1, '/', len(frame), flush=True)
    features.flush()
    frame['cache_index'] = np.arange(len(frame))
    frame = frame.iloc[valid].copy()
    frame.to_csv(OUT / 'manifest.csv', index=False)
    save('excluded_tracks.json', excluded)
    datasets = {}
    for split in ['training', 'validation', 'test']:
        rows = frame.loc[frame.split == split]
        datasets[split] = Clips(features, rows.cache_index.to_numpy(),
                                np.array([genres.index(g) for g in rows.genre]))
    train, val, test = [datasets[s] for s in ['training', 'validation', 'test']]
    # Fit normalization using all three segments of training tracks only.
    normalization = Clips(features, np.repeat(train.indices, 3), np.repeat(train.labels, 3), mode='all')
    mean, std = train_stats(normalization)
    model = FullGenreCNN(mean, std)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=.5)
    best, best_epoch, state, history = -1., 0, None, []
    for epoch in range(1, 41):
        if best_epoch and epoch - best_epoch > 10:
            break
        model.train(); total = 0.
        for x, y in DataLoader(train, batch_size=32, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model.network(augment(model.normalize(x))), y)
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(y)
        scores = {mode: quality(probabilities(model, val, mode), val.labels) for mode in ['center', 'mean3']}
        score = max(s['macro_f1'] for s in scores.values())
        scheduler.step(score)
        if score > best:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        row = {'epoch': epoch, 'train_loss': total / len(train), 'validation': scores}
        history.append(row); save('history.json', history); print(json.dumps(row), flush=True)
    model.load_state_dict(state); model.eval()
    calibration = Clips(features, train.indices[:500], train.labels[:500], mode='center')
    quantized = static_int8(model, loader(calibration, batch=16))
    models = {'fp32': model, 'int8': quantized}
    decisions = []
    for variant, network in models.items():
        torch.jit.script(network).save(str(OUT / (variant + '.pt')))
        for mode in ['center', 'mean3']:
            probs = probabilities(network, val, mode)
            threshold = choose_threshold(probs, val.labels)
            decisions.append({'variant': variant, 'mode': mode, 'threshold': threshold,
                              **quality(probs, val.labels), **selective(probs, val.labels, threshold)})
    # Choose only on validation: prefer meeting the target, then macro-F1.
    selected = max(decisions, key=lambda d: (d['target_met'], d['macro_f1']))
    save('selection.json', {'candidates': decisions, 'selected': selected, 'best_epoch': best_epoch,
                           'positions': POSITIONS, 'test_used_for_selection': False,
                           'frozen_before_test_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                           'test_caveat': 'Official test has already been inspected in prior experiments; it is not a fresh holdout.'})
    probs = probabilities(models[selected['variant']], test, selected['mode'])
    save('test_metrics.json', {**quality(probs, test.labels),
                              **selective(probs, test.labels, selected['threshold']),
                              'note': 'No production replacement until local deployment measurements and review.'})
    predictions = frame.loc[frame.split == 'test'].copy()
    predictions['predicted_genre'] = [genres[i] for i in probs.argmax(1)]
    predictions['confidence'] = probs.max(1)
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    save('complete.json', {'completed_utc': pd.Timestamp.now(tz='UTC').isoformat()})


if __name__ == '__main__':
    main()
