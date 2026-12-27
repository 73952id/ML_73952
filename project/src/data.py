"""Official split validation, cached inputs and artist-balanced sampling."""
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .audio import ROOT, load_segment, spectrogram
GENRES = ['Electronic', 'Experimental', 'Folk', 'Hip-Hop', 'Instrumental', 'International', 'Pop', 'Rock']

def validate(frame):
    if not frame.track_id.is_unique:
        raise ValueError('Duplicate track IDs')
    if not set(frame.split) <= {'training', 'validation', 'test'}:
        raise ValueError('Unknown split')
    if not set(frame.genre) <= set(GENRES):
        raise ValueError('Unknown genre')
    artists = {s: set(frame.loc[frame.split == s, 'artist_id']) for s in ['training', 'validation', 'test']}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        if artists[a] & artists[b]:
            raise ValueError('Artist leakage')
    if frame[['artist_id', 'genre', 'track_id']].isna().any().any():
        raise ValueError('Missing identity')

def manifest():
    frame = pd.read_csv(ROOT / 'manifest.csv')
    validate(frame)
    return frame

def cache_path():
    config = ROOT / 'data/cache.json'
    if config.exists():
        return ROOT / json.loads(config.read_text())['features']
    legacy = ROOT / 'data/refinement/config.json'
    if legacy.exists():
        metadata = json.loads(legacy.read_text())
        cached = pd.read_csv(ROOT / metadata['manifest'])
        expected = manifest()
        columns = ['track_id', 'genre', 'split', 'artist_id', 'cache_index']
        if not cached[columns].equals(expected[columns]):
            raise ValueError('Cached track mapping differs from manifest')
        return ROOT / metadata['features'].replace(chr(92), '/')
    raise FileNotFoundError('Prepare local audio with python -m project.src.data ARCHIVE')

class Features(Dataset):

    def __init__(self, frame, path=None):
        self.frame = frame.reset_index(drop=True)
        self.values = np.load(path or cache_path(), mmap_mode='r')
        if self.values.shape[1:] != (3, 1, 64, 216):
            raise ValueError('Wrong spectrogram cache shape')

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return (torch.from_numpy(np.array(self.values[int(row.cache_index)], copy=True)), GENRES.index(row.genre))

def sampling_weights(frame):
    if not frame.split.eq('training').all():
        raise ValueError('Sampling is training-only')
    n = frame.groupby(['genre', 'artist_id']).track_id.transform('size')
    artists = frame.groupby('genre').artist_id.transform('nunique')
    return torch.tensor((1 / (n * artists)).to_numpy(), dtype=torch.double)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive')
    args = parser.parse_args()
    frame = manifest()
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    size = int(frame.cache_index.max()) + 1
    target = folder / 'spectrograms.npy'
    state = folder / 'spectrogram_status.npy'
    if target.exists():
        values = np.load(target, mmap_mode='r+')
        done = np.load(state, mmap_mode='r+')
    else:
        values = np.lib.format.open_memmap(target, mode='w+', dtype='float32', shape=(size, 3, 1, 64, 216))
        done = np.lib.format.open_memmap(state, mode='w+', dtype='bool', shape=(size,))
        done[:] = False
    with zipfile.ZipFile(args.archive) as archive:
        for number, row in enumerate(frame.itertuples(), 1):
            index = int(row.cache_index)
            if done[index]:
                continue
            track = int(row.track_id)
            content = archive.read(f'fma_small/{track // 1000:03d}/{track:06d}.mp3')
            values[index] = torch.stack([spectrogram(load_segment(io.BytesIO(content), p)) for p in [0.1, 0.5, 0.9]]).numpy()
            done[index] = True
            if number % 100 == 0:
                values.flush()
                done.flush()
                print(number, flush=True)
    values.flush()
    done.flush()
    (folder / 'cache.json').write_text(json.dumps({'features': 'data/spectrograms.npy'}))
if __name__ == '__main__':
    main()
