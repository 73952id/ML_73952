"""Dataset setup and spawn-safe DataLoader worker initialization."""
import random
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset


class WorkerMemoryDataset(TensorDataset):
    def __init__(self,*tensors,memory_directory):
        super().__init__(*tensors)
        self.memory_directory = str(memory_directory)
        self.counter = 0
        self.peak = 0

    def note_memory(self):
        import psutil
        info = torch.utils.data.get_worker_info()
        if info is not None:
            self.peak = max(self.peak,psutil.Process().memory_info().rss)
            path = Path(self.memory_directory)/f'worker_{info.id}.json'
            path.write_text(json.dumps(dict(pid=os.getpid(),rss=self.peak)),encoding='utf-8')

    def __getitem__(self,index):
        self.counter += 1
        if self.counter % 1024==1:
            self.note_memory()
        return super().__getitem__(index)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    info = torch.utils.data.get_worker_info()
    if info is not None and isinstance(info.dataset,WorkerMemoryDataset):
        info.dataset.note_memory()


def prepare_data(repository,train_limit=None,val_limit=None,test_limit=None,seed=42):
    from torchvision.datasets import FashionMNIST
    raw = FashionMNIST(str(repository/'data'), train=True, download=False)
    test = FashionMNIST(str(repository/'data'), train=False, download=False)
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(seed))
    def normalize(data):
        return ((data.unsqueeze(1).float()/255-.2860)/.3530).contiguous()
    train_ids = order[:55000][:train_limit]
    val_ids = order[55000:][:val_limit]
    train = TensorDataset(normalize(raw.data[train_ids]), raw.targets[train_ids])
    val = TensorDataset(normalize(raw.data[val_ids]), raw.targets[val_ids])
    test = TensorDataset(normalize(test.data[:test_limit]), test.targets[:test_limit])
    return train,val,test
