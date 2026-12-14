"""Per-request JSONL logging and nonoverlapping input-mean KS windows."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading

import numpy as np
from scipy.stats import ks_2samp


def now():
    return datetime.now(timezone.utc).isoformat()


class RequestMonitor:
    def __init__(self, directory, reference, window_size=100):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.reference = np.asarray(reference, dtype=np.float64)
        if self.reference.ndim != 1 or len(self.reference) < 20 or not np.isfinite(self.reference).all():
            raise ValueError('Reference must contain at least 20 finite per-image means.')
        self.window_size = window_size
        self.recent = deque(maxlen=window_size)
        self.valid_requests = 0
        self.lock = threading.Lock()

    def append(self, filename, record):
        with self.lock:
            with (self.directory / filename).open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')

    def observe(self, image_mean):
        with self.lock:
            self.recent.append(float(image_mean))
            self.valid_requests += 1
            if len(self.recent) < self.window_size or self.valid_requests % self.window_size:
                return None
            result = ks_2samp(self.reference, np.asarray(self.recent), alternative='two-sided', method='auto')
            event = {'time': now(), 'feature': 'normalized_image_mean', 'test': 'two-sided KS',
                     'reference_size': len(self.reference), 'window_size': self.window_size,
                     'window_end_request': self.valid_requests, 'statistic': float(result.statistic),
                     'p_value': float(result.pvalue), 'threshold': .01, 'alert': bool(result.pvalue < .01)}
        if event['alert']:
            self.append('alerts.jsonl', event)
        return event
