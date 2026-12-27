"""Metrics and validation-only selective threshold selection."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def validate_predictions(probabilities, labels):
    if probabilities.ndim != 2 or probabilities.shape != (len(labels), 8) or len(labels) == 0:
        raise ValueError('Expected nonempty N-by-8 probabilities and N labels')
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError('Invalid probabilities')
    if not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Probabilities must sum to one')
    if not np.isin(labels, np.arange(8)).all():
        raise ValueError('Invalid genre labels')

def metrics(probabilities, labels, threshold):
    validate_predictions(probabilities, labels)
    pred = probabilities.argmax(1)
    accepted = probabilities.max(1) >= threshold
    n = int(accepted.sum())
    precision = float((pred[accepted] == labels[accepted]).mean()) if n else None
    return dict(accuracy=float(accuracy_score(labels, pred)), macro_f1=float(f1_score(labels, pred, labels=np.arange(8), average='macro', zero_division=0)), accepted=n, total=len(labels), coverage=float(accepted.mean()), accuracy_among_accepted=precision, target_met=bool(n and precision >= 0.8 and (accepted.mean() >= 0.5)))

def choose_threshold(probabilities, labels):
    validate_predictions(probabilities, labels)
    confidence = probabilities.max(1)
    order = np.argsort(-confidence, kind='stable')
    c = confidence[order]
    n = np.arange(1, len(labels) + 1)
    p = np.cumsum(probabilities.argmax(1)[order] == labels[order]) / n
    z = 1.96
    lower = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    boundary = np.r_[c[:-1] != c[1:], True]
    eligible = np.flatnonzero((lower >= 0.8) & (n >= 40) & boundary)
    return float(c[eligible[-1]]) if len(eligible) else 1.01
