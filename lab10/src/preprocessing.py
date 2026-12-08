"""Input contract matching the Fashion-MNIST model from Labs 07/08."""
import numpy as np

MEAN, STD = .2860, .3530
LOWER, UPPER = -MEAN / STD, (1 - MEAN) / STD


def validate_normalized(image):
    try:
        raw = np.asarray(image)
    except (ValueError, TypeError) as error:
        raise ValueError('image must be a rectangular 28x28 numeric array') from error
    if raw.shape != (28, 28):
        raise ValueError(f'image must have shape 28x28; received {raw.shape}')
    if raw.dtype.kind not in 'fiu':
        raise ValueError('image values must be numeric, not strings or booleans')
    if isinstance(image, list) and any(isinstance(v, (bool, str)) for row in image for v in row):
        raise ValueError('image values must be numeric, not strings or booleans')
    with np.errstate(over='ignore', invalid='ignore'):
        array = raw.astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError('image values must be finite float32 numbers')
    if array.min() < LOWER - 1e-6 or array.max() > UPPER + 1e-6:
        raise ValueError(f'normalized image values must be in [{LOWER:.6f}, {UPPER:.6f}]')
    return np.ascontiguousarray(array[None, None])


def normalize_uint8(image):
    raw = np.asarray(image)
    if raw.shape != (28, 28) or raw.dtype.kind not in 'fiu':
        raise ValueError('raw image must be a numeric 28x28 array')
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 255 or (raw % 1 != 0).any():
        raise ValueError('raw pixels must be integers between 0 and 255')
    return (raw.astype(np.float32) / np.float32(255) - np.float32(MEAN)) / np.float32(STD)
