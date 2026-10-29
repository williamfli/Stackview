"""Synthetic 16-bit test planes whose ImageJ B&C results were measured on ij-1.54p.jar.
Pixel order does not matter for any of the checks."""
import numpy as np


def image_a():
    """100x100, values 1000..3559 (binSize 10): a tent-shaped histogram plus a background
    spike in bin 20 that exceeds the 10% limit."""
    counts = [1] * 256
    for k in range(256):
        extra = 85 - (130 - k) if k <= 130 else 85 - 2 * (k - 130)
        if extra > 0:
            counts[k] += extra
    counts[20] = 0
    counts[20] = 10000 - sum(counts)
    vals = []
    for k, n in enumerate(counts):
        v = 1000 if k == 0 else 3559 if k == 255 else 1000 + 10 * k + 5
        vals += [v] * n
    return np.array(vals, np.uint16).reshape(100, 100), counts


def image_b():
    """64x128, values 0..999 (binSize 3.90625): fractional bin edges exercise Math.round."""
    counts = [0] * 256
    for k in range(16, 80):
        counts[k] = 2 + (k - 16) // 2
    for k in range(80, 200):
        counts[k] = 33
    for k in range(200, 209):
        counts[k] = 33 - 3 * (k - 200)
    counts[0] = counts[255] = 1
    counts[128] = 0
    counts[128] = 8192 - sum(counts)
    first = {}
    for v in range(1000):
        first.setdefault(min(int(v * (1.0 / (1000.0 / 256))), 255), v)
    vals = []
    for k, n in enumerate(counts):
        if n:
            vals += [999 if k == 255 else first[k]] * n
    return np.array(vals, np.uint16).reshape(64, 128), counts


def image_c():
    return np.full((32, 32), 777, np.uint16)


def image_d():
    return np.array([0] * 50 + [1000] * 45 + [500] * 5, np.uint16).reshape(10, 10)


def image_e():
    return np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], np.uint16)
