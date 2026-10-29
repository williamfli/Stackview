"""Pixel values -> 8-bit display indices -> RGB, as ImageJ draws 16-bit and composite images."""
from functools import lru_cache

import numpy as np

GRAY_LUT = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)


def lut_from_color(color):
    """LUT.createLutFromColor: entry i = int(i * component / 255.0). Shape (256, 3) uint8."""
    i = np.arange(256, dtype=np.float64)[:, None]
    return (i * np.asarray(color, dtype=np.float64)[None, :] / 255.0).astype(np.uint8)


def _int_index(v, lo, hi):
    """ShortProcessor.create8BitImage with int display limits lo, hi (v: int64 array)."""
    scale = 256.0 / (hi - lo + 1)
    d = np.maximum(v - lo, 0)
    return np.minimum(np.floor(d * scale + 0.5), 255).astype(np.uint8)


@lru_cache(maxsize=64)
def _value_table(lo, hi):
    """Value -> index table (65536 entries) for a uint16 plane and int limits; kept, as a
    z step draws with the same limits again."""
    t = _int_index(np.arange(65536, dtype=np.int64), lo, hi)
    t.flags.writeable = False
    return t


@lru_cache(maxsize=64)
def _component_table(lo, hi, value):
    """Value -> one colour component (`value` of 255) of a channel's LUT colour."""
    t = (np.arange(256) * value / 255.0).astype(np.uint8)[_value_table(lo, hi)]
    t.flags.writeable = False
    return t


def index8(plane, lo, hi):
    """Map a uint16 plane to 8-bit LUT indices with display range [lo, hi] (hi >= lo)."""
    a = np.asarray(plane)
    return _value_table(int(lo), int(hi))[a]


def composite_sum(planes, ranges, colors):
    """Composite 'Sum' projection: each channel's LUT colour (index8 through
    lut_from_color) is added per component, clamped to 255. Returns (H, W, 3) uint8.
    Works per colour component straight from the raw values, which is much faster
    than gathering (H, W, 3) LUT entries."""
    shape = np.asarray(planes[0]).shape
    out = np.empty(shape + (3,), np.uint8)
    for k in range(3):
        acc = None
        for plane, (lo, hi), color in zip(planes, ranges, colors):
            if color[k] == 0:
                continue
            v = _component_table(int(lo), int(hi), int(color[k]))[np.asarray(plane)]
            if acc is None:
                acc = v
            else:
                acc = acc.astype(np.uint16) if acc.dtype == np.uint8 else acc
                acc += v
        if acc is None:
            out[..., k] = 0
        else:
            out[..., k] = acc if acc.dtype == np.uint8 else np.minimum(acc, 255)
    return out
