"""ImageJ Brightness/Contrast behaviour for 16-bit planes.

Display ranges are stored as ints rounded with Java's Math.round (floor(x + 0.5), not
Python's banker's round()). The B&C panel keeps the unrounded doubles as its own
working state, like ImageJ's ContrastAdjuster.
"""
import math
from dataclasses import dataclass

import numpy as np

AUTO_THRESHOLD = 5000
NBINS = 256
COUNT_ROWS = 256                         # see _count_values
UNSIGNED16_RANGES = ("Automatic", "8-bit (0-255)", "10-bit (0-1023)", "12-bit (0-4095)",
                     "14-bit (0-16383)", "15-bit (0-32767)", "16-bit (0-65535)")
UNSIGNED16_BITS = (0, 8, 10, 12, 14, 15, 16)
INT_MIN, INT_MAX = -2**31, 2**31 - 1     # a stored display limit is a Java int
PLOT_FEW = 0.001                         # the brightest pixels the B&C plot may leave out (plot_top)
MARK_AT = 0.85                           # ... and how far along that axis Auto's and the display max may be


def java_round(x):
    return int(math.floor(x + 0.5))


def clamp_limit(x):
    """A display limit as a finite number within Java's int range (NaN counts as 0)."""
    if math.isnan(x):
        return 0.0
    return min(max(x, INT_MIN), INT_MAX)


def store_range(lo, hi):
    """How an image stores a display range (ShortProcessor.setMinAndMax rounds to int)."""
    return java_round(clamp_limit(lo)), java_round(clamp_limit(hi))


def fixed_range(bits):
    """Display range for an 'Unsigned 16-bit range' choice of `bits` bits."""
    return 0, 2 ** bits - 1


@dataclass
class Stats:
    histogram: np.ndarray       # 256 bins spanning min..max
    pixel_count: int
    min: float
    max: float
    hist_min: float
    bin_size: float
    counts: np.ndarray = None   # count of each value min..max (int32 unless the plane is huge)


def _count_values(a):
    """np.bincount of the plane. bincount holds the GIL: a large plane is counted COUNT_ROWS
    rows at a time, so the UI thread runs in between when a loader thread computes this."""
    if a.ndim != 2 or a.shape[0] <= COUNT_ROWS or a.dtype.kind != "u" or a.dtype.itemsize > 2:
        return np.bincount(a.ravel())
    full = np.zeros(1 << (8 * a.dtype.itemsize), np.int64)
    for y in range(0, a.shape[0], COUNT_ROWS):
        full += np.bincount(a[y:y + COUNT_ROWS].ravel(), minlength=full.size)
    return full


def plane_stats(plane):
    """ImageJ's raw statistics of a uint16 plane (getRawStatistics): 256-bin histogram etc."""
    a = np.asarray(plane)
    if a.size == 0:
        return Stats(np.zeros(NBINS, np.int64), 0, 0.0, 0.0, 0.0, 0.0, np.zeros(1, np.int64))
    full = _count_values(a)
    nz = np.flatnonzero(full)
    vmin, vmax = int(nz[0]), int(nz[-1])
    counts = full[vmin:vmax + 1]
    if a.size < 2**31:                  # kept with the frame in the cache: half the bytes
        counts = counts.astype(np.int32)
    hist = _histogram(counts, vmin, vmin, vmax)
    return Stats(hist, int(a.size), float(vmin), float(vmax), float(vmin), (vmax - vmin + 1) / NBINS, counts)


def _histogram(counts, first, lo, hi):
    """ShortStatistics' 256 bins over [lo, hi] of the values first, first+1, ... counted in
    `counts`: bin = (int)(scale * (v - lo)) with scale = 1.0 / ((hi - lo + 1) / 256), computed
    in float64 exactly like Java; values outside [lo, hi] are left out."""
    v = first + np.arange(counts.size, dtype=np.float64)
    keep = (v >= lo) & (v <= hi)
    scale = 1.0 / ((hi - lo + 1) / NBINS)
    idx = (scale * (v[keep] - lo)).astype(np.int64)
    np.minimum(idx, NBINS - 1, out=idx)
    return np.bincount(idx, weights=counts[keep], minlength=NBINS).astype(np.int64)


def next_auto_threshold(auto_threshold):
    return AUTO_THRESHOLD if auto_threshold < 10 else auto_threshold // 2


def auto_adjust(stats, auto_threshold):
    """One click of Auto. Returns (new_auto_threshold, (min, max)), or
    (new_auto_threshold, None) when nothing qualifies and the caller must Reset."""
    hist = stats.histogram
    limit = stats.pixel_count // 10
    auto_threshold = next_auto_threshold(auto_threshold)
    threshold = stats.pixel_count // auto_threshold

    def qualifies(i):
        count = int(hist[i])
        return (0 if count > limit else count) > threshold  # bins over 10% are ignored

    hmin = 0
    while not qualifies(hmin) and hmin < 255:
        hmin += 1
    hmax = 255
    while not qualifies(hmax) and hmax > 0:
        hmax -= 1
    if hmax < hmin:
        return auto_threshold, None
    lo = stats.hist_min + hmin * stats.bin_size
    hi = stats.hist_min + hmax * stats.bin_size   # lower edge of bin hmax, as in ImageJ
    if lo == hi:
        lo, hi = stats.min, stats.max
    return auto_threshold, (lo, hi)


def slider_range(default_min, default_max, disp_min, disp_max):
    rng = int(default_max - default_min)
    sr = rng
    if 640 < sr < 1280:
        sr //= 2
    elif sr >= 1280:
        sr //= 5
    sr = min(max(sr, 256), 1024)
    if rng >= 1280 and (disp_max - disp_min) / rng < 0.25:
        sr = int(sr * 1.6666)
    return sr


def plot_top(stats, keep=None):
    """The pixel value at the right end of the B&C plot's x axis, which starts at the plane's
    min. The plane's max, unless the brightest pixels, at most PLOT_FEW of them, stretch the
    axis to more than twice the others' span: then the highest value of the others (256
    values at least: a value per bin), or further, so that the max of a first Auto click on
    the plane and the display max `keep` are at most MARK_AT along the axis, each unless it is
    more than twice as far (e.g. Auto's max on a cluster of hot pixels, or the plane's max
    after Reset: its label then points past the end)."""
    lo, hi = int(stats.min), int(stats.max)
    if stats.pixel_count == 0:
        return hi
    above = stats.pixel_count - np.cumsum(stats.counts, dtype=np.int64)    # pixels above lo + i
    rest = lo + int(np.argmax(above <= PLOT_FEW * stats.pixel_count))
    rest = max(rest, min(lo + NBINS - 1, hi))
    top = rest
    auto = auto_adjust(stats, 0)[1]
    for v in (auto[1] if auto is not None else None, keep):
        if v is not None and lo < v < hi and v - lo <= 2 * (rest - lo):
            top = max(top, min(hi, lo + math.ceil((v - lo) / MARK_AT)))
    return hi if hi - lo <= 2 * (top - lo) else top


def display_histogram(stats, lo, hi):
    """The B&C plot: the plane's 256-bin histogram over [lo, hi] (the slider range, or up to
    plot_top)."""
    if stats is None or stats.pixel_count == 0:
        return np.zeros(NBINS, np.int64)
    if lo == stats.min and hi == stats.max:
        return stats.histogram
    return _histogram(stats.counts, int(stats.min), lo, hi)


def fixed_range_histogram(stats, bits):
    """The B&C plot while an 'Unsigned 16-bit range' of `bits` bits is shown in full (display
    max 2^bits-1): like ImageJ's plotHistogram, StackStatistics with 256 bins over
    [0, 2^bits]. Values above 2^bits are left out; 2^bits itself goes in the last bin."""
    if stats is None or stats.pixel_count == 0:
        return np.zeros(NBINS, np.int64)
    top = 2 ** bits
    v = stats.min + np.arange(stats.counts.size, dtype=np.float64)
    keep = v <= top
    idx = (v[keep] * (1.0 / (top / NBINS))).astype(np.int64)
    np.minimum(idx, NBINS - 1, out=idx)
    return np.bincount(idx, weights=stats.counts[keep], minlength=NBINS).astype(np.int64)


class BrightnessContrast:
    """Working state of the B&C panel: one instance for the panel, as in ImageJ."""

    def __init__(self):
        self.min = self.max = 0.0
        self.default_min = self.default_max = 0.0
        self.slider_range = 256
        self.auto_threshold = 0

    def setup(self, data_min, data_max, disp_min, disp_max):
        """setupNewImage: sliders span the current plane's data range; Auto restarts."""
        self.default_min, self.default_max = float(data_min), float(data_max)
        self.min, self.max = float(disp_min), float(disp_max)
        self.slider_range = slider_range(self.default_min, self.default_max, self.min, self.max)
        self.auto_threshold = 0

    def auto(self, stats):
        """One Auto click. Returns the (min, max) to apply, or None: the caller must Reset."""
        self.auto_threshold, rng = auto_adjust(stats, self.auto_threshold)
        if rng is not None:
            self.min, self.max = rng
        return rng

    def reset(self, lo, hi):
        """Called after the image's display range was reset to (lo, hi)."""
        self.default_min = self.min = float(lo)
        self.default_max = self.max = float(hi)
        self.auto_threshold = 0

    def set_values(self, lo, hi):
        """The Set dialog: ignored (False) unless max >= min."""
        if not hi >= lo:
            return False
        self.min, self.max = float(lo), float(hi)
        return True

    def _value(self, pos):
        return self.default_min + pos * (self.default_max - self.default_min) / (self.slider_range - 1.0)

    def move_min(self, pos):
        self.min = self._value(pos)
        if self.max > self.default_max:
            self.max = self.default_max
        if self.min > self.max:
            self.max = self.min
        return self.min, self.max

    def move_max(self, pos):
        self.max = self._value(pos)
        if self.min < self.default_min:
            self.min = self.default_min
        if self.max < self.min:
            self.min = self.max
        return self.min, self.max

    def move_brightness(self, pos):
        sr = self.slider_range
        center = self.default_min + (self.default_max - self.default_min) * ((sr - pos) / sr)
        width = self.max - self.min
        self.min, self.max = center - width / 2.0, center + width / 2.0
        return self.min, self.max

    def move_contrast(self, pos):
        sr = self.slider_range
        center = self.min + (self.max - self.min) / 2.0
        rng = self.default_max - self.default_min
        mid = float(sr // 2)
        slope = pos / mid if pos <= mid else mid / (sr - pos)
        if slope > 0.0:
            self.min, self.max = center - (0.5 * rng) / slope, center + (0.5 * rng) / slope
        return self.min, self.max

    def scale_down(self, v):
        span = self.default_max - self.default_min
        if span == 0:
            return 0
        v = min(max(v, self.default_min), self.default_max)
        return int((v - self.default_min) * (self.slider_range - 1.0) / span)

    def positions(self):
        """(min, max, brightness, contrast) slider positions, clamped to 0..sliderRange-1."""
        sr = self.slider_range
        span = self.default_max - self.default_min
        width = self.max - self.min
        level = self.min + width / 2.0
        if span == 0:  # Java: +-Infinity (or NaN at level == min) before the int cast
            bright = sr - 1 if level < self.default_min else 0
        else:
            bright = int((1.0 - (level - self.default_min) / span) * sr)
        mid = float(sr // 2)
        if width <= 0:
            contrast = sr if span > 0 else 0
        else:
            c = (span / width) * mid
            contrast = int(sr - (width / span) * mid if c > mid else c)
        clamp = lambda p: min(max(p, 0), sr - 1)  # noqa: E731
        return (self.scale_down(self.min), self.scale_down(self.max), clamp(bright), clamp(contrast))
