"""The hyperstack layout of a movie when it opens: from HAL's settings file (<basename>.xml
next to the movie) or, failing that, guessed from per-frame pixel statistics.

HAL writes the settings when the film stops. In a "Hardware Z Scan" the focus lock steps
through focuslock/hardware_z_scan/z_offsets, one value per frame, each z repeated once per
colour of the shutter sequence: runs of k equal values mean c = k channels, channel fastest
(ImageJ's xyczt). The z waveform repeats, so a movie of m * len(z_offsets) frames holds m
z stacks. The colours are named in the shutter file's name (shutter_750_647_488_s40.xml).
"""
import math
import ntpath
import os
import re
from dataclasses import dataclass, field

import numpy as np

HZS_MODE = "hardware z scan"
MAX_XML_BYTES = 1 << 20              # HAL's settings files are ~6 KB
MAX_Z_VALUES = 1_000_000             # a z_offsets range that expands beyond this is rejected
MAX_C = 8                            # largest channel count looked for in pixel values
SAMPLE_FRAMES = 24                   # frames read for the pixel guess (3 periods of MAX_C)
MIN_PERIODS = 3                      # a period p is tested only when the sample holds >= 3p frames
MIN_ROWS = 4                         # sampled frames with data needed for any guess
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
F_MIN = 12.0                         # pooled F (lag-p within variance) of the chosen c
# ... and its channels must differ by >= 15 % in some quantile: real colour channels differ by
# >= 23 % (750/647 of the dax set; 46 % in the 3-colour movies), one colour stepping through
# a few z (a time series of short z stacks) by up to ~13 %
EFFECT_MIN = 0.15
DIVISOR_RATIO = 0.5                  # prefer a divisor d of the winner when F(d) >= 0.5 F(winner)
SUB_TARGET = 256                     # frame_features uses about 256 x 256 pixels of a frame


# ---------------------------------------------------------------- HAL settings (.xml)
def preload():
    """Import the XML parser that read_settings needs (~30 ms on the lab PC), on a background
    thread: the window is drawn without it, and the first movie opened does not wait for it."""
    import xml.etree.ElementTree  # noqa: F401


def settings_path(movie_path):
    """<basename>.xml next to a movie: X.dax -> X.xml, X.zarr (the store folder) -> X.xml,
    and a store folder without the .zarr suffix -> <folder>.xml beside it."""
    p = os.path.abspath(movie_path).rstrip("\\/")
    base, ext = os.path.splitext(p)
    if ext.lower() in (".dax", ".zarr", ".inf"):
        p = base
    return p + ".xml"


@dataclass
class HalSettings:
    path: str
    lock_mode: str = None            # acquisition/lock_mode, e.g. "Hardware Z Scan"
    z_offsets: np.ndarray = None     # focuslock/hardware_z_scan/z_offsets, expanded like HAL
    z_error: str = None              # why z_offsets could not be read
    shutters: str = None             # illumination/shutters (path on the scope PC)
    auto_shutters: bool = True       # film/auto_shutters; False: the shutter sequence did not run
    error: str = None                # why the file cannot be used (damaged, not HAL's, ...)


def _text(root, *paths):
    for p in paths:
        el = root.find(p)
        if el is not None:
            return (el.text or "").strip()
    return None


def parse_z_offsets(text):
    """HAL's HardwareZScanLockMode.interpret_z_offsets_string: comma-separated values, each
    a number or 'start:end:step[:repeat]' (numpy.arange, each value repeated `repeat`
    times). Raises ValueError for anything HAL itself would choke on."""
    vals = []
    for s in text.split(","):
        if ":" in s:
            parts = s.split(":")
            if len(parts) not in (3, 4):
                raise ValueError(f"bad range {s!r}")
            start, end, step = float(parts[0]), float(parts[1]), float(parts[2])
            if step == 0 or not np.isfinite([start, end, step]).all():
                raise ValueError(f"bad range {s!r}")
            repeat = int(parts[3]) if len(parts) == 4 else 1
            if not 1 <= repeat <= 1000:
                raise ValueError(f"bad repeat in {s!r}")
            if len(vals) + max(0, math.ceil((end - start) / step)) * repeat > MAX_Z_VALUES:
                raise ValueError("too many values")      # checked before anything is allocated
            a = np.arange(start, end, step)
            if len(parts) == 4:
                a = a[np.arange(0, len(a), 1.0 / repeat).astype(int)]
            vals.extend(a.tolist())
        else:
            vals.append(float(s))          # '' (e.g. a trailing comma) raises, as in HAL
        if len(vals) > MAX_Z_VALUES:
            raise ValueError("too many values")
    return np.asarray(vals, dtype=np.float64)


def read_settings(movie_path):
    """HalSettings from the movie's <basename>.xml, or None when there is no such file. A file
    that cannot be read or is not a HAL settings file (e.g. cut short by an interrupted copy)
    gives HalSettings with `error` set. Never raises. Tags that are missing stay None."""
    import xml.etree.ElementTree as ET     # (not needed to draw the window: see preload)
    path = settings_path(movie_path)
    s = HalSettings(path)
    try:
        if os.path.getsize(path) > MAX_XML_BYTES:
            s.error = f"larger than {MAX_XML_BYTES >> 20} MB, not a HAL settings file"
            return s
        with open(path, "rb") as f:
            data = f.read(MAX_XML_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as e:
        s.error = e.strerror or str(e)
        return s
    try:
        root = ET.fromstring(data)         # honours encoding="ISO-8859-1" in the declaration
    except (ET.ParseError, ValueError) as e:
        s.error = str(e) or type(e).__name__
        return s
    if root.tag != "settings":
        s.error = f"not a HAL settings file (root <{root.tag}>)"
        return s
    s.lock_mode = _text(root, "acquisition/lock_mode", ".//lock_mode")
    s.shutters = _text(root, "illumination/shutters", ".//shutters") or None
    s.auto_shutters = (_text(root, "film/auto_shutters") or "true").lower() not in ("false", "0")   # as HAL
    z = _text(root, "focuslock/hardware_z_scan/z_offsets", ".//hardware_z_scan/z_offsets")
    if z:
        try:
            s.z_offsets = parse_z_offsets(z)
        except (ValueError, OverflowError, MemoryError) as e:
            s.z_error = f"z_offsets unreadable ({e})"
    return s


def run_lengths(values, tol=1e-9):
    """Lengths of the runs of equal consecutive values."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return []
    change = np.flatnonzero(np.abs(np.diff(v)) > tol) + 1
    edges = np.concatenate(([0], change, [v.size]))
    return np.diff(edges).tolist()


_WAVE = re.compile(r"^[3-9]\d\d$")


def shutter_frames(shutters):
    """The frames of one step named by the shutter file's NAME, e.g.
    ...\\shutter_750_647_488_s40.xml -> ['750', '647', '488'], or None when the name does not
    tell them. 'empty' names a dark frame (shutter_empty_750_647_488_s24.xml = 4 frames per
    step). Any other word ('bleach', 'new', 's13' between wavelengths, ...) -> None."""
    if not shutters:
        return None
    name = ntpath.basename(shutters.replace("/", "\\"))      # a Windows path from the scope PC
    stem = re.sub(r"(?i)\.xml$", "", name).lower()
    tokens = re.split(r"[_\-\s]+", stem)
    if not tokens or tokens[0] not in ("shutter", "shutters"):
        return None
    tokens = tokens[1:]
    if tokens and re.fullmatch(r"s\d+", tokens[-1]):          # steps count, e.g. s40
        tokens = tokens[:-1]
    if not tokens or not all(_WAVE.match(t) or t == "empty" for t in tokens):
        return None
    return tokens


def shutter_channel_names(shutters, c):
    """shutter_frames when they are exactly c, else None."""
    names = shutter_frames(shutters)
    return names if names is not None and len(names) == c else None


def settings_names(s, c):
    """Channel names from the settings' shutter file name, when c > 1 and the shutter
    sequence ran (film/auto_shutters is not False)."""
    if s is None or c < 2 or not s.auto_shutters:
        return None
    return shutter_channel_names(s.shutters, c)


@dataclass
class Layout:
    c: int = 1
    z: int = 1
    t: int = 1
    names: list = None                # channel names (len c) or None -> C1..Cn
    source: str = "hal"               # 'hal', 'pixels', 'merlin' (a MERlin mosaic) or 'tiff' (the file's own)
    note: str = ""                    # a problem worth a status-bar note ('' = none)
    detail: dict = field(default_factory=dict)
    order: int = 0                    # the file's frame order (hyperstack.ORDERS): 0 = channel fastest
    shown: tuple = None               # the channels drawn at first (indices), None = all
    colors: tuple = None              # their colours (one per channel), None = ImageJ's defaults

    @property
    def is_hyperstack(self):
        return self.c > 1 or self.t > 1

    def describe(self):
        """Status-bar text, e.g. 'HAL settings: 3 channels (750/647/488), 40 z'. A plain stack
        says what was found and why it is not split into channels."""
        head = {"hal": "HAL settings", "merlin": "MERlin mosaic", "tiff": "TIFF"}.get(self.source,
                                                                                    "Guessed from pixel values")
        if not self.is_hyperstack:
            k = self.detail.get("k" if self.source == "hal" else "guess", 1)
            if k <= 1:
                return f"{head}: {'1 frame per z step' if self.source == 'hal' else '1 channel'}"
            if self.source == "hal":
                return f"{head}: {k} frames per z step, {self.z} frames (not whole z steps): plain stack"
            return f"{head}: {k} channels ({self.z} frames is not a multiple: plain stack)"
        parts = [f"{self.c} channel{'s' if self.c > 1 else ''}"
                 + (f" ({'/'.join(self.names)})" if self.names else "")]
        if self.z > 1 or self.t == 1:
            parts.append(f"{self.z} z")
        if self.t > 1:
            parts.append(f"{self.t} t")
        return f"{head}: " + ", ".join(parts)


def layout_from_settings(s, n_frames):
    """(Layout, "") from HAL settings, or (None, reason) when they do not describe a z scan
    of this movie and the pixel guess should run. A movie that is not a whole number of the
    settings' z steps keeps the plain stack (a Layout with a note; no pixel guess)."""
    if s is None:
        return None, "no HAL settings file"
    if s.error:
        return None, f"{ntpath.basename(s.path)} could not be read: {s.error}"
    if s.lock_mode is None:
        return None, "the HAL settings name no lock mode"
    if s.lock_mode.strip().lower() != HZS_MODE:
        return None, f"lock mode '{s.lock_mode}' (not a hardware z scan)"
    if s.z_error:
        return None, s.z_error
    if s.z_offsets is None or s.z_offsets.size == 0:
        return None, "z_offsets empty"
    runs = run_lengths(s.z_offsets)
    if len(runs) < 2:                  # one z position only: the runs do not tell the colours
        return None, "z_offsets hold a single z position"
    k = runs[0]
    if any(r != k for r in runs):
        return None, f"z steps of unequal length ({_runs_text(runs)})"
    # the k frames of a z step are k colours only if the shutter sequence ran (HAL sends the
    # z waveform either way) and, when its file name tells the colours, it names k of them
    if k > 1 and not s.auto_shutters:
        return None, f"the shutter sequence did not run (film/auto_shutters off); {k} frames per z step"
    named = shutter_frames(s.shutters)
    if k > 1 and named is not None and len(named) != k:
        return None, f"the shutter file names {len(named)} colours, the z steps hold {k} frames"
    L = s.z_offsets.size
    n = n_frames
    note = ""
    if n % k and n % L:                # stopped in the middle of a z step, or damaged
        return Layout(1, n, 1, None, "hal", f"{n} frames is not a multiple of the {k} frames per z step "
                      "of the HAL settings: showing the plain stack.", {"k": k, "L": L}), ""
    if n == L:
        c, z, t = k, L // k, 1
    elif n < L:                        # stopped early: whole z steps only
        c, z, t = k, n // k, 1
        note = f"Only {n} of the {L} z-scan frames are in the image stack (acquisition stopped early?)."
    elif n % L == 0:                   # HAL's z waveform repeats: one z stack per L frames
        c, z, t = k, L // k, n // L
    else:
        c, z, t = k, n // k, 1
        note = f"{n} frames is not a whole number of {L}-frame z scans; shown as one z series."
    return Layout(c, z, t, settings_names(s, c), "hal", note, {"k": k, "L": L}), ""


def _runs_text(runs):
    out = ",".join(str(r) for r in runs[:8])
    return out + (",..." if len(runs) > 8 else "")


# ---------------------------------------------------------------- pixel statistics
def can_guess(n_frames):
    """Whether a pixel guess can test any period (the sample must hold >= MIN_PERIODS * 2)."""
    return n_frames >= MIN_PERIODS * 2


def sample_frames(n_frames, count=SAMPLE_FRAMES):
    """The contiguous block of frames read for the guess: `count` frames centred on the
    middle of the movie. It holds the middle-z planes of any c <= MAX_C, so the frames read
    for it are the ones shown (and auto-contrasted) first."""
    count = min(count, n_frames)
    start = max(0, min(n_frames - count, n_frames // 2 - count // 2))
    return range(start, start + count)


def _quantile_ranks(n):
    return [min(n - 1, int(q * (n - 1) + 0.5)) for q in QUANTILES]


def frame_features(plane):
    """log(1 + quantile) of a subsampled plane: QUANTILES of about SUB_TARGET^2 pixels.
    None for a constant plane (a missing zarr chunk reads as all fill value)."""
    a = np.asarray(plane)
    sy = max(1, a.shape[0] // SUB_TARGET)
    sx = max(1, a.shape[1] // SUB_TARGET)
    v = a[::sy, ::sx].ravel()
    if v.size == 0 or v.min() == v.max():
        return None
    k = _quantile_ranks(v.size)
    part = np.partition(v, k)
    return np.log1p(part[k].astype(np.float64))


def stats_features(stats):
    """frame_features of a whole plane from its B&C statistics (the count of every value),
    without another pass over the pixels. None for a constant plane."""
    if stats is None or stats.pixel_count == 0 or stats.min == stats.max:
        return None
    cum = np.cumsum(stats.counts)
    idx = np.searchsorted(cum, _quantile_ranks(stats.pixel_count), side="right")
    return np.log1p(stats.min + idx.astype(np.float64))


def _period_score(xs, x, ok, p):
    """(F, effect) of period p. F: one-way ANOVA of the rows grouped by index mod p, pooled
    over the standardized features, with the within-class variance taken from lag-p
    differences (x[i+p] - x[i]) so that slow drift does not count against a real period.
    effect: the largest spread of the class means in any feature, as a fraction."""
    n = len(xs)
    g = np.arange(n) % p
    m = xs[ok].mean(axis=0)
    b = 0.0
    means = []
    for k in range(p):
        sel = ok & (g == k)
        if sel.sum() < 2:
            return None
        mk = xs[sel].mean(axis=0)
        b += sel.sum() * float(((mk - m) ** 2).sum())
        means.append(x[sel].mean(axis=0))
    pairs = ok[p:] & ok[:-p]
    dof = int(pairs.sum())
    if dof < 2:
        return None
    w = 0.5 * float(((xs[p:] - xs[:-p])[pairs] ** 2).sum())
    f = (b / (p - 1)) / (w / dof) if w > 0 else (np.inf if b > 0 else 0.0)
    means = np.array(means)
    effect = float(np.expm1((means.max(axis=0) - means.min(axis=0)).max()))
    return f, effect


def infer_channels(rows, f_min=F_MIN, effect_min=EFFECT_MIN, max_c=MAX_C):
    """Number of interleaved channels in consecutive frames, from their features (None for
    a frame that was blank or unreadable). Returns (c, scores) with scores {p: (F, effect)}.
    Of the periods p in 2..max_c (tested only when there are >= MIN_PERIODS * p rows) with
    F >= f_min, the one with the largest F wins; then a proper divisor d of it wins instead
    when F(d) >= DIVISOR_RATIO * F(winner) (a multiple of the true period only beats it by
    chance, never by much). Only then must the pick have effect >= effect_min, else c = 1:
    a multiple's effect is never below its divisor's, so testing it first would let a
    multiple win when the true period falls just short.
    c is None (undetermined) when fewer than MIN_ROWS rows hold data, or when no period
    passes but the rows (with data) are too few to test a period of 3, the usual colour
    count."""
    n = len(rows)
    d = len(QUANTILES)
    x = np.array([np.full(d, np.nan) if r is None else r for r in rows], dtype=np.float64).reshape(n, d)
    ok = ~np.isnan(x).any(axis=1)
    if ok.sum() < MIN_ROWS:
        return None, {}
    sd = x[ok].std(axis=0)
    sd[sd == 0] = 1.0
    xs = (x - x[ok].mean(axis=0)) / sd
    xs[~ok] = 0.0
    scores = {}
    for p in range(2, max_c + 1):
        if n < MIN_PERIODS * p:
            break
        s = _period_score(xs, x, ok, p)
        if s is not None:
            scores[p] = s
    passing = [p for p, (f, e) in scores.items() if f >= f_min]
    if not passing:
        return (1 if 3 in scores else None), scores
    best = max(passing, key=lambda p: scores[p][0])
    changed = True
    while changed:
        changed = False
        for q in range(2, best):
            if best % q == 0 and q in scores and scores[q][0] >= DIVISOR_RATIO * scores[best][0]:
                best, changed = q, True
                break
    return (best if scores[best][1] >= effect_min else 1), scores


def layout_from_pixels(c, n_frames, settings=None):
    """The Layout for a pixel guess of c channels in an n_frames movie: c channels, the rest
    on z, or on t when the HAL settings say the focus did not step (a lock mode other than a
    hardware z scan). settings: the HAL settings that did not describe the z scan; they give
    names only when they are not a hardware z scan: one whose z_offsets were rejected
    (unequal steps, e.g. a lead-in frame) does not say which colour frame 0 is."""
    if c <= 1:
        return Layout(1, n_frames, 1, None, "pixels", "", {"guess": c})
    if n_frames % c:
        return Layout(1, n_frames, 1, None, "pixels",
                      f"Pixel values suggest {c} channels, but {n_frames} frames is not a "
                      f"multiple of {c}: showing the plain stack.", {"guess": c})
    mode = (settings.lock_mode or "").strip().lower() if settings is not None and not settings.error else ""
    names = None if mode == HZS_MODE else settings_names(settings, c)
    if mode and mode != HZS_MODE:     # e.g. 'Always On': one focus, so the frames are time points
        return Layout(c, 1, n_frames // c, names, "pixels", "", {"guess": c})
    return Layout(c, n_frames // c, 1, names, "pixels", "", {"guess": c})
