r"""MERlin decoding results (a MERFISH experiment analysed by MERlin): what the folder holds,
its decoded transcripts, and where they lie on the image shown. No Qt here.

A MERlin output folder is told by positions.csv and a barcode export in it:

    <experiment>\
        positions.csv                       stage position of every FOV, in microns
        microscope_parameters.json          microns_per_pixel, flip/transpose flags
        codebook_<n>_<name>.csv             barcode -> gene, one row a barcode (its id: the row)
        ExportBarcodes\barcodes.csv         the decoded transcripts (MERlin), or
        ExportBarcodes_CB<n>\barcodes.csv   ... one export per codebook (ExprtBarcodes_CB<n> too)
        GenerateMosaic\images\mosaic.tif    the stitched overview, every data channel and z
        GenerateMosaic\micron_to_mosaic_pixel_transform.csv
        CellPoseSegment\segmentation_label\segmentation_label_<fov>.npy   cell masks (z, y, x), or
        CellPoseSegment\images\segmented_mask<fov>.tif

The image shown is the mosaic; its transform takes a transcript's global position (microns,
as MERlin exported it: never recomputed here) to mosaic pixels. Without a mosaic the
transcripts are drawn on a blank image of the experiment's extent.

How a FOV's own pixels (a transcript's x, y; a cell mask) lie in the world is not taken
from the flip/transpose flags: it is fitted to the transcripts themselves, which carry both
their FOV pixel and their global position (fit_fov_affine).

Nothing is ever written in the experiment's folder. The transcripts, parsed once (a 200 MB
barcodes.csv takes ~20 s from the NAS), are kept in a cache folder on this PC
(cache_dir), keyed by the csv's path, size and modification time."""
import colorsys
import csv
import glob
import hashlib
import io
import json
import math
import ntpath
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .io_dax import open_shared

CACHE_VERSION = 3
BLOCK = 16 << 20                       # barcodes.csv is parsed in blocks of this size
MAX_Z_VALUES = 512                     # more distinct global_z than this: z is continuous (no z filter)
GRID_CELLS = 128                       # the image's longer side in grid cells (see Spots)
EXPORT_DIR = re.compile(r"(?:.*Barcodes)(?:_CB(?P<index>\d+))?$", re.IGNORECASE)
CODEBOOK = re.compile(r"codebook_(?P<index>\d+)", re.IGNORECASE)
BLANK = re.compile(r"blank|notarget|control", re.IGNORECASE)
ALIASES = {                            # a column of barcodes.csv -> the names it goes by
    "barcode_id": ("barcode_id", "barcodeid", "barcode_index", "id"),
    "gx": ("global_x", "global_x_um", "x_global"),
    "gy": ("global_y", "global_y_um", "y_global"),
    "gz": ("global_z", "global_z_um", "z_global"),
    "x": ("x", "local_x", "x_pixel", "xpix"),
    "y": ("y", "local_y", "y_pixel", "ypix"),
    "fov": ("fov", "fov_id", "fovid", "field_of_view"),
}
REQUIRED = ("barcode_id", "gx", "gy")


class MerfishError(ValueError):
    pass


# Small linear algebra written out: numpy's own (matmul, numpy.linalg) goes through MKL here,
# whose threading layer kills the process unless MKL_THREADING_LAYER was set before numpy was
# first imported (stackview/__init__ does that, but another program importing this may not).
def det2(m):
    return float(m[0][0] * m[1][1] - m[0][1] * m[1][0])


def affine_inverse(t):
    """The inverse of a 3x3 affine transform [[a, b, tx], [c, d, ty], [0, 0, 1]]."""
    a, b, tx = (float(v) for v in t[0])
    c, d, ty = (float(v) for v in t[1])
    det = a * d - b * c
    return np.array([[d / det, -b / det, (b * ty - d * tx) / det],
                     [-c / det, a / det, (c * tx - a * ty) / det],
                     [0.0, 0.0, 1.0]])


def _solve3(m, v):
    """x with m @ x = v for a 3x3 m (Cramer's rule); None when m is singular."""
    def det3(q):
        return (q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0])
                + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]))
    m = [[float(x) for x in row] for row in m]
    d = det3(m)
    scale = max(abs(x) for row in m for x in row) ** 3
    if not math.isfinite(d) or abs(d) <= 1e-12 * scale:
        return None
    out = []
    for k in range(3):
        q = [row[:] for row in m]
        for i in range(3):
            q[i][k] = float(v[i])
        out.append(det3(q) / d)
    return out


def cache_dir():
    """Where parsed transcripts are kept: beside the settings when STACKVIEW_CONFIG_DIR says
    where those are (tests), else in the local (not roaming) application data."""
    d = os.environ.get("STACKVIEW_CONFIG_DIR")
    if d:
        return os.path.join(d, "merfish_cache")
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "StackView", "merfish_cache")


# ------------------------------------------------------------------------------- discovery
def barcode_exports(root):
    r"""[(codebook index or None, ...\barcodes.csv)] of the exports in an experiment folder:
    ExportBarcodes (every codebook in one) and Export...Barcodes_CB<n>."""
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for name in names:
        m = EXPORT_DIR.fullmatch(name)
        if not m or not name.lower().startswith(("export", "exprt")):
            continue
        path = os.path.join(root, name, "barcodes.csv")
        if os.path.isfile(path):
            out.append((int(m.group("index")) if m.group("index") else None, path))
    return out


def is_experiment(path):
    """Whether a folder is a MERlin output with decoded transcripts (a few quick requests)."""
    try:
        return (os.path.isdir(path) and os.path.isfile(os.path.join(path, "positions.csv"))
                and bool(barcode_exports(path)))
    except (OSError, ValueError):
        return False


def find_root(path, levels=3):
    r"""The MERlin output folder that `path` is or lies in (up to `levels` folders up: its
    mosaic is ...\GenerateMosaic\images\mosaic.tif), or None."""
    p = os.path.abspath(path)
    for _ in range(levels + 1):
        if is_experiment(p):
            return p
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    return None


def _read_text(path, limit=64 << 20):
    with open_shared(path) as f:
        return f.read(limit).decode("utf-8", "replace")


def read_positions(path):
    """(n, 2) microns: one row a FOV, with or without a header line, further columns ignored."""
    rows = []
    for line in _read_text(path).splitlines():
        parts = [p.strip() for p in re.split(r"[,\t;]", line) if p.strip()]
        if not parts:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            if rows:                   # (only a first line may be a header)
                raise MerfishError(f"positions.csv: line {len(rows) + 1} is not 'x, y'") from None
    if not rows:
        raise MerfishError("positions.csv holds no positions")
    return np.asarray(rows, np.float64)


def read_codebook(path):
    """The names of a codebook's barcodes, in row order (a barcode's id is its row)."""
    rows = list(csv.reader(io.StringIO(_read_text(path))))
    rows = [r for r in rows if r and any(c.strip() for c in r)]
    if not rows:
        raise MerfishError(f"{ntpath.basename(path)} is empty")
    head = [c.strip().lower() for c in rows[0]]
    col = next((head.index(n) for n in ("name", "gene_name", "target", "genename") if n in head), None)
    if col is None:
        raise MerfishError(f"{ntpath.basename(path)} has no 'name' column")
    return [r[col].strip() for r in rows[1:] if len(r) > col]


def gene_color(i, blank=False):
    """A colour for gene i that differs from its neighbours' (golden-angle hues, three
    saturation and brightness steps); blanks are grey."""
    if blank:
        return (150, 150, 150)
    h = (i * 0.61803398875) % 1.0
    s, v = (0.95, 0.75, 0.6)[i % 3], (1.0, 0.95, 0.85)[(i // 3) % 3]
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


@dataclass
class Gene:
    name: str
    blank: bool
    color: tuple
    count: int = 0


@dataclass
class Dataset:
    root: str
    name: str
    positions: np.ndarray
    microns_per_pixel: float
    exports: list                      # [(codebook index or None, csv path)]
    codebooks: dict                    # codebook index -> [barcode name]
    mosaic_path: str = None
    mosaic_channels: list = None       # the data channels of the mosaic, in file order
    to_pixel: np.ndarray = None        # 3x3: (global x, global y, 1) microns -> image pixel (x, y, 1)
    size: tuple = None                 # (width, height) of the image shown
    mask_kind: str = None              # "npy" | "tif" | None: where cell masks are
    notes: list = field(default_factory=list)

    @property
    def image_microns_per_pixel(self):
        return 1.0 / abs(self.to_pixel[0, 0]) if self.to_pixel[0, 0] else float("nan")

    def to_image(self, gx, gy):
        t = self.to_pixel
        return t[0, 0] * gx + t[0, 1] * gy + t[0, 2], t[1, 0] * gx + t[1, 1] * gy + t[1, 2]

    def to_world(self, px, py):
        inv = affine_inverse(self.to_pixel)
        return inv[0, 0] * px + inv[0, 1] * py + inv[0, 2], inv[1, 0] * px + inv[1, 1] * py + inv[1, 2]

    def mask_path(self, fov):
        seg = os.path.join(self.root, "CellPoseSegment")
        if self.mask_kind == "npy":
            return os.path.join(seg, "segmentation_label", f"segmentation_label_{fov}.npy")
        if self.mask_kind == "tif":
            return os.path.join(seg, "images", f"segmented_mask{fov}.tif")
        return None

    def mosaic_layout(self, n_frames):
        """The mosaic's frames as channels and z: MERlin writes every z of a data channel,
        then the next channel (ImageJ's xyzct). None when the frames are not whole channels."""
        from .hyperstack import channel_color
        from .layout import Layout
        names = self.mosaic_channels
        if not names or n_frames % len(names) or n_frames == 1:
            return None
        low = [n.lower() for n in names]
        # the cell stains, not the readout bits, are drawn at first: the nuclei in grey (the
        # transcripts are coloured), polyT in green (unticked while there is a nuclear stain)
        stains = [i for i, n in enumerate(low) if "dapi" in n or "nucle" in n] or \
                 [i for i, n in enumerate(low) if "polyt" in n or "membrane" in n]
        colors = [(255, 255, 255) if i in stains else (0, 255, 0) if "polyt" in n else channel_color(i)
                  for i, n in enumerate(low)]
        return Layout(len(names), n_frames // len(names), 1, list(names), "merlin", order=2,
                      shown=tuple(stains[:1]) or None, colors=tuple(colors))


def _json(path):
    try:
        v = json.loads(_read_text(path, 1 << 20))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def open_dataset(root):
    """What an experiment folder holds (small files only: the transcripts are read by
    load_spots). Raises MerfishError."""
    root = os.path.abspath(root)
    if not os.path.isfile(os.path.join(root, "positions.csv")):
        raise MerfishError(f"No positions.csv in {root}: not a MERlin output folder.")
    exports = barcode_exports(root)
    if not exports:
        raise MerfishError(f"No decoded transcripts (ExportBarcodes\\barcodes.csv) in {root}.")
    try:
        positions = read_positions(os.path.join(root, "positions.csv"))
    except OSError as e:
        raise MerfishError(f"positions.csv could not be read: {e.strerror or e}") from None
    scope = _json(os.path.join(root, "microscope_parameters.json"))
    try:
        mpp = float(scope.get("microns_per_pixel", 0.108))
    except (TypeError, ValueError):
        mpp = 0.108
    notes = []
    codebooks = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(root), "codebook_*.csv"))):
        m = CODEBOOK.match(ntpath.basename(path))
        try:
            codebooks[int(m.group("index")) if m else len(codebooks)] = read_codebook(path)
        except (OSError, MerfishError) as e:
            notes.append(f"{ntpath.basename(path)} could not be read: {e}")
    if not codebooks:
        notes.append("No codebook_*.csv: transcripts are named by their barcode number.")
    ds = Dataset(root, ntpath.basename(root.rstrip("\\/")) or root, positions, mpp, exports, codebooks, notes=notes)
    images = os.path.join(root, "GenerateMosaic", "images")
    mosaic = os.path.join(images, "mosaic.tif")
    transform = os.path.join(root, "GenerateMosaic", "micron_to_mosaic_pixel_transform.csv")
    if os.path.isfile(mosaic) and os.path.isfile(transform):
        try:
            t = np.loadtxt(io.StringIO(_read_text(transform, 1 << 16))).reshape(3, 3)
            if not np.isfinite(t).all() or abs(det2(t)) < 1e-12:
                raise ValueError("not a transform")
            ds.to_pixel, ds.mosaic_path = t, mosaic
        except (OSError, ValueError) as e:
            notes.append(f"The mosaic's transform could not be read ({e}): transcripts are shown without it.")
        task = _json(os.path.join(root, "GenerateMosaic", "tasks", "task.json"))
        channels = task.get("data_channels")
        if isinstance(channels, list) and channels and all(isinstance(c, str) for c in channels):
            ds.mosaic_channels = channels
    elif os.path.isdir(images):
        notes.append("GenerateMosaic holds no single mosaic.tif: transcripts are shown without an image.")
    if ds.to_pixel is None:            # a blank image of the experiment's extent
        fov_um = 2048 * mpp
        x0, y0 = positions.min(axis=0) - fov_um
        x1, y1 = positions.max(axis=0) + 2 * fov_um
        um = max((x1 - x0) / 4096, (y1 - y0) / 4096, mpp)
        ds.to_pixel = np.array([[1 / um, 0, -x0 / um], [0, 1 / um, -y0 / um], [0, 0, 1]])
        ds.size = (max(1, math.ceil((x1 - x0) / um)), max(1, math.ceil((y1 - y0) / um)))
    seg = os.path.join(root, "CellPoseSegment")
    if os.path.isdir(os.path.join(seg, "segmentation_label")):
        ds.mask_kind = "npy"
    elif os.path.isfile(os.path.join(seg, "images", "segmented_mask0.tif")):
        ds.mask_kind = "tif"
    return ds


def open_image(ds):
    """The movie an experiment shows: its mosaic, or a blank image of its extent."""
    from .io_tiff import BlankMovie, TiffMovie
    if ds.mosaic_path:
        movie = TiffMovie(ds.mosaic_path)
        ds.size = (movie.width, movie.height)
        lay = ds.mosaic_layout(movie.n_frames)
        if lay is not None:
            movie.layout = lay
    else:
        movie = BlankMovie(ds.root, ds.name, *ds.size)
    movie.merfish = ds
    return movie


# ------------------------------------------------------------------------------ transcripts
class Cancelled(Exception):
    pass


def _columns(header, path):
    names = [h.strip().strip('"').lower() for h in header.split(",")]
    cols = {}
    for key, aliases in ALIASES.items():
        hits = [i for i, n in enumerate(names) if n in aliases]
        if len(hits) == 1:
            cols[key] = hits[0]
    missing = [k for k in REQUIRED if k not in cols]
    if missing:
        raise MerfishError(f"{ntpath.basename(path)} has no column for {', '.join(missing)} "
                           f"(its columns: {', '.join(names)}).")
    return cols


def read_barcodes(path, progress=None, cancelled=None):
    """{column: array} of a barcodes.csv, parsed in blocks (never the whole text in memory).
    progress(fraction); cancelled() -> True stops it (Cancelled)."""
    size = os.path.getsize(path)
    with open_shared(path) as f:
        header = f.readline().decode("utf-8", "replace")
        cols = _columns(header, path)
        keys = list(cols)
        use = [cols[k] for k in keys]
        parts, rest, done = [], b"", len(header)
        while True:
            if cancelled is not None and cancelled():
                raise Cancelled()
            block = f.read(BLOCK)
            data = rest + block
            if block:
                cut = data.rfind(b"\n") + 1
                body, rest = data[:cut], data[cut:]
            else:
                body, rest = data, b""
            if body.strip():
                try:
                    parts.append(np.loadtxt(io.BytesIO(body), delimiter=",", usecols=use, dtype=np.float64, ndmin=2))
                except ValueError as e:
                    raise MerfishError(f"{ntpath.basename(path)} could not be parsed: {e}") from None
            done += len(block)
            if progress is not None and size:
                progress(min(1.0, done / size))
            if not block:
                break
    a = np.concatenate(parts) if parts else np.zeros((0, len(keys)))
    return {k: a[:, j] for j, k in enumerate(keys)}


def fit_fov_affine(x, y, gx, gy, fov, positions):
    """(A, b, residual): global - positions[fov] = A @ (x, y) + b in microns, least squares
    over transcripts that carry both their FOV pixel and global position; None without them."""
    ok = (fov >= 0) & (fov < len(positions)) & np.isfinite(x) & np.isfinite(y) & np.isfinite(gx) & np.isfinite(gy)
    n = int(ok.sum())
    if n < 3:
        return None
    idx = np.flatnonzero(ok)[::max(1, n // 200_000)]
    f = fov[idx].astype(np.int64)
    xs, ys = x[idx].astype(np.float64), y[idx].astype(np.float64)
    mx, my = float(xs.mean()), float(ys.mean())        # (centred: the normal equations stay well conditioned)
    xc, yc, one = xs - mx, ys - my, np.ones(len(idx))
    cols = (xc, yc, one)
    normal = [[float((p * q).sum()) for q in cols] for p in cols]
    a, b = np.zeros((2, 2)), np.zeros(2)
    res = 0.0
    for k in range(2):
        d = (gx if k == 0 else gy)[idx] - positions[f, k]
        sol = _solve3(normal, [float((p * d).sum()) for p in cols])
        if sol is None:
            return None
        a[k] = sol[0], sol[1]
        b[k] = sol[2] - sol[0] * mx - sol[1] * my
        res += float(((sol[0] * xc + sol[1] * yc + sol[2] - d) ** 2).mean())
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or abs(det2(a)) < 1e-12:
        return None
    return a, b, math.sqrt(res)


class Spots:
    """The decoded transcripts of an experiment, placed on its image.

    Sorted by a grid cell of the image (cell_size pixels), in random order within a cell:
    the transcripts of a part of the image are a few runs of the arrays, and the first share
    of every cell is an even sample of it (what is drawn when far more transcripts are in
    view than pixels)."""
    ARRAYS = ("gene", "px", "py", "gx", "gy", "zi", "fov", "x", "y", "barcode")

    def __init__(self):
        self.genes = []                # [Gene], blanks last
        self.z_values = None           # the distinct global_z, sorted (zi indexes it), or None
        self.affine = None             # (A, b, residual) of fit_fov_affine, or None
        self.fov_size = None           # (width, height) of a FOV in pixels, estimated
        self.cell_size = 1
        self.grid = (1, 1)             # (columns, rows)
        self.starts = np.zeros(2, np.int64)       # cell -> first transcript; one more entry at the end
        self.counts = np.zeros((1, 1), np.int32)  # (cell, gene) -> transcripts
        for k in self.ARRAYS:
            setattr(self, k, None)

    def __len__(self):
        return 0 if self.gene is None else len(self.gene)

    # ---- queries ---------------------------------------------------------------------------
    def cells_in(self, x0, y0, x1, y1):
        """The grid cells (flat indices) that the image rectangle touches."""
        cs, (nx, ny) = self.cell_size, self.grid
        c0, c1 = max(0, int(math.floor(x0 / cs))), min(nx - 1, int(math.floor(x1 / cs)))
        r0, r1 = max(0, int(math.floor(y0 / cs))), min(ny - 1, int(math.floor(y1 / cs)))
        if c1 < c0 or r1 < r0:
            return np.zeros(0, np.int64)
        return (np.arange(r0, r1 + 1)[:, None] * nx + np.arange(c0, c1 + 1)[None, :]).ravel()

    def count_in(self, cells, shown):
        """Transcripts of the genes `shown` (bool per gene) in these cells."""
        if not len(cells) or not shown.any():
            return 0
        return int(self.counts[cells][:, shown].sum())

    def sample(self, cells, share=1.0):
        """Indices of the transcripts of these cells: all of them, or the first `share` of
        each cell (an even sample)."""
        if not len(cells):
            return np.zeros(0, np.int64)
        s = self.starts[cells]
        n = self.starts[cells + 1] - s
        if share < 1.0:
            n = np.ceil(n * share).astype(np.int64)
        keep = n > 0
        s, n = s[keep], n[keep]
        total = int(n.sum())
        if not total:
            return np.zeros(0, np.int64)
        ends = np.cumsum(n)
        return np.arange(total, dtype=np.int64) + np.repeat(s - (ends - n), n)

    def nearest(self, px, py, radius, shown, z=None):
        """The index of the transcript of a shown gene (at z index `z`, if given) nearest the
        image point, within `radius` pixels; None if there is none. The point is given as the
        image is drawn (pixel k spans k..k+1, a transcript at px lies at px + 0.5)."""
        px, py = px - 0.5, py - 0.5
        idx = self.sample(self.cells_in(px - radius, py - radius, px + radius, py + radius))
        if not len(idx):
            return None
        ok = shown[self.gene[idx]]
        if z is not None and self.zi is not None:
            ok &= self.zi[idx] == z
        idx = idx[ok]
        if not len(idx):
            return None
        d = (self.px[idx].astype(np.float64) - px) ** 2 + (self.py[idx].astype(np.float64) - py) ** 2
        k = int(np.argmin(d))
        return int(idx[k]) if d[k] <= radius * radius else None

    def describe(self, i):
        g = self.genes[int(self.gene[i])]
        parts = [g.name, f"barcode {int(self.barcode[i])}"]
        if self.fov is not None:
            parts.append(f"FOV {int(self.fov[i])}")
        if self.x is not None and self.y is not None:
            parts.append(f"pixel ({self.x[i]:.1f}, {self.y[i]:.1f})")
        parts.append(f"global ({self.gx[i]:.2f}, {self.gy[i]:.2f}) um")
        if self.zi is not None and self.z_values is not None:
            parts.append(f"z {self.z_values[int(self.zi[i])]:g}")
        return ", ".join(parts)

    def fov_polygons(self, ds):
        """(n, 4, 2) image pixels: the outline of every FOV, from the fitted FOV placement
        (None when the transcripts do not tell it)."""
        if self.affine is None or self.fov_size is None:
            return None
        a, b, _ = self.affine
        w, h = self.fov_size
        cx, cy = np.array([0.0, w, w, 0.0]), np.array([0.0, 0.0, h, h])
        world = np.stack((a[0, 0] * cx + a[0, 1] * cy + b[0], a[1, 0] * cx + a[1, 1] * cy + b[1]), axis=-1)
        world = ds.positions[:, None, :] + world[None, :, :]    # (n, 4, 2)
        px, py = ds.to_image(world[..., 0], world[..., 1])
        return np.stack((px, py), axis=-1)

    def fov_to_image(self, ds, fov, x, y):
        """FOV pixels -> image pixels (arrays), by the fitted placement."""
        a, b, _ = self.affine
        wx = ds.positions[fov, 0] + a[0, 0] * x + a[0, 1] * y + b[0]
        wy = ds.positions[fov, 1] + a[1, 0] * x + a[1, 1] * y + b[1]
        return ds.to_image(wx, wy)


def _gene_table(ds, tables):
    """([Gene], {export number: barcode id -> gene index array}) for the exports' tables
    ({export number: (codebook index, barcode ids seen)}): genes by name across codebooks,
    blanks of each codebook apart (their names repeat between codebooks), blanks last."""
    names, lut = {}, {}
    several = len({cb for cb, _ in tables.values()}) > 1
    for e, (cb, ids) in tables.items():
        key = cb if cb is not None else (min(ds.codebooks) if ds.codebooks else None)
        book = ds.codebooks.get(key)
        top = int(ids.max()) + 1 if len(ids) else 0
        m = np.zeros(max(top, 1), np.int64)
        for b in ids:
            b = int(b)
            if b < 0:
                continue
            if book is not None and b < len(book):
                name = book[b]
            else:
                name = f"barcode {b}" + (f" [CB{cb}]" if several and cb is not None else "")
            blank = bool(BLANK.search(name))
            if blank and several and cb is not None:
                name = f"{name} [CB{cb}]"
            m[b] = names.setdefault(name, (len(names), blank))[0]
        lut[e] = m
    order = sorted(names, key=lambda n: (names[n][1], n.casefold()))
    new = np.zeros(max(len(names), 1), np.int64)
    genes = []
    for i, n in enumerate(order):
        new[names[n][0]] = i
        genes.append(Gene(n, names[n][1], gene_color(i, names[n][1])))
    return genes, {e: new[m] for e, m in lut.items()}


def build_spots(ds, columns, size):
    """Spots from the parsed exports ([(codebook index, {column: array})]) on an image of
    `size` (width, height)."""
    sp = Spots()
    tables = {e: (cb, np.unique(c["barcode_id"].astype(np.int64))) for e, (cb, c) in enumerate(columns)}
    sp.genes, lut = _gene_table(ds, tables)

    def cat(key, dtype):
        if not all(key in c for _, c in columns):
            return None
        return np.concatenate([c[key] for _, c in columns]).astype(dtype)
    barcode = cat("barcode_id", np.int32)
    gene = np.concatenate([lut[e][np.maximum(c["barcode_id"].astype(np.int64), 0)] for e, (_, c) in enumerate(columns)])
    gx, gy = cat("gx", np.float64), cat("gy", np.float64)
    ok = np.isfinite(gx) & np.isfinite(gy) & (barcode >= 0)
    px, py = ds.to_image(gx, gy)
    gz, x, y, fov = cat("gz", np.float64), cat("x", np.float32), cat("y", np.float32), cat("fov", np.float64)
    zi = None
    if gz is not None and len(gz):
        values = np.unique(gz[np.isfinite(gz)])
        if 1 < len(values) <= MAX_Z_VALUES:
            sp.z_values = values
            zi = np.searchsorted(values, np.where(np.isfinite(gz), gz, values[0])).astype(np.uint16)
    if fov is not None:
        fov = np.where(np.isfinite(fov), fov, -1).astype(np.int32)
    if x is not None and y is not None and fov is not None and len(x):
        sp.affine = fit_fov_affine(x.astype(np.float64), y.astype(np.float64), gx, gy, fov, ds.positions)
        top = float(max(np.nanmax(x), np.nanmax(y)))
        if 1 < top <= 16384:           # (cameras are 2^n pixels wide: MERlin crops the edges)
            side = 2 ** math.ceil(math.log2(top))
            sp.fov_size = (side, side)
    w, h = size
    cs = max(1, math.ceil(max(w, h) / GRID_CELLS))
    nx, ny = max(1, math.ceil(w / cs)), max(1, math.ceil(h / cs))
    with np.errstate(invalid="ignore"):
        col = np.clip(np.floor(px / cs), 0, nx - 1)
        row = np.clip(np.floor(py / cs), 0, ny - 1)
    cell = np.where(ok, row * nx + col, 0).astype(np.int64)
    order = np.lexsort((np.random.default_rng(0).random(len(cell)), cell))
    order = order[ok[order]]
    cell = cell[order]
    sp.cell_size, sp.grid = cs, (nx, ny)
    sp.starts = np.searchsorted(cell, np.arange(nx * ny + 1)).astype(np.int64)
    ng = max(1, len(sp.genes))
    sp.gene = gene[order].astype(np.uint16 if ng < 65536 else np.int32)
    sp.counts = np.bincount(cell * ng + sp.gene, minlength=nx * ny * ng).reshape(nx * ny, ng).astype(np.int32)
    sp.px, sp.py = px[order].astype(np.float32), py[order].astype(np.float32)
    sp.gx, sp.gy = gx[order], gy[order]
    sp.barcode = barcode[order]
    sp.zi = None if zi is None else zi[order]
    sp.fov = None if fov is None else fov[order]
    sp.x = None if x is None else x[order]
    sp.y = None if y is None else y[order]
    for g, n in zip(sp.genes, np.bincount(sp.gene, minlength=ng)):
        g.count = int(n)
    return sp


def _cache_path(ds, size):
    h = hashlib.sha1()
    h.update(repr((CACHE_VERSION, tuple(size), ds.to_pixel.round(9).tolist(), ds.positions.shape)).encode())
    for cb, path in ds.exports:
        st = os.stat(path)
        h.update(repr((cb, os.path.normcase(path), st.st_size, st.st_mtime_ns)).encode())
    for cb in sorted(ds.codebooks):
        h.update(repr((cb, ds.codebooks[cb])).encode())
    return os.path.join(cache_dir(), h.hexdigest()[:24] + ".npz")


def _save(path, sp):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {k: getattr(sp, k) for k in Spots.ARRAYS if getattr(sp, k) is not None}
    data.update(starts=sp.starts, counts=sp.counts, grid=np.array(sp.grid), cell_size=np.array(sp.cell_size))
    if sp.z_values is not None:
        data["z_values"] = sp.z_values
    if sp.affine is not None:
        data["affine_a"], data["affine_b"], data["affine_r"] = sp.affine[0], sp.affine[1], np.array(sp.affine[2])
    if sp.fov_size is not None:
        data["fov_size"] = np.array(sp.fov_size)
    data["genes"] = np.array(json.dumps([(g.name, g.blank, g.color, g.count) for g in sp.genes]))
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **data)
    os.replace(tmp, path)


def _load(path):
    sp = Spots()
    with np.load(path, allow_pickle=False) as z:
        for k in Spots.ARRAYS:
            setattr(sp, k, z[k] if k in z.files else None)
        sp.starts, sp.counts = z["starts"], z["counts"]
        sp.grid, sp.cell_size = tuple(int(v) for v in z["grid"]), int(z["cell_size"])
        sp.z_values = z["z_values"] if "z_values" in z.files else None
        if "affine_a" in z.files:
            sp.affine = (z["affine_a"], z["affine_b"], float(z["affine_r"]))
        if "fov_size" in z.files:
            sp.fov_size = tuple(int(v) for v in z["fov_size"])
        sp.genes = [Gene(n, bool(b), tuple(c), int(k)) for n, b, c, k in json.loads(str(z["genes"]))]
    return sp


def load_spots(ds, progress=None, cancelled=None, use_cache=True):
    """The experiment's transcripts on its image (ds.size must be known): from the cache on
    this PC when the exports are unchanged, else parsed (and cached; a cache that cannot be
    written is no error). progress(fraction, text)."""
    size = ds.size
    path = None
    if use_cache:
        try:
            path = _cache_path(ds, size)
            if os.path.isfile(path):
                if progress is not None:
                    progress(0.0, "Reading the transcripts kept on this PC")
                return _load(path)
        except (OSError, ValueError, KeyError):
            pass                       # (damaged: parsed again, and written again)
    total = sum(os.path.getsize(p) for _, p in ds.exports) or 1
    columns, before = [], 0.0
    for cb, p in ds.exports:
        share, name = os.path.getsize(p) / total, ntpath.basename(ntpath.dirname(p))

        def report(f, before=before, share=share, name=name):
            if progress is not None:
                progress(before + f * share, f"Reading {name}\\barcodes.csv")
        columns.append((cb, read_barcodes(p, report, cancelled)))
        before += share
    if progress is not None:
        progress(1.0, "Placing the transcripts")
    sp = build_spots(ds, columns, size)
    if path is not None:
        try:
            _save(path, sp)
        except OSError:
            pass
    return sp


# ------------------------------------------------------------------------------- cell masks
def read_mask(ds, fov, z):
    """(labels (y, x) of z plane `z` (the nearest there is), z planes) of a FOV's cell mask;
    raises OSError / ValueError. A .npy is read through a memory map (one plane only)."""
    path = ds.mask_path(fov)
    if ds.mask_kind == "npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        nz = a.shape[0] if a.ndim == 3 else 1
        plane = a[min(max(z, 0), nz - 1)] if a.ndim == 3 else a
        return np.array(plane), nz
    import tifffile
    with open_shared(path) as fh, tifffile.TiffFile(fh, name=ntpath.basename(path)) as tf:
        shape = tf.series[0].shape
        nz = shape[0] if len(shape) == 3 else 1
        plane = tf.asarray(key=min(max(z, 0), nz - 1), series=0) if len(shape) == 3 else tf.asarray(series=0)
    return np.asarray(plane), nz


def boundary_pixels(labels):
    """(x, y) arrays: the pixels of every cell that touch another label or the background
    (its inner edge)."""
    lab = np.asarray(labels)
    edge = np.zeros(lab.shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    edge[:, 1:] |= d
    edge[:, :-1] |= d
    d = lab[1:, :] != lab[:-1, :]
    edge[1:, :] |= d
    edge[:-1, :] |= d
    edge &= lab != 0
    y, x = np.nonzero(edge)
    return x.astype(np.float32), y.astype(np.float32)
