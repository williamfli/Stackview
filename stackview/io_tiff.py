"""TIFF stacks as movies: a MERlin mosaic (GenerateMosaic/images/mosaic.tif), per-FOV stain
stacks, ImageJ stacks and hyperstacks. One frame is one 2-D grey page (8 or 16 bit).

tifffile reads the tags once, when the movie opens (imported then, not with the app). Pages
stored whole and uncompressed (what tifffile and ImageJ write) are then read straight from
the file at their offsets, the file opened anew for each read and never locked (as a .dax);
compressed or tiled pages are decoded by tifffile, one at a time.

A blank movie (BlankMovie) stands in for an experiment without an image to show."""
import os
import threading

import numpy as np

from .io_dax import open_shared


class TiffError(ValueError):
    pass


def is_tiff(path):
    return path.lower().endswith((".tif", ".tiff"))


class TiffMovie:
    read_concurrency = 2           # one file is one network stream (as a .dax)

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(self.path)
        self.warnings = []
        if not os.path.isfile(self.path):
            raise TiffError(f"File not found: {self.path}")
        try:
            import tifffile
        except ImportError as e:      # (pip install tifffile)
            raise TiffError(f"TIFF files need the tifffile package ({e}).") from None
        try:
            with open_shared(self.path) as fh:
                st = os.fstat(fh.fileno())
                with tifffile.TiffFile(fh, name=self.name) as tf:
                    self._parse(tf)
        except TiffError:
            raise
        except Exception as e:        # not a TIFF, cut short, ...
            raise TiffError(f"{self.name} could not be read as a TIFF: {e}") from None
        self.cache_key = ("tiff", os.path.normcase(self.path), st.st_size, st.st_mtime_ns, self.width, self.height)
        self.stale = False
        self._lock = threading.Lock()
        self._whole = None             # every frame decoded, for a file whose frames are not one page each

    def _parse(self, tf):
        if not tf.series:
            raise TiffError(f"{self.name} holds no image.")
        s = tf.series[0]
        axes, shape = s.axes, tuple(s.shape)
        if len(shape) < 2 or axes[-2:] != "YX":
            raise TiffError(f"{self.name}: only grey images are shown (its axes are {axes}).")
        dtype = np.dtype(s.dtype)
        if dtype.kind != "u" or dtype.itemsize > 2:
            raise TiffError(f"{self.name}: {dtype.name} pixels are not supported (8 or 16 bit unsigned only).")
        self.height, self.width = int(shape[-2]), int(shape[-1])
        self.n_frames = int(np.prod(shape[:-2], dtype=np.int64)) if len(shape) > 2 else 1
        self.dtype = np.dtype(np.uint16)
        self._disk = dtype.newbyteorder(tf.byteorder)
        self._frame_bytes = self.width * self.height * dtype.itemsize
        self.axes = axes[:-2]          # e.g. "ZC" (tifffile's order: the last one varies fastest)
        self.dims = dict(zip(self.axes, shape[:-2]))
        self._offsets = None           # where each frame's pixels start, when stored whole and raw
        if s.dataoffset is not None and self._frame_bytes:      # one block for the whole series
            self._offsets = s.dataoffset + np.arange(self.n_frames, dtype=np.int64) * self._frame_bytes
            return
        offsets = []
        for page in s.pages:
            if (page is None or page.compression != 1 or not page.is_contiguous
                    or tuple(page.shape) != (self.height, self.width)):
                offsets = None
                break
            offsets.append(page.dataoffsets[0])
        if offsets is not None and len(offsets) == self.n_frames:
            self._offsets = np.asarray(offsets, np.int64)

    @property
    def layout_dims(self):
        """(c, z, t, order) that the file itself tells (an ImageJ hyperstack), else None."""
        d = self.dims
        c, z, t = d.get("C", 1), d.get("Z", d.get("I", d.get("Q", 1))), d.get("T", 1)
        if c * z * t != self.n_frames or (c == 1 and t == 1):
            return None
        return c, z, t, 0              # tifffile lists TZC: c fastest, ImageJ's xyczt

    def frame(self, i):
        return self.read_frame(i)[0]

    def check_changed(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return self.stale
        if (st.st_size, st.st_mtime_ns) != self.cache_key[2:4]:
            self.stale = True
        return self.stale

    def read_frame(self, i):
        if not 0 <= i < self.n_frames:
            raise IndexError(f"frame {i} out of range (0..{self.n_frames - 1})")
        if self._offsets is None:
            return self._decode(i), not self.stale
        count = self.width * self.height
        with open_shared(self.path) as f:
            st = os.fstat(f.fileno())
            f.seek(int(self._offsets[i]))
            a = np.fromfile(f, dtype=self._disk, count=count)
        if a.size != count:
            raise TiffError(f"{self.name} is shorter than expected: frame {i + 1} is incomplete")
        if (st.st_size, st.st_mtime_ns) != self.cache_key[2:4]:
            self.stale = True
        return a.reshape(self.height, self.width).astype(np.uint16, copy=False), not self.stale

    def _decode(self, i):
        import tifffile
        with self._lock:
            if self._whole is not None:
                return self._whole[i]
            with open_shared(self.path) as fh, tifffile.TiffFile(fh, name=self.name) as tf:
                if len(tf.pages) == self.n_frames:       # one page a frame: only this one is decoded
                    a = tf.pages[i].asarray()
                else:                                    # frames packed otherwise: all of them, kept
                    whole = tf.asarray(series=0).reshape(self.n_frames, self.height, self.width)
                    self._whole = whole.astype(np.uint16, copy=False)
                    return self._whole[i]
        return np.ascontiguousarray(a).reshape(self.height, self.width).astype(np.uint16, copy=False)

    def close(self):
        pass

    def describe(self):
        return "tiff" + ("" if self._offsets is not None else ", compressed")


class BlankMovie:
    """One black frame of a given size: what an experiment without a mosaic image shows
    under its transcripts."""
    read_concurrency = 2

    def __init__(self, path, name, width, height):
        self.path = path               # (the experiment's folder: the Files dock shows it)
        self.name = name
        self.warnings = []
        self.width, self.height = int(width), int(height)
        self.n_frames = 1
        self.dtype = np.dtype(np.uint16)
        self.cache_key = ("blank", os.path.normcase(path), self.width, self.height)
        self.stale = False

    def frame(self, i):
        return np.zeros((self.height, self.width), np.uint16)

    def read_frame(self, i):
        return self.frame(i), True

    def check_changed(self):
        return False

    def close(self):
        pass

    def describe(self):
        return "no image"
