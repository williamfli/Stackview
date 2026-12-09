"""HAL-4000 .dax movies: headerless uint16 frames, described by a sidecar .inf file.

Each frame is read on demand with a plain seek + read; no file handle or memory map is
kept open between reads, and a read lets other programs overwrite, rename or delete the file
(see open_shared), so HAL, Explorer or a transfer script can do so while it is shown or
prefetched.
"""
import os
import re
import sys

import numpy as np

_DIMS = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")
_BIG_ENDIAN = re.compile(r"(?i)\bbig\s+endian")


class DaxError(ValueError):
    pass


if sys.platform == "win32":
    import _winapi
    import msvcrt

    _SHARE_ALL = 7          # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE

    def open_shared(path):
        """A binary file opened for reading that other programs may still overwrite, rename
        or delete (Python's open() refuses them rename and delete while it is open)."""
        try:
            h = _winapi.CreateFile(os.fspath(path), _winapi.GENERIC_READ, _SHARE_ALL, 0,
                                   _winapi.OPEN_EXISTING, 0, 0)
        except OSError as e:
            e.filename = os.fspath(path)
            raise
        try:
            fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _winapi.CloseHandle(h)
            raise
        return open(fd, "rb")
else:
    def open_shared(path):
        return open(path, "rb")     # POSIX never stops a rename or delete of an open file


def parse_inf(path):
    """Return ({lower-cased key: value}, big_endian). Later duplicate keys win."""
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline=None) as f:
        lines = f.read().splitlines()
    info = {}
    for line in lines:
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip().lower()] = value.strip()
    big = any(_BIG_ENDIAN.search(line) for line in lines)
    return info, big


class DaxMovie:
    # One file is one network stream: parallel reads of a .dax on a share are no faster, so
    # prefetch keeps to one read and leaves the other for the frames of the view.
    read_concurrency = 2

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(self.path)
        self.warnings = []
        inf_path = os.path.splitext(self.path)[0] + ".inf"
        if not os.path.isfile(self.path):
            raise DaxError(f"File not found: {self.path}")
        if not os.path.isfile(inf_path):
            raise DaxError(f"No .inf file next to {self.name}.\n"
                           "HAL writes it when the image stack is closed; the recording may still be running.")
        info, big = parse_inf(inf_path)
        m = _DIMS.match(info.get("frame dimensions", ""))
        if not m:
            raise DaxError(f"'frame dimensions = W x H' missing or invalid in {os.path.basename(inf_path)}")
        # The first number is the width (x, fast axis); a frame is an (H, W) array.
        self.width, self.height = int(m.group(1)), int(m.group(2))
        data_type = info.get("data type")
        if data_type is not None and "16 bit" not in data_type.lower():
            raise DaxError(f"Unsupported data type: {data_type}")
        self.big_endian = big
        self.dtype = np.dtype(np.uint16)
        self._disk_dtype = np.dtype(">u2" if big else "<u2")

        self._frame_bytes = self.width * self.height * 2
        if self._frame_bytes == 0:
            raise DaxError("Frame dimensions are zero")
        st = os.stat(self.path)
        size = st.st_size
        n_disk = size // self._frame_bytes
        n_inf = None
        if "number of frames" in info:
            try:
                n_inf = int(info["number of frames"])
            except ValueError:
                pass
            if n_inf is None or n_inf < 0:
                n_inf = None
                self.warnings.append(f"Unreadable 'number of frames' in .inf: {info['number of frames']!r}; "
                                     "frames are counted from the file size.")
        n = n_disk if n_inf is None else min(n_inf, n_disk)
        held = size / self._frame_bytes
        if n_inf is not None and (n_inf != n_disk or size % self._frame_bytes):
            self.warnings.append(f"{self.name}: .inf says {n_inf} frames, file holds {held:.2f}; using {n}.")
        elif n_inf is None and size % self._frame_bytes:
            self.warnings.append(f"{self.name}: the file size is not a whole number of frames "
                                 f"({held:.2f}); using {n}.")
        self.n_frames = n
        # a rewritten movie (new size or time) is a different movie for the frame cache
        self.cache_key = ("dax", os.path.normcase(self.path), size, st.st_mtime_ns, big, self.width, self.height)
        self.stale = False        # the file changed on disk since it was opened

    def frame(self, i):
        """Frame i as a native-endian uint16 (H, W) array."""
        return self.read_frame(i)[0]

    def check_changed(self):
        """Whether the file changed on disk since it was opened (HAL recorded to the same
        name again); from then on the movie is `stale`. A file that cannot be reached just
        now has not changed."""
        try:
            st = os.stat(self.path)
        except OSError:
            return self.stale
        if (st.st_size, st.st_mtime_ns) != self.cache_key[2:4]:
            self.stale = True
        return self.stale

    def read_frame(self, i):
        """(frame, cacheable): a frame read after the file changed on disk (HAL recording
        to the same name again) is shown but never kept, so the frame cache cannot mix
        the old movie with the new one; the movie is then `stale` (the loader drops the
        frames it cached before, and the window opens the movie again)."""
        if not 0 <= i < self.n_frames:
            raise IndexError(f"frame {i} out of range (0..{self.n_frames - 1})")
        count = self.width * self.height
        with open_shared(self.path) as f:   # closed again at once; never locks the file
            st = os.fstat(f.fileno())
            f.seek(i * self._frame_bytes)
            a = np.fromfile(f, dtype=self._disk_dtype, count=count)
        if a.size != count:
            raise DaxError(f"{self.name} is shorter than expected: frame {i + 1} is incomplete "
                           "(was the file overwritten?)")
        if (st.st_size, st.st_mtime_ns) != self.cache_key[2:4]:
            self.stale = True
        return a.reshape(self.height, self.width).astype(np.uint16, copy=False), not self.stale

    def close(self):
        pass  # nothing is held open

    def describe(self):
        return f"dax, {'big' if self.big_endian else 'little'}-endian"
