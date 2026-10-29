"""Decoded frames of every movie opened in this session, least recently used dropped first
once a byte budget is reached, so stepping back to a movie viewed a moment ago reads nothing."""
import ctypes
import itertools
import os
import sys
import threading
from collections import OrderedDict

import numpy as np

GiB = 2**30
MAX_BUDGET = 8 * GiB
FALLBACK_BUDGET = 4 * GiB
SCAN = 64                       # entries looked at to make room for a prefetched frame


def physical_memory():
    """Installed RAM in bytes, or None if unknown."""
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys)
        except (AttributeError, OSError):
            pass
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def default_budget():
    """A quarter of the RAM, at most 8 GB (4 GB when the RAM is unknown)."""
    ram = physical_memory()
    return FALLBACK_BUDGET if not ram else min(ram // 4, MAX_BUDGET)


_ids = itertools.count(1)


def movie_key(movie):
    """What identifies a movie's frames in the cache: the reader's cache_key (its file and
    modification time, so reopening the same unchanged movie finds its frames), else a key
    unique to this object. Never id(movie): ids are reused once an object is gone."""
    key = getattr(movie, "cache_key", None)
    if key is None:
        key = getattr(movie, "_frame_cache_id", None)
        if key is None:
            key = ("object", next(_ids))
            try:
                movie._frame_cache_id = key
            except AttributeError:
                pass
    return key


def entry_bytes(plane, stats):
    return plane.nbytes + (0 if stats is None else stats.counts.nbytes + stats.histogram.nbytes)


class FrameCache:
    """{(movie key, frame): (read-only plane, B&C statistics or None)}, least recently used
    dropped first beyond `budget` bytes. Thread-safe. Which frames of a movie are held is
    also kept as a bool array per movie, so a prefetch plan can skip them in one numpy step."""

    def __init__(self, budget=None):
        self.budget = default_budget() if budget is None else int(budget)
        self.nbytes = 0
        self._d = OrderedDict()
        self._present = {}                # movie key -> bool array: frame held
        self._held = {}                   # movie key -> frames held
        self._lock = threading.Lock()

    def get(self, key):
        """(plane, stats) or None."""
        with self._lock:
            e = self._d.get(key)
            if e is not None:
                self._d.move_to_end(key)
            return e

    def __contains__(self, key):
        with self._lock:
            return key in self._d

    def __len__(self):
        with self._lock:
            return len(self._d)

    def present(self, mkey, n):
        """Bool array of length n: which frames 0..n-1 of movie `mkey` are held."""
        out = np.zeros(n, bool)
        with self._lock:
            p = self._present.get(mkey)
            if p is not None:
                m = min(n, p.size)
                out[:m] = p[:m]
        return out

    def _mark(self, key, value):
        mkey, f = key
        p = self._present.get(mkey)
        if p is None or f >= p.size:
            if not value:
                return
            grown = np.zeros(max(f + 1, 2 * (0 if p is None else p.size), 64), bool)
            if p is not None:
                grown[:p.size] = p
            self._present[mkey] = p = grown
        if p[f] != value:
            p[f] = value
            self._held[mkey] = n = self._held.get(mkey, 0) + (1 if value else -1)
            if n == 0:                        # nothing of that movie left
                del self._present[mkey], self._held[mkey]

    def _evict_one(self):
        key, gone = self._d.popitem(last=False)
        self.nbytes -= entry_bytes(*gone)
        self._mark(key, False)

    def _room(self, size, farther, drop):
        """Under the lock: whether `size` more bytes fit once entries are dropped (only when
        `drop`) among the SCAN least recently used: only those with farther(key) > 0, the
        largest first (then the least recently used). Entries looked at that must stay get a
        second chance: they are moved to the recent end (they are frames near the view)."""
        need = self.nbytes + size - self.budget
        if need <= 0:
            return True
        seen = [(k, farther(k), entry_bytes(*e)) for k, e in itertools.islice(self._d.items(), SCAN)]
        victims = []
        for k, f, nbytes in sorted((s for s in seen if s[1] > 0), key=lambda s: -s[1]):
            if need <= 0:
                break
            victims.append(k)
            need -= nbytes
        for k, f, _ in seen:
            if f <= 0:
                self._d.move_to_end(k)
        if need > 0:
            return False
        if drop:
            for k in victims:
                self.nbytes -= entry_bytes(*self._d.pop(k))
                self._mark(k, False)
        return True

    def fits(self, size, farther):
        """Whether an entry of `size` bytes can be added by dropping only entries for which
        farther(key) > 0 (a prefetch never pushes out a frame nearer the view than its own:
        farther(key) says by how much an entry is farther from the view)."""
        with self._lock:
            return self._room(size, farther, False)

    def put(self, key, plane, stats=None, farther=None):
        """Keep the frame; False (nothing changed) when it is larger than the budget, or, with
        `farther` (see fits), when there is no room for it."""
        size = entry_bytes(plane, stats)
        if size > self.budget:
            return False
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self.nbytes -= entry_bytes(*old)
            if farther is not None and not self._room(size, farther, True):
                if old is not None:
                    self._d[key] = old
                    self.nbytes += entry_bytes(*old)
                return False
            plane.flags.writeable = False     # shared by every view of the frame
            self._d[key] = (plane, stats)
            self.nbytes += size
            self._mark(key, True)
            while self.nbytes > self.budget:
                self._evict_one()
        return True

    def add_stats(self, key, plane, stats):
        """Keep B&C statistics computed later for a held frame (prefetched frames have none)."""
        if stats is None:
            return
        with self._lock:
            e = self._d.get(key)
            if e is None or e[0] is not plane or e[1] is not None:
                return
            self._d[key] = (plane, stats)
            self.nbytes += entry_bytes(plane, stats) - plane.nbytes
            while self.nbytes > self.budget:
                self._evict_one()

    def drop(self, mkey):
        """Forget every frame of one movie (its file changed on disk)."""
        with self._lock:
            p = self._present.pop(mkey, None)
            self._held.pop(mkey, None)
            for f in (np.flatnonzero(p) if p is not None else ()):
                e = self._d.pop((mkey, int(f)), None)
                if e is not None:
                    self.nbytes -= entry_bytes(*e)
