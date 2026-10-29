"""A movie (SlowMovie) and folder listings and movie metadata (SlowShare) with simulated
network-share behaviour, to measure responsiveness locally.

Measured on the lab NAS (SMB, 2026-10-26): a 2048x2048 zarr chunk takes ~270 ms to read, 4
parallel reads reach ~53 frames/s; a .dax streams at ~88 MB/s whatever the number of readers
(the PC's link is 1 Gbps: ~13 raw 2048x2048 planes/s at most). Listing a round folder the
first time (cold) took 0.4-1.0 s on 2026-10-26 (NAS_SHARE: 0.35 s + 0.22 s per 1000 entries,
0.63 s for a dax round of ~1270 entries, 0.44 s for a zarr round: the tests tuned on it keep
it); on 2026-10-27 (NAS_TODAY) a zarr round of ~210 stores took a median of 1.9 s cold (0.2-4.7
s), a dax round 0.8-1.1 s (0.4-1.9 s), FindFirstFileExW and os.scandir alike: a cost per
sub-folder (a .zarr store is one) beside the fixed one and the one per entry, times a spread
drawn from the listings measured that day (ZARR_SPREAD, DAX_SPREAD). Listed again within
minutes (warm) 27-80 ms; small folders (a project, Experiments) ~4 ms. A folder's
modification time (os.stat of the folder: browse.folder_stamp) 2-4 ms; a stat of one file in
a round never listed 21-44 ms (in a folder listed lately: a few ms). Opening a movie (.inf /
zarr metadata) takes 54-106 ms, its HAL .xml 43-85 ms. While a cold listing runs, the server
answers nothing else from this PC (Server below), and a listing that began cannot be stopped.

Experiments (SlowShare.experiment): folders of the share that need not exist on disk, with
the entries of real-sized rounds (a dax round: ~300 FOVs, ~1270 entries; a zarr round: ~210
FOVs), so that tests list experiments of 40-91 rounds as on the NAS without writing 100 000
files.
"""
import itertools
import ntpath
import os
import random
import threading
import time
from collections import Counter
from contextlib import contextmanager

NAS_ZARR = dict(latency=0.27, max_concurrent=4)
NAS_DAX = dict(latency=0.02, max_concurrent=4, bandwidth=88e6)
NAS_SHARE = dict(cold_base=0.35, cold_per_1000=0.22, small=0.004, warm=0.045, warm_for=600.0,
                 movie=(0.06, 0.10), xml=(0.05, 0.08))
NAS_TODAY = dict(NAS_SHARE, cold_base=0.52, cold_per_folder=0.0061, spread=True)    # (2026-10-27: a zarr round of
#                                                                                  210 stores 1.89 s, a dax round 0.80 s)
ZARR_SPREAD = (0.11, 0.65, 0.78, 0.86, 0.91, 0.94, 0.95, 0.96, 0.97, 0.98,      # 20 quantiles of the cold listings
               1.02, 1.04, 1.05, 1.09, 1.1, 1.12, 1.21, 1.34, 1.46, 2.45)        # of zarr rounds, over their median
DAX_SPREAD = (0.54, 0.65, 0.71, 0.79, 0.82, 0.84, 0.86, 0.89, 0.94, 0.98,       # ... and of dax rounds
              1.01, 1.07, 1.21, 1.3, 1.51, 1.6, 1.69, 1.76, 1.92, 2.12)
SMALL_ENTRIES = 100             # a folder of fewer entries lists in `small` s even cold
FOLDER_STAT_S = 0.0025          # a folder's modification time (browse.folder_stamp): one request
STAT_S = 0.005                  # a stat of a file in a folder listed lately (a movie checked for a change on disk)
COLD_STAT_S = 0.025             # ... in a folder never listed (or not for warm_for): a round reached by name
OPEN_S = 0.005                  # ... and opening one: a frame read opens its file (a request), then reads it
DAX_SIDECARS = (".inf", ".xml", ".off")     # beside each .dax of a round (and a few more files: ~1270 entries)
ZARR_SIDECARS = (".xml",)                   # beside each .zarr store


class Server:
    """The NAS as this PC sees it (one SMB connection for both shares; measured 2026-10-26):
    while a cold folder listing runs, every other request from this PC (open, stat, read of
    frames, metadata) waits until it ends (a zarr chunk read: median 88 ms alone, 335 ms and
    up to 2.5 s during two cold listings, 10x fewer chunks), and two cold listings at once take
    as long as one after the other (each 3.17 s then for 1270 entries, together no faster;
    0.4-1.0 s each on 2026-10-26, ~1-2 s on 2026-10-27).
    Requests are answered in the order they come: a cold listing first lets the requests
    that came before it finish, then runs alone (cold listings one at a time); requests
    that come after it wait until it ends (cold_listing, request). A server clock that stops
    while a cold listing runs measures the time requests are answered (until)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._cold = threading.Lock()
        self._seq = itertools.count()
        self._active = set()        # arrival numbers of the requests being answered
        self._listing = set()       # ... of the cold listings waiting or running
        self._since = None          # a cold listing runs since then (time.perf_counter)
        self._stopped = 0.0         # total time the clock stood still before that
        self.blocks = []            # (start, end) of every cold listing (time.perf_counter)

    def _clock(self, now):
        return now - self._stopped - (now - self._since if self._since is not None else 0.0)

    def clock(self):
        """Server time (s): time.perf_counter() less the time cold listings stopped the server."""
        with self._cond:
            return self._clock(time.perf_counter())

    @contextmanager
    def request(self):
        """A request being answered (yields the server clock when the server takes it, after
        the cold listings that came before it): until() within."""
        with self._cond:
            seq = next(self._seq)
            self._active.add(seq)
            while any(s < seq for s in self._listing):
                self._cond.wait()
            start = self._clock(time.perf_counter())
        try:
            yield start
        finally:
            with self._cond:
                self._active.discard(seq)
                self._cond.notify_all()

    def until(self, t):
        """Wait until the server clock reaches t."""
        while True:
            with self._cond:
                left = t - self._clock(time.perf_counter())
                if left <= 0:
                    return
                if self._since is not None:     # stopped: until the listing ends
                    self._cond.wait()
                    continue
            time.sleep(left)                    # (precise; a listing begun meanwhile adds its time after)

    def serve(self, seconds):
        """A request that takes `seconds` when the server answers."""
        with self.request() as start:
            self.until(start + max(0.0, seconds))

    @contextmanager
    def cold_listing(self):
        """A cold listing: after the requests that came before it, one at a time; nothing
        else is answered meanwhile."""
        with self._cond:
            seq = next(self._seq)
            self._listing.add(seq)
        try:
            with self._cold:
                with self._cond:
                    while any(s < seq for s in self._active):
                        self._cond.wait()
                    self._since = time.perf_counter()
                try:
                    yield
                finally:
                    with self._cond:
                        now = time.perf_counter()
                        self._stopped += now - self._since
                        self.blocks.append((self._since, now))
                        self._since = None
        finally:
            with self._cond:
                self._listing.discard(seq)
                self._cond.notify_all()


_UNSHARED = Server()                # the server of a SlowMovie on a link of its own: never stopped


class SlowShare:
    """Folder listings and movie metadata as slow as on the lab NAS (NAS_SHARE, NAS_TODAY). A
    folder's first listing is cold: `cold_base` s plus `cold_per_1000` s per 1000 entries
    (sidecars included) and `cold_per_folder` s per sub-folder, times a factor drawn from
    ZARR_SPREAD (a folder with sub-folders) or DAX_SPREAD when `spread`, for a folder of
    SMALL_ENTRIES entries or more, `small` s otherwise; a listing
    within `warm_for` s of the last one of that folder is warm: `warm` s. Opening a movie waits
    `movie` s, reading its HAL .xml `xml` s (uniform within the ranges). `scale` multiplies
    every delay (tests). Everything goes through one Server (`server`): a cold listing holds up
    every other request, frame reads of the movies opened through install() included.
    Listings are logged in `listings` as (path, start, end, cold), the most listings
    running at once on a location (drive or share) in `peak`, metadata reads in `opens`
    and `xmls` as (path, start, end, thread name), a folder's modification time asked for
    (stamp_folder: FOLDER_STAT_S, one request) in `stamps` as (path, start, end), a file's
    stat (stat_file) in `file_stats` as (path, start, end, cold).

    Folders added with add_folder (experiment: whole Experiments folders) need not be on disk:
    they list their names, and their modification time is a number that add_entries bumps
    (an acquisition writing FOVs into a round).

    install(window) makes a StackView window use it (its Files dock: listings, folders'
    modification times and files looked up by name (Next/Previous Round); and every open_movie and
    read_settings of the app); frames: a function wrapping each movie opened (e.g. SlowMovie,
    whose reads then go through this share's server)."""

    def __init__(self, cold_base=0.35, cold_per_1000=0.22, small=0.004, warm=0.045, warm_for=600.0,
                 movie=(0.06, 0.10), xml=(0.05, 0.08), scale=1.0, seed=0, cold_per_folder=0.0, spread=False):
        self.cold_base, self.cold_per_1000, self.small = cold_base, cold_per_1000, small
        self.cold_per_folder, self.spread = cold_per_folder, spread
        self.warm, self.warm_for = warm, warm_for
        self.movie, self.xml, self.scale = movie, xml, scale
        self.server = Server()
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._last = {}                     # folder key -> end of its last listing (warm until + warm_for)
        self._virtual = {}                  # folder key -> [names, stamp, items or None] (add_folder)
        self._running = Counter()
        self.peak = Counter()
        self.listings, self.opens, self.xmls, self.stamps, self.file_stats = [], [], [], [], []

    @staticmethod
    def _key(path):
        return ntpath.normcase(os.path.abspath(path)).rstrip("\\")

    def _sleep(self, seconds):
        time.sleep(max(0.0, seconds * self.scale))

    def _uniform(self, span):
        with self._lock:
            return self._rng.uniform(*span)

    # ---- folders that need not be on disk ----------------------------------------------------
    def add_folder(self, path, names, stamp=1):
        """A folder of the share listed from `names` (a name ending in a backslash is a folder: a round,
        a .zarr store; the others are files, sidecars included), whether or not it is on disk;
        its modification time is `stamp`."""
        with self._lock:
            self._virtual[self._key(path)] = [list(names), int(stamp), None]

    def add_entries(self, path, names):
        """Files written into a folder added with add_folder (e.g. the FOVs of a round being
        acquired, or a new round in an Experiments folder): its modification time changes."""
        with self._lock:
            v = self._virtual[self._key(path)]
            v[0].extend(names)
            v[1] += 1
            v[2] = None

    def experiment(self, folder, rounds, movies, kind="zarr", entries=None):
        """An Experiments folder of `rounds` rounds named as HAL names them (zarr: H0C1, H1C2,
        ...; dax: H0U1, H1U2, ...), each of `movies` FOVs Conv_zscan_NNN with their sidecars
        (DAX_SIDECARS, ZARR_SIDECARS) and other files up to `entries` entries (a dax round:
        1270 by default). A round whose folder is on disk is listed from disk (the Experiments
        folder lists the rounds). Returns the rounds' paths, in order."""
        letter = "C" if kind == "zarr" else "U"
        paths = []
        for i in range(rounds):
            p = os.path.join(str(folder), f"H{i}{letter}{i + 1}")
            paths.append(p)
            if not os.path.isdir(p):
                self.add_folder(p, round_entries(movies, kind, entries))
        self.add_folder(str(folder), [os.path.basename(p) + "\\" for p in paths])
        return paths

    def _items(self, key):
        """browse.list_folder of a folder added with add_folder (under the lock), or None."""
        from stackview import browse
        v = self._virtual.get(key)
        if v is None:
            return None
        if v[2] is None:
            items = []
            for name in v[0]:
                folder = name.endswith("\\")
                name = name.rstrip("\\")
                if name.startswith(browse._SKIP_PREFIX):
                    continue
                low = name.lower()
                if folder:
                    items.append((name, browse.ZARR if low.endswith(".zarr") else browse.DIR))
                elif low.endswith(".dax"):
                    items.append((name, browse.DAX))
            items.sort(key=lambda item: (item[1] != browse.DIR, browse.natural_key(item[0])))
            v[2] = items
        return list(v[2])

    def entries(self, path):
        """How many entries a listing of `path` reads (sidecars included)."""
        with self._lock:
            v = self._virtual.get(self._key(path))
            if v is not None:
                return len(v[0])
        return len(os.listdir(path))

    def folders(self, path):
        """How many of those entries are folders (a .zarr store is one)."""
        with self._lock:
            v = self._virtual.get(self._key(path))
            if v is not None:
                return sum(n.endswith("\\") for n in v[0])
        return sum(e.is_dir() for e in os.scandir(path))

    def cold_delay(self, path):
        """What a cold listing of `path` costs (s, unscaled)."""
        n = self.entries(path)
        if n < SMALL_ENTRIES:
            return self.small
        folders = self.folders(path) if self.cold_per_folder or self.spread else 0
        t = self.cold_base + self.cold_per_1000 * n / 1000 + self.cold_per_folder * folders
        if self.spread:
            with self._lock:
                t *= self._rng.choice(ZARR_SPREAD if folders else DAX_SPREAD)
        return t

    def is_warm(self, path):
        last = self._last.get(self._key(path))
        return last is not None and time.monotonic() - last < self.warm_for * self.scale

    def _list(self, key, path):
        from stackview import browse
        with self._lock:
            items = self._items(key)
        return browse.list_folder(path) if items is None else items

    def list_folder(self, path):
        key = self._key(path)
        loc = ntpath.splitdrive(key)[0]
        start = time.monotonic()
        cold = not self.is_warm(path)
        with self._lock:
            self._running[loc] += 1
            self.peak[loc] = max(self.peak[loc], self._running[loc])
        try:
            if not cold:
                self.server.serve(self.warm * self.scale)
                return self._list(key, path)
            with self.server.cold_listing():
                self._sleep(self.cold_delay(path))
                return self._list(key, path)
        finally:
            end = time.monotonic()
            with self._lock:
                self._running[loc] -= 1
                self._last[key] = end
                self.listings.append((path, start, end, cold))

    def stamp_folder(self, path):
        """browse.folder_stamp through the server: one request (FOLDER_STAT_S), cold or not."""
        from stackview import browse
        start = time.monotonic()
        try:
            self.server.serve(FOLDER_STAT_S * self.scale)
            with self._lock:
                v = self._virtual.get(self._key(path))
                if v is not None:
                    return v[1]
            return browse.folder_stamp(path)
        finally:
            with self._lock:
                self.stamps.append((path, start, time.monotonic()))

    def stat_file(self, path):
        """os.stat of a file (or a .zarr store) through the server: COLD_STAT_S when its folder
        was not listed for warm_for (a round reached by name), else STAT_S. In a folder added
        with add_folder: a name among its entries (a stat result of its kind, its times the
        folder's stamp), else FileNotFoundError."""
        import stat as st
        folder, name = ntpath.split(self._key(path))
        cold = not self.is_warm(folder)
        start = time.monotonic()
        try:
            self.server.serve((COLD_STAT_S if cold else STAT_S) * self.scale)
            with self._lock:
                v = self._virtual.get(folder)
                if v is not None:
                    match = next((n for n in v[0] if n.rstrip("\\").casefold() == name), None)
                    if match is None:
                        raise FileNotFoundError(2, "The system cannot find the file specified", path)
                    mode = (st.S_IFDIR | 0o777) if match.endswith("\\") else (st.S_IFREG | 0o666)
                    t = v[1]
                    return os.stat_result((mode, 0, 0, 1, 0, 0, 0, t, t, t),
                                          {"st_atime_ns": t, "st_mtime_ns": t, "st_ctime_ns": t})
            return os.stat(path)
        finally:
            with self._lock:
                self.file_stats.append((path, start, time.monotonic(), cold))

    def wrap_open(self, open_movie, frames=None):
        def open_(*a, **k):
            start = time.monotonic()
            self.server.serve(self._uniform(self.movie) * self.scale)
            m = open_movie(*a, **k)
            with self._lock:
                self.opens.append((a[0] if a else k.get("path"), start, time.monotonic(),
                                   threading.current_thread().name))
            m = frames(m) if frames else m
            if isinstance(m, SlowMovie) and m.link.server is None:
                m.link.server = self.server
            return m
        return open_

    def wrap_read_settings(self, read_settings):
        def read(path):
            start = time.monotonic()
            self.server.serve(self._uniform(self.xml) * self.scale)
            try:
                return read_settings(path)
            finally:
                with self._lock:
                    self.xmls.append((path, start, time.monotonic(), threading.current_thread().name))
        return read

    def install(self, window=None, frames=None, monkeypatch=None):
        """Every movie opened and HAL .xml read by the app (and `window`'s Files dock) goes
        through the share, and the Files dock treats every folder as on a share (its local
        folders are this share). With monkeypatch (pytest), undone after the test."""
        from stackview import layout, ui_browser, ui_main

        def put(obj, name, value):
            if monkeypatch is not None:
                monkeypatch.setattr(obj, name, value)
            else:
                setattr(obj, name, value)
        put(ui_main, "open_movie", self.wrap_open(ui_main.open_movie, frames))
        put(layout, "read_settings", self.wrap_read_settings(layout.read_settings))
        if hasattr(ui_browser, "is_slow"):
            put(ui_browser, "is_slow", lambda path: True)
        if window is not None:
            put(window.browser.model._lister, "list_folder", self.list_folder)
            put(window.browser.model._lister, "stamp", self.stamp_folder)
            put(window.browser.model._lister, "stat_file", self.stat_file)
        return self


def round_entries(movies, kind="zarr", entries=None):
    """The entry names of a HAL round folder: `movies` FOVs Conv_zscan_NNN (a .dax and its
    DAX_SIDECARS, or a .zarr store and its ZARR_SIDECARS), padded with other files (.power,
    ...) up to `entries` (a dax round: 1270 by default, as on the NAS)."""
    if kind == "zarr":
        names = [n for k in range(movies) for n in [f"Conv_zscan_{k:03d}.zarr\\"]
                 + [f"Conv_zscan_{k:03d}{e}" for e in ZARR_SIDECARS]]
    else:
        names = [f"Conv_zscan_{k:03d}{e}" for k in range(movies) for e in (".dax",) + DAX_SIDECARS]
        entries = 1270 if entries is None else entries
    names += [f"pad_{k:04d}.power" for k in range(max(0, (entries or 0) - len(names)))]
    return names


class Link:
    """A network link: at most `max_concurrent` reads at once, and one bandwidth (first come
    first served). SlowMovies given the same Link share it, as the movies of one NAS do;
    `log` records every read through it as (movie name, frame, start, end). `server`: the
    Server answering the reads (SlowShare.install sets its own), else one never held up."""

    def __init__(self, max_concurrent=4, server=None):
        self.slots = threading.BoundedSemaphore(max_concurrent)
        self.lock = threading.Lock()
        self.free = 0.0                     # when the bandwidth is free again (server clock)
        self.server = server
        self.log = []


class SlowMovie:
    """Every frame read waits `latency` seconds (plus its share of `bandwidth` bytes/s, a
    link shared first come first served), and at most `max_concurrent` reads run at once
    (more wait their turn): on a link of its own, or on `link` (a Link shared with other
    movies); a check for a change on disk (check_changed) waits STAT_S. Both go through the
    link's server (a cold listing there holds them up), a read as two requests: its file
    opened (OPEN_S of the latency), then read. The wrapped movie's attributes pass through;
    reads are logged in `log` as (frame, start, end), the reading threads' names in
    `threads` and the peak concurrency in `peak`."""

    def __init__(self, movie, latency=0.27, max_concurrent=4, bandwidth=None, link=None):
        self.movie = movie
        self.latency = latency
        self.bandwidth = bandwidth
        self.link = link if link is not None else Link(max_concurrent)
        self._lock = threading.Lock()
        self._running = 0
        self.peak = 0
        self.log = []
        self.threads = set()                # names of the threads that read (never the UI's)
        # the same file opened again (a new reader) finds its frames in the cache, as in the app;
        # for a movie without a file (FakeMovie), wrapping the same object again is the same file
        from stackview.frame_cache import movie_key
        self.cache_key = ("slow", movie_key(movie))

    def __getattr__(self, name):            # n_frames, width, height, dtype, name, path, ...
        attr = getattr(self.movie, name)
        if name == "check_changed":         # (a stat of its file on the share)
            def check_changed():
                (self.link.server or _UNSHARED).serve(STAT_S)
                return attr()
            return check_changed
        return attr

    def read_frame(self, i):
        link = self.link
        server = link.server or _UNSHARED
        with link.slots:
            start = time.perf_counter()
            with self._lock:
                self._running += 1
                self.peak = max(self.peak, self._running)
            try:
                opening = min(OPEN_S, self.latency)
                server.serve(opening)       # the file opened (one request), then read (another)
                with server.request() as now:
                    done = now + self.latency - opening
                    if self.bandwidth:
                        nbytes = self.movie.width * self.movie.height * self.movie.dtype.itemsize
                        with link.lock:
                            link.free = max(link.free, now) + nbytes / self.bandwidth
                            done = max(done, link.free)
                    reader = getattr(self.movie, "read_frame", None)
                    result = reader(i) if reader else (self.movie.frame(i), True)
                    server.until(done)
                return result
            finally:
                end = time.perf_counter()
                with self._lock:
                    self._running -= 1
                    self.log.append((i, start, end))
                    self.threads.add(threading.current_thread().name)
                with link.lock:
                    link.log.append((getattr(self.movie, "name", None), i, start, end))

    def frame(self, i):
        return self.read_frame(i)[0]


def main(argv):
    r"""python tests\slow_movie.py [zarr|dax] [movie]: StackView with every movie opened
    through SlowMovie (NAS_ZARR or NAS_DAX timings) and folder listings and movie metadata
    through SlowShare (NAS_TODAY: the NAS as measured on 2026-10-27), to feel a network share
    locally."""
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    from stackview import __main__ as app
    from stackview import ui_main

    kind = argv[0] if argv and argv[0] in ("zarr", "dax") else "zarr"
    rest = argv[1:] if argv and argv[0] in ("zarr", "dax") else argv
    timing = NAS_ZARR if kind == "zarr" else NAS_DAX
    share = SlowShare(**NAS_TODAY).install(frames=lambda m: SlowMovie(m, **timing))
    browser = ui_main.FileBrowser
    ui_main.FileBrowser = lambda *a, **k: browser(share.list_folder, cache=k.get("cache"), stamp=share.stamp_folder,
                                                  stat_file=share.stat_file)
    print(f"StackView with simulated NAS reads: {timing}, listings and metadata: {NAS_TODAY}", flush=True)
    return app.main(rest)


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
