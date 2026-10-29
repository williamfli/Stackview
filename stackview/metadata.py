"""Movie metadata (the reader's open: the .inf or the zarr metadata; and HAL's settings
file) read on background threads: they take ~0.1-0.2 s per movie on the lab NAS, which the
window must not freeze for. They are also read ahead for the movies likely opened next (the
neighbours of the movie shown, see ui_main), so opening one finds them at hand.

A movie's metadata (a Meta) are read once and handed to one Document (take): its movie
object is never shared. Entries are kept at most FRESH_S and KEPT of them; one whose movie
was found changed on disk is read again (the loader also checks every movie opened). An
open of a movie read ahead first checks its file on a pool thread (one stat): a movie
recorded again since (or deleted) is read again, so none of its old frames is drawn. While
the Files dock lists a folder ahead, the share answers nothing else for ~1-2 s: so
the movies read ahead there now (those of the last plan: ahead(), not those of the plans
before, kept a while) are checked just before such a listing begins (jobs.gate hook: before
each of the 40-91 rounds of an experiment's load), and an open during it uses that check. (A
check made earlier is not enough: HAL may record a movie again in the seconds before.)"""
import os
import threading
import time
from collections import OrderedDict

from . import jobs
from .browse import path_key

FRESH_S = 60.0                  # metadata read longer ago are read again
KEPT = 12                       # entries kept (being read, or read and not taken yet): the movies read
#                                 ahead (ui_main.AHEAD_MOVIES) and those being opened
_pool = jobs.Pool("stackview-meta", threads=2, max_threads=8, per_location=2)
jobs.gate.add(_pool)            # its reads hold back the Files dock's listings nobody waits for


class NeedsChoice(Exception):
    """The store holds several movie arrays: the user chooses one (on the UI thread)."""

    def __init__(self, candidates, default):
        super().__init__("the store holds several movie arrays")
        self.candidates, self.default = candidates, default


def _choose(candidates, default):
    raise NeedsChoice(candidates, default)


class Meta:
    """One movie's metadata: being read (done False), or read: movie and settings, or error."""

    def __init__(self, path, array_path, ahead=False):
        self.path, self.array_path = path, array_path
        self.key = (path_key(path), array_path)
        self.ahead = ahead              # read ahead (not for an open): checked again when opened
        self.done = False
        self.movie = self.settings = self.error = None
        self.time = 0.0                 # when read (time.monotonic)
        self.checked = 0.0              # when its file was last found unchanged (read, or checked)
        self.job = None
        self.callbacks = []             # run on the UI thread by deliver() once done
        self.event = threading.Event()  # set once done


class MetaReader:
    def __init__(self, read, notify):
        """read(path, array_path, choose) -> (movie, settings), run on a pool thread;
        notify() (from that thread) asks for deliver() on the UI thread."""
        self._read, self._notify = read, notify
        self._lock = threading.Lock()
        self._entries = OrderedDict()   # key -> Meta
        self._plan = set()              # keys of the movies read ahead now (the last ahead())
        self._done = []                 # Metas done whose callbacks wait for deliver()
        jobs.gate.add_hook(self._before_listing)

    def get(self, path, array_path=None, ahead=False):
        """The Meta of this movie: one read before (fresh, its movie not changed on disk),
        one being read (a read ahead becomes the user's: first in line), else a new read.
        For an open (not ahead), metadata that could not be read are read again, and those
        read ahead are first checked against the file (a new Meta, see _recheck), unless
        they were checked just before the listing ahead that holds up their share now."""
        key = (path_key(path), array_path)
        old = None
        with self._lock:
            m = self._entries.get(key)
            if m is not None and m.done and (time.monotonic() - m.time > FRESH_S or getattr(m.movie, "stale", False)
                                             or (m.error is not None and not ahead)):
                del self._entries[key]
                m = None
            if m is not None and m.done and m.ahead and not ahead:
                since = jobs.gate.listing(jobs.server(path))
                if since is None or m.checked < since:
                    old = self._entries.pop(key)
                    m = None
            if m is not None:
                self._entries.move_to_end(key)
                if not ahead:
                    m.ahead = False         # read for this open now (or already)
                    if m.job is not None:
                        _pool.promote(m.job)
                return m
            m = self._entries[key] = Meta(path, array_path, ahead)
            done = [k for k, e in self._entries.items() if e.done]
            for k in done[:max(0, len(self._entries) - KEPT)]:
                del self._entries[k]
        if old is None:
            read = lambda: self._read(path, array_path, _choose)    # noqa: E731
        else:
            read = lambda: self._recheck(old)                       # noqa: E731
        m.job = _pool.submit(jobs.Job(read, path, ahead, done=lambda job: self._finished(m, job)))
        return m

    def _recheck(self, old):
        """(movie, settings) of a Meta read ahead, if its file is still there and unchanged
        (HAL may have recorded the movie again since: then its old frames must not be drawn);
        else the metadata read again (or the error of that read: e.g. the file was deleted)."""
        movie = old.movie
        try:
            if os.path.exists(movie.path) and not movie.check_changed():
                return movie, old.settings
        except Exception:               # e.g. a reader without check_changed: read again
            pass
        return self._read(old.path, old.array_path, _choose)

    def _before_listing(self, server):
        """A listing ahead is about to hold up `server` for ~1-2 s (on its thread):
        check the files of the movies read ahead there now (those of the last plan: two
        requests each on the share), so that opening one meanwhile needs no check (see get).
        One changed or gone keeps its old check."""
        with self._lock:
            metas = [m for k, m in self._entries.items()
                     if k in self._plan and m.done and m.ahead and m.movie is not None
                     and jobs.server(m.path) == server]
        for m in metas:
            try:
                same = os.path.exists(m.movie.path) and not m.movie.check_changed()
            except Exception:
                same = False
            if same:
                with self._lock:
                    m.checked = m.time = time.monotonic()   # (still as read: fresh again)

    def _finished(self, m, job):
        with self._lock:
            if job.error is None:
                m.movie, m.settings = job.result
            m.error = job.error
            m.time = m.checked = time.monotonic()
            m.done = True
            m.event.set()
            wake = bool(m.callbacks)
            if wake:
                self._done.append(m)
        if wake:
            self._notify()

    def when_done(self, m, callback):
        """Run callback(m) on the UI thread once m is read; False (nothing registered) if it
        is done already."""
        with self._lock:
            if m.done:
                return False
            if callback not in m.callbacks:
                m.callbacks.append(callback)
            return True

    def deliver(self):
        with self._lock:
            done, self._done = self._done, []
        for m in done:
            callbacks, m.callbacks = m.callbacks, []
            for cb in callbacks:
                cb(m)

    def known(self, path, array_path=None):
        """Whether this movie's metadata were read (ahead, or for an open) and found it: its
        file was there then (an open of it checks it again: see get)."""
        with self._lock:
            m = self._entries.get((path_key(path), array_path))
            return (m is not None and m.done and m.error is None and m.movie is not None
                    and not getattr(m.movie, "stale", False))

    def take(self, m):
        """(movie, settings) of a Meta done, for the document that opens it: later requests
        read the movie again."""
        with self._lock:
            if self._entries.get(m.key) is m:
                del self._entries[m.key]
        return m.movie, m.settings

    def ahead(self, paths):
        """Read these movies ahead, in this order (at most 2 at a time per share); the reads
        ahead of other movies not started yet are dropped. Returns their Metas."""
        metas = [self.get(p, ahead=True) for p in paths]
        keys = {m.key for m in metas}
        with self._lock:
            self._plan = keys
            for k, m in list(self._entries.items()):
                if k not in keys and m.job is not None and m.job.background and not m.job.started:
                    _pool.cancel(m.job)
                    del self._entries[k]
        _pool.rerank({m.job: i for i, m in enumerate(metas) if m.job is not None and not m.job.started})
        return metas

    def close(self):
        """The window closes: the reads not begun are dropped, and the movies read ahead are
        no longer checked before listings (jobs.gate hook)."""
        jobs.gate.remove_hook(self._before_listing)
        with self._lock:
            entries, self._entries = list(self._entries.values()), OrderedDict()
        for m in entries:
            if m.job is not None and not m.job.started:
                _pool.cancel(m.job)

    def forget(self, path):
        """Read this movie's metadata again next time (its file changed on disk)."""
        k = path_key(path)
        with self._lock:
            for key in [key for key in self._entries if key[0] == k]:
                del self._entries[key]
