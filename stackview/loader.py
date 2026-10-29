"""Background frame reading shared by the whole app.

At most 4 reads run at once (kind to a network share), on worker threads that read frames
into the FrameCache. Requests (frames needed now: the planes of the view, the open-time Auto
planes, ...) always go first, by priority and then in the order they were made; when none is
waiting the workers prefetch the current movie, in the order given by prefetch(). Requests
of the lowest priority, AHEAD (the first planes of the movies likely opened next), go before
the prefetch too, but at most AHEAD_READS at once, and they and the prefetch leave a worker
free for the other requests (the movie shown); the prefetch uses workers they leave. They
go in the order of the latest plan of them (their rank: rank_ahead), one movie after the
other: none of a movie starts while one ranked before it has frames still to start (the
next FOV, pressed for next, is in memory sooner than if the movies shared the share). They
never start while frames of another request are waiting or being read, nor within
AHEAD_QUIET_S after such a frame was asked for or read (stepping through z on a share asks for
the next planes as soon as the last ones are drawn), nor within AHEAD_QUIET_S after a movie
opens (hold_ahead: its first planes may all have been read ahead, and the first step through
it comes first): a share's bandwidth goes to the planes the user waits for. Except the eager
ones (the movies the user moves to: one selected by a keyboard move or Next/Previous, which
opens after the pause, and the one the next press opens), which wait only for the frames of
other requests waiting or being read: pressing Next every ~0.7 s, the next FOV is read
between two presses, also after a press that met a slow read (a step through the movie shown,
calm_ahead, makes them wait as the others do). A request's
callback runs on the UI thread from deliver(), which the UI calls when notify() (called from
a worker) tells it results are waiting. Plain daemon threads: a read stuck on a dead share
must not keep the closed app alive (a ThreadPoolExecutor is joined at exit).

A read that nobody wants any more (its movie was closed) or that has run for STUCK_S (its
share stopped answering) gives up its place among the 4: a spare thread reads other movies
meanwhile, so a dead share costs only its own movies (each movie keeps its own read limit).

A frame that cannot be read (a damaged chunk, a network blip) is skipped by the prefetch for
a while, and so is a frame that cannot be kept (a zarr chunk not written yet). When the movie
seems gone or several reads in a row fail (the share stopped answering), the prefetch pauses
and tries again after 1, 2, 4 ... s, so it carries on by itself once the share is back.

B&C statistics (analyse) are made only for the frames a request asks them for (computing
them for every prefetched frame would halve the prefetch rate): by the worker that read the
frame, or, for a frame already read, on a thread of their own.

check(movie) asks a thread whether the movie's file changed on disk (HAL recorded to the
same name again); a changed movie (or one a read found changed) loses its cached frames,
and on_changed(movie) runs on the UI thread.

The loader tells jobs.gate which servers it reads from (activity): the Files dock lists
folders nobody waits for only on a server without reads (a cold listing holds up the
server's answers to everything else from this PC); and which of those reads the user waits
for, which are reads ahead and whether the movie shown is prefetched (load_activity): an
experiment's listings go between the user's reads, after the reads ahead, and share the
server with the prefetch. The planes one z step from where a movie opened (near()) count as
the user's until they are read (NEAR_HOLD_S at most), so that the first steps through z
meet no listing begun meanwhile.
"""
import itertools
import threading
import time
from collections import Counter

import numpy as np

from . import jobs
from .frame_cache import movie_key

MAX_WORKERS = 4
MAX_THREADS = 12                # worker threads at most: MAX_WORKERS and spares (see STUCK_S)
STUCK_S = 2.0                   # a read running this long holds no place among the workers
VIEW, OPEN, AHEAD = 0, 1, 2     # request priorities: lower goes first
AHEAD_READS = 2                 # reads of AHEAD requests running at once at most
AHEAD_QUIET_S = 0.3             # ... none starts until this long after a frame of another request was asked or read
RETRY_AFTER = 30.0              # seconds before the prefetch tries a frame that failed again
MISSING_RETRY = 5.0             # ... a frame it could not keep (a chunk not written yet)
MAX_FAILED_RUN = 4              # prefetch reads failing in a row that pause the prefetch
MAX_BACKOFF = 16.0              # longest pause of a prefetch whose reads keep failing (s)
NOT_PLANNED = 2**62             # rank of a frame that is not in the prefetch plan
NEAR_HOLD_S = 10.0              # the planes beside the position a movie opened at count as the user's this long at most


class Request:
    """Frames wanted together. When every one has arrived or failed, callback(request) runs
    on the UI thread, unless the request was cancelled first."""

    def __init__(self, movie, frames, callback, priority=VIEW, stats=None, rank=0, eager=False):
        self.movie = movie
        self.mkey = movie_key(movie)
        self.frames = tuple(dict.fromkeys(int(f) for f in frames))
        self.callback = callback
        self.priority = priority
        self.rank = rank        # order within its priority (the reads ahead: their plan's), then FIFO
        self.eager = eager      # a read ahead not held back by AHEAD_QUIET_S (see the module docstring)
        self.analyse = None if stats is None else {int(f) for f in stats}   # None: every frame
        self.results = {}       # frame -> array
        self.stats = {}         # frame -> analyse(array) (None if it failed or was not made)
        self.errors = {}        # frame -> exception
        self.waiting = set()
        self.cancelled = False
        self.done = False

    def wants_stats(self, f):
        return self.analyse is None or f in self.analyse


def read_frame(movie, i):
    """(plane, cacheable): readers may say a frame must not be kept (a zarr chunk that is
    missing, which a store that is only briefly unreachable also looks like)."""
    reader = getattr(movie, "read_frame", None)
    if reader is not None:
        return reader(i)
    return movie.frame(i), True


def movie_gone(error):
    """The read failed because the whole movie seems gone (file deleted or renamed, a store
    or share that is no longer reachable), not just this frame."""
    return isinstance(error, FileNotFoundError) or getattr(error, "movie_gone", False)


def is_stale(movie):
    """The movie's file changed on disk after it was opened (see check())."""
    return bool(getattr(movie, "stale", False))


class FrameLoader:
    def __init__(self, cache, workers=MAX_WORKERS, notify=None, analyse=None):
        """analyse(plane) -> stats is run on the frames a request wants statistics of and kept
        with them in the cache."""
        self.cache = cache
        self.analyse = analyse
        self.workers = max(1, min(int(workers), MAX_WORKERS))
        self.notify = notify or (lambda: None)
        self.on_changed = None      # on_changed(movie) on the UI thread: its file changed
        self._cond = threading.Condition()
        self._urgent = []           # [(request, frame)] not started yet, by priority, oldest first
        self._inflight = {}         # (movie key, frame) -> requests waiting for that read
        self._active = Counter()    # movie key -> reads running (stuck ones too)
        self._prefetching = Counter()   # movie key -> prefetch reads running
        self._running = {}          # job id -> (start, movie key, frame, is_prefetch) of the reads
        self._ids = itertools.count()   # and checks (frame None) running
        self._ahead = set()         # job ids of the reads of AHEAD requests running
        self._wanted_at = 0.0       # when a frame of a request (not AHEAD) was last asked for or read
        self._plan = None           # (movie, movie key, frames to read in order, rank) - see prefetch
        self._plan_key = None       # the movie prefetched now
        self._plan_pos = 0
        self._plan_gen = 0          # counts prefetch() calls
        self._plan_todo = None      # (generation, movie, key, function): a plan for a worker to make
        self._planning = False      # a worker is making one
        self._failed = {}           # movie key -> {frame: when the prefetch may try it again}
        self._failed_key = None     # the movie prefetched (the others' are dropped when it changes)
        self._failed_run = 0        # prefetch reads of that movie that failed in a row
        self._paused_until = 0.0    # the prefetch waits until then (time.monotonic), 0: not paused
        self._paused_id = 0         # a job id taken when it paused: reads begun later have larger ids
        self._backoff = 0.0
        self._checks = []           # movies to check for a change on disk, not started yet
        self._checking = set()      # their keys, until checked
        self._stale_seen = set()    # keys of movies found changed (reported once)
        self._changed = []          # movies found changed, waiting for deliver()
        self._done = []             # finished requests waiting for deliver()
        self._stats_jobs = []       # [(request, frame)]: plane at hand, statistics still to make
        self._stats_busy = False
        self._stats_thread = None
        self._wake_sent = False
        self._stop = False
        self._threads = []
        self._busy = 0              # worker threads running a job
        self._servers = {}          # movie key -> the server its file is on (jobs.server)
        self._touched = {}          # server -> when a read there was last asked for, began or ended
        self._light = {}            # ... a read ahead (see activity)
        self._user_at = {}          # ... a frame of a request other than AHEAD was asked for or read (load_activity)
        self._near = None           # (movie key, frames, until): planes the user may step to next (see near)
        self.reads = 0              # frames read (tests)
        jobs.gate.add(self)

    # ---- UI-thread API -----------------------------------------------------------------------
    def request(self, movie, frames, callback, priority=VIEW, stats=None, planes=None, rank=0, eager=False):
        """Read these frames (cache hits, and `planes` {frame: array} already read, are taken
        at once). stats: the frames whose B&C statistics are wanted too (default: all). rank:
        its place among the requests of its priority (lower first; see rank_ahead); eager: an
        AHEAD request not held back by the quiet time (see the module docstring). The
        callback never runs inside request(), only from a later deliver()."""
        req = Request(movie, frames, callback, priority, stats, rank, eager)
        planes = planes or {}
        wake = False
        with self._cond:
            req.waiting.update(req.frames)
            queued = False
            for f in req.frames:
                e = self.cache.get((req.mkey, f))
                if e is None and f in planes:
                    e = (planes[f], None)
                if e is not None:
                    wake |= self._arrived(req, f, *e)
                    continue
                waiters = self._inflight.get((req.mkey, f))
                if waiters is not None:
                    waiters.append(req)
                else:
                    self._urgent.append((req, f))
                    queued = True
                self._touch(movie, req.mkey, light=priority >= AHEAD)
                if priority < AHEAD:
                    self._wanted_at = self._user_at[self._servers[req.mkey]] = time.monotonic()
            if queued:
                self._sort_urgent()
                self._start_threads()
            self._cond.notify_all()
        if wake:
            self._wake()
        return req

    def rank_ahead(self, ranks, eager=()):
        """New ranks {request: rank} for requests made before (the reads ahead kept by a new
        plan: they go in its order, not in the order they were made); those in `eager` become
        eager (see the module docstring)."""
        with self._cond:
            for req, rank in ranks.items():
                req.rank = rank
            for req in eager:
                req.eager = True
            self._sort_urgent()
            self._cond.notify_all()

    def calm_ahead(self):
        """A step through the movie shown (z, channels): the reads ahead wait for the quiet
        time after the user's reads, eager ones too (the next step comes first)."""
        with self._cond:
            for req, _ in self._urgent:
                req.eager = False

    def _sort_urgent(self):
        """Under the lock: by priority, then rank; stable: FIFO within them."""
        self._urgent.sort(key=lambda rf: (rf[0].priority, rf[0].rank))

    def cancel(self, req):
        """The request's callback will not run; its reads not started yet are dropped
        (reads already running finish into the cache)."""
        if req is None:
            return
        with self._cond:
            req.cancelled = True
            self._urgent = [(r, f) for r, f in self._urgent if r is not req]
            self._stats_jobs = [(r, f) for r, f in self._stats_jobs if r is not req]
            for waiters in self._inflight.values():
                if req in waiters:
                    waiters.remove(req)
            if req in self._done:
                self._done.remove(req)
            if self._urgent:            # its reads running hold no place now: others may start
                self._start_threads()
                self._cond.notify_all()

    def hold_ahead(self):
        """No AHEAD read starts until AHEAD_QUIET_S from now, as after a frame asked for: a
        movie just opened from frames in memory (read ahead) asked for none, and the user's
        first step through it comes first."""
        with self._cond:
            self._wanted_at = max(self._wanted_at, time.monotonic())
            self._cond.notify_all()

    def near(self, movie, frames):
        """The planes of `movie` the user may step to next (one z step from where it opened):
        load_activity counts those not read yet as the user's (an experiment's listing waits
        for them), until they are read or failed, the prefetch pauses, another movie is
        prefetched, or NEAR_HOLD_S has passed."""
        with self._cond:
            self._near = (movie_key(movie), frozenset(int(f) for f in frames), time.monotonic() + NEAR_HOLD_S)

    def _near_left(self, server):
        """Under the lock: planes of near() on `server` not read yet (and still counted)."""
        near = self._near
        if near is None:
            return False
        mkey, frames, until = near
        if time.monotonic() > until or mkey != self._plan_key or self._paused_until \
                or self._servers.get(mkey) != server:
            return False
        failed = self._failed.get(mkey, {})
        return any((mkey, f) not in self.cache and f not in failed for f in frames)

    def prefetching(self, movie):
        """Whether the prefetch of `movie` has frames still to read (its plan made or to make;
        not paused after failed reads): the movie shown is not all in memory yet."""
        mkey = movie_key(movie)
        with self._cond:
            if self._plan_todo is not None and self._plan_todo[2] == mkey:
                return True
            return self._plan_key == mkey and self._plan_left() and not self._paused_until

    def prefetch(self, movie, frames=()):
        """Read these frames of `movie` (nearest the view first) whenever no request waits.
        Replaces the previous plan; prefetch(None) stops prefetching. `frames` may also be a
        function returning them: a loader thread calls it (only for the latest plan), so the
        UI thread does no work that grows with the movie length. Frames already cached leave
        the plan at once, and a prefetched frame never pushes a frame of the plan that comes
        before it (nearer the view) out of the cache: the prefetch stops there."""
        mkey = None if movie is None else movie_key(movie)
        plan = None
        if movie is not None and not callable(frames):
            plan = self._make_plan(movie, mkey, frames)
        with self._cond:
            self._plan_gen += 1
            self._plan, self._plan_pos, self._plan_todo = None, 0, None
            self._plan_key = mkey
            if movie is not None and mkey != self._failed_key:     # (also the view's failed reads)
                self._failed_key, self._failed_run = mkey, 0
                self._failed = {mkey: self._failed.get(mkey, {})}  # (read before the plan came)
                self._paused_until, self._backoff = 0.0, 0.0
            if movie is None or is_stale(movie):
                pass
            elif callable(frames):      # (no time: a plan of frames all in memory reads nothing; its reads count)
                self._plan_todo = (self._plan_gen, movie, mkey, frames)
                self._touch(movie, mkey, light=None)
                self._start_threads()
            else:
                self._install(plan)
                self._touch(movie, mkey, light=None)
            self._cond.notify_all()

    def _make_plan(self, movie, mkey, frames):
        """(movie, key, frames not cached yet in order, rank of every frame in the order)."""
        frames = np.asarray(frames, dtype=np.int64).ravel()
        if frames.size == 0:
            return None
        n = max(int(getattr(movie, "n_frames", 0)), int(frames.max()) + 1)
        rank = np.full(n, NOT_PLANNED, np.int64)
        rank[frames[::-1]] = np.arange(frames.size - 1, -1, -1)     # a repeated frame: its first place
        todo = frames[~self.cache.present(mkey, n)[frames]]
        return movie, mkey, todo, rank

    def _install(self, plan):
        """Under the lock: make `plan` (from _make_plan, or None) the prefetch plan."""
        self._plan, self._plan_pos = plan, 0
        if plan is not None:
            self._start_threads()

    def check(self, movie):
        """Ask a thread whether the movie's file changed on disk (one check of a movie at a
        time, and none while a read of it is stuck: its share is not answering)."""
        if getattr(movie, "check_changed", None) is None or is_stale(movie):
            return
        with self._cond:
            mkey = movie_key(movie)
            now = time.monotonic()
            if mkey in self._checking or any(k == mkey and now - start >= STUCK_S
                                             for start, k, _, _ in self._running.values()):
                return
            self._checking.add(mkey)
            self._checks.append(movie)
            self._touch(movie, mkey, light=None)
            self._start_threads()
            self._cond.notify_all()

    def deliver(self):
        """Run the callbacks of finished requests (UI thread); changed movies first, so that
        a request holding their old frames can still be cancelled."""
        with self._cond:
            done, self._done = self._done, []
            changed, self._changed = self._changed, []
            self._wake_sent = False
        for movie in changed:
            if self.on_changed is not None:
                self.on_changed(movie)
        for req in done:
            if not req.cancelled:
                req.done = True
                req.callback(req)

    def busy(self):
        """Reads, statistics or checks waiting or running, or results not delivered yet
        (prefetch included, unless it is paused after failed reads)."""
        with self._cond:
            prefetching = (self._plan_left() and not self._paused_until) or self._plan_todo is not None
            return bool(self._urgent or self._inflight or self._done or self._changed or self._checking
                        or self._stats_jobs or self._stats_busy or prefetching)

    def _wake(self):
        try:
            self.notify()
        except RuntimeError:        # the window that listened is gone (app closing)
            pass

    def activity(self, server):
        """(frames on `server` asked for, being read or still to prefetch, or a check of a
        movie there; when one was last asked for, began or ended; the same of the reads ahead,
        which say nothing of what the user does next; a check, or a prefetch planned, made at
        every step through z, counts only while it runs or reads): for jobs.gate."""
        with self._cond:
            if self._stop:
                return False, 0.0, 0.0
            where = self._servers.get
            plan_left = self._plan_left() and not self._paused_until    # (paused: the share is not answering)
            busy = (any(where(k) == server for _, k, _, _ in self._running.values())
                    or any(where(r.mkey) == server for r, _ in self._urgent if not r.cancelled)
                    or any(where(movie_key(m)) == server for m in self._checks)
                    or (self._plan_todo is not None and where(self._plan_todo[2]) == server)
                    or (plan_left and where(self._plan[1]) == server))
            return busy, self._touched.get(server, 0.0), self._light.get(server, 0.0)

    def load_activity(self, server):
        """(frames of requests other than AHEAD on `server` asked for and not read yet: the
        user waits for them; when one was last asked for or read; frames of AHEAD requests
        there not read yet; when one was last asked for, began or ended; whether the movie
        there is prefetched): for jobs.gate.wait_load, which lets an experiment's listing hold
        the server up only between them (the prefetch: slice by slice)."""
        with self._cond:
            if self._stop:
                return False, 0.0, False, 0.0, False
            where = self._servers.get
            user = ahead = False
            for r, _ in self._urgent:
                if not r.cancelled and where(r.mkey) == server:
                    user |= r.priority < AHEAD
                    ahead |= r.priority >= AHEAD
            for (mkey, _), waiters in self._inflight.items():
                if where(mkey) == server:
                    for r in waiters:
                        if not r.cancelled:
                            user |= r.priority < AHEAD
                            ahead |= r.priority >= AHEAD
            user |= self._near_left(server)
            prefetch = ((self._plan_left() and not self._paused_until and where(self._plan[1]) == server)
                        or (self._plan_todo is not None and where(self._plan_todo[2]) == server)
                        or any(p and where(k) == server for _, k, f, p in self._running.values() if f is not None))
            return user, self._user_at.get(server, 0.0), ahead, self._light.get(server, 0.0), prefetch

    def servers(self):
        """The servers read from (for jobs.gate)."""
        with self._cond:
            return [s for s in set(self._touched) | set(self._light) if s is not None]

    def _touch(self, movie, mkey, light=False):
        """Under the lock: a read (or check) of `movie` was asked for, began or ended (light:
        a read ahead; None: a check or a prefetch planned, no time)."""
        server = self._servers.get(mkey)
        if server is None:
            server = self._servers[mkey] = jobs.server(getattr(movie, "path", None) or "")
        self._stamp(server, light)
        jobs.gate.poke()

    def _stamp(self, server, light):
        if light is not None:
            (self._light if light else self._touched)[server] = time.monotonic()
        else:
            self._light.setdefault(server, 0.0)     # (known as a server read from)

    def shutdown(self):
        jobs.gate.discard(self)
        with self._cond:
            self.notify = lambda: None
            self._stop = True
            self._urgent.clear()
            self._checks.clear()
            self._stats_jobs.clear()
            self._plan = self._plan_todo = None
            threads = self._threads + [t for t in (self._stats_thread,) if t is not None]
            self._cond.notify_all()
        for t in threads:
            t.join(timeout=0.5 / len(threads))   # a read stuck on a dead share must not hang the exit

    # ---- workers ---------------------------------------------------------------------------
    def _start_threads(self):
        """Under the lock: `workers` threads, and a spare one when none is idle because reads
        holding no place (stuck, or wanted by nobody any more) or checks take them all."""
        while len(self._threads) < self.workers:
            self._spawn()
        if (len(self._threads) == self._busy and len(self._threads) < MAX_THREADS
                and len(self._running) > self._slots_taken(time.monotonic())):
            self._spawn()

    def _spawn(self):
        t = threading.Thread(target=self._work, name=f"frame-loader-{len(self._threads)}", daemon=True)
        self._threads.append(t)
        t.start()

    def _limit(self, movie):
        """Reads of one movie at once: the reader's read_concurrency (a .dax is one stream)."""
        return max(1, min(self.workers, int(getattr(movie, "read_concurrency", self.workers))))

    def _holds_place(self, run, now):
        """A running read takes one of the `workers` places while it is wanted (by a request,
        or by the prefetch of its movie) and not stuck."""
        start, mkey, f, is_prefetch = run
        if f is None or now - start >= STUCK_S:
            return False
        return bool(self._inflight.get((mkey, f))) or (is_prefetch and mkey == self._plan_key)

    def _slots_taken(self, now):
        return sum(self._holds_place(r, now) for r in self._running.values())

    def _begin(self, mkey, f, is_prefetch, light=False):
        """Under the lock: a read (or a check, f None) starts; returns its job id."""
        job_id = next(self._ids)
        self._running[job_id] = (time.monotonic(), mkey, f, is_prefetch)
        self._stamp(self._servers.get(mkey), light)
        if f is not None:
            self._active[mkey] += 1
            if is_prefetch:
                self._prefetching[mkey] += 1
        return job_id

    def _plan_left(self):
        return self._plan is not None and self._plan_pos < len(self._plan[2])

    def _skip_cached(self):
        """Under the lock: drop the plan's frames that are in the cache (one numpy step)."""
        movie, mkey, frames, rank = self._plan
        frames = frames[~self.cache.present(mkey, rank.size)[frames]]
        self._plan, self._plan_pos = (movie, mkey, frames, rank), 0

    def _wake_needed(self):
        if self._wake_sent:
            return False
        self._wake_sent = True
        return True

    def _finish(self, req):
        """Under the lock: queue req for deliver(); True if the UI must be woken."""
        self._done.append(req)
        return self._wake_needed()

    def _arrived(self, req, f, a, stats):
        """Under the lock: frame f of req is at hand (read, cached or given); when req wants
        statistics that are not made yet, the statistics thread makes them first. True if
        the UI must be woken."""
        req.results[f] = a
        if stats is None and self.analyse is not None and req.wants_stats(f):
            self._stats_jobs.append((req, f))
            if self._stats_thread is None:
                self._stats_thread = threading.Thread(target=self._stats_work, name="frame-stats", daemon=True)
                self._stats_thread.start()
            self._cond.notify_all()
            return False
        req.stats[f] = stats
        req.waiting.discard(f)
        return not req.waiting and self._finish(req)

    def _farther(self, mkey, f):
        """Under the lock: farther(key) for the cache when frame f of movie mkey is
        prefetched: how much farther from the view (in plan places) a cached frame is than
        f. The planned frames nearer than f (all of them, for a frame of another movie) must
        stay; frames of other movies and frames not planned go first."""
        if self._plan is None:
            return None
        pkey, rank = self._plan[1], self._plan[3]
        r = int(rank[f]) if pkey == mkey and f < rank.size else NOT_PLANNED

        def farther(k):
            if k[0] != pkey or k[1] >= rank.size:
                return 2 * NOT_PLANNED
            return int(rank[k[1]]) - r
        return farther

    def _wait_time(self):
        """How long an idle worker may sleep: until a paused prefetch tries again, or a read
        gets stuck (and gives up its place)."""
        now = time.monotonic()
        times = [r[0] + STUCK_S for r in self._running.values() if self._holds_place(r, now)]
        if self._paused_until and self._plan is not None:
            times.append(self._paused_until)
        if now < self._wanted_at + AHEAD_QUIET_S and any(r.priority >= AHEAD for r, _ in self._urgent):
            times.append(self._wanted_at + AHEAD_QUIET_S)
        return max(0.01, min(times) - now) if times else None

    def _next_job(self):
        """Under the lock: (job or None, wake). A job is ("check", movie, key, id), ("plan",
        generation, movie, key, function) or ("read", movie, key, frame, is_prefetch, id).
        Also settles queued frames that meanwhile arrived in the cache or are being read.
        Prefetch leaves one read of the movie free for the view."""
        if self._checks:
            movie = self._checks.pop(0)
            mkey = movie_key(movie)
            return ("check", movie, mkey, self._begin(mkey, None, False, light=None)), False
        now = time.monotonic()
        free = self.workers - self._slots_taken(now)
        reserve = 1 if self.workers > 1 else 0      # left by AHEAD reads (and the prefetch beside them)
        reading = self._user_reading()
        hold_ahead = reading or now < self._wanted_at + AHEAD_QUIET_S
        wake = False
        keep = []
        job = None
        ahead_first = None          # the movie read ahead that has frames still to start: the others wait
        for req, f in self._urgent:
            if req.cancelled:
                continue
            if job is not None:
                keep.append((req, f))
                continue
            key = (req.mkey, f)
            e = self.cache.get(key)
            if e is not None:
                wake |= self._arrived(req, f, *e)
            elif key in self._inflight:
                self._inflight[key].append(req)
            elif free <= 0 or self._active[req.mkey] >= self._limit(req.movie) or (
                    req.priority >= AHEAD and (free <= reserve or len(self._ahead) >= AHEAD_READS
                                               or (reading if req.eager else hold_ahead)
                                               or ahead_first not in (None, req.mkey))):
                keep.append((req, f))
                if req.priority >= AHEAD and ahead_first is None and not self._only_stuck(req.mkey, now):
                    ahead_first = req.mkey      # (one whose reads hang, its share gone, holds none back)
            else:
                self._inflight[key] = [req]
                job = ("read", req.movie, req.mkey, f, False, self._begin(req.mkey, f, False, req.priority >= AHEAD))
                if req.priority >= AHEAD:
                    self._ahead.add(job[-1])
        self._urgent = keep
        if job is None and self._plan_todo is not None and not self._planning:
            self._planning = True
            return ("plan",) + self._plan_todo, wake
        if job is not None or self._plan is None or any(r.priority < AHEAD for r, _ in self._urgent):
            return job, wake
        if self._paused_until:
            if now < self._paused_until:
                return None, wake
            self._unpause()
        movie, mkey, frames, rank = self._plan
        limit = self._limit(movie)
        if (free <= (reserve if self._ahead else 0) or self._prefetching[mkey] >= max(1, limit - 1)
                or self._active[mkey] >= limit):
            return None, wake
        try:
            size = int(movie.width) * int(movie.height) * np.dtype(movie.dtype).itemsize
        except (AttributeError, TypeError):
            size = 0
        failed = self._failed.get(mkey, {})
        while self._plan_pos < len(frames):
            f = int(frames[self._plan_pos])
            self._plan_pos += 1
            key = (mkey, f)
            if key in self._inflight or key in self.cache or now < failed.get(f, 0.0):
                continue
            if size and not self.cache.fits(size, self._farther(mkey, f)):
                self._plan_pos = len(frames)        # the cache is full of nearer frames
                break
            self._inflight[key] = []
            return ("read", movie, mkey, f, True, self._begin(mkey, f, True)), wake
        return None, wake

    def _only_stuck(self, mkey, now):
        """Under the lock: the movie has reads running and all of them have run for STUCK_S."""
        starts = [start for start, k, f, _ in self._running.values() if k == mkey and f is not None]
        return bool(starts) and all(now - start >= STUCK_S for start in starts)

    def _user_reading(self):
        """Under the lock: frames of a request other than AHEAD are waiting or being read: no
        AHEAD read starts (nor, within AHEAD_QUIET_S after one was asked for or read, one not
        eager)."""
        return (any(r.priority < AHEAD and not r.cancelled for r, _ in self._urgent)
                or any(r.priority < AHEAD and not r.cancelled for rs in self._inflight.values() for r in rs))

    def _analyse(self, a):
        try:
            return self.analyse(a)
        except Exception:           # the plane is still shown; its statistics are made when needed
            return None

    def _unpause(self):
        """Under the lock: the paused prefetch goes on, frames that failed meanwhile too."""
        self._paused_until, self._failed_run = 0.0, 0
        self._failed[self._failed_key] = {}
        if self._plan is not None and self._plan[1] == self._failed_key:
            self._skip_cached()

    def _read_done(self, job_id, mkey, f, error, cacheable, is_prefetch):
        """Under the lock: the read slot is free again; remember a frame that failed (or
        could not be kept: a chunk not written yet), so that the prefetch skips it for a
        while, and pause the prefetch when the movie seems gone or reads keep failing (it
        tries again by itself, see _next_job, or as soon as a read started during the pause,
        e.g. the view's, succeeds: the share answers again)."""
        self.reads += 1
        del self._running[job_id]
        light = job_id in self._ahead
        self._ahead.discard(job_id)
        self._active[mkey] -= 1
        if is_prefetch:
            self._prefetching[mkey] -= 1
        now = time.monotonic()
        self._stamp(self._servers.get(mkey), light)
        if error is None and cacheable:
            self._failed.get(mkey, {}).pop(f, None)
        else:                       # read again when the view needs it, or after a while
            self._failed.setdefault(mkey, {})[f] = now + (RETRY_AFTER if error is not None else MISSING_RETRY)
        if mkey != self._failed_key:
            return
        if error is None:
            # (a read that began before the pause may have finished before the share dropped)
            if cacheable and self._paused_until and job_id > self._paused_id:
                self._backoff = 0.0
                self._unpause()
            if is_prefetch:
                self._failed_run = 0
                if not self._paused_until:
                    self._backoff = 0.0
            return
        if is_prefetch:
            self._failed_run += 1
            if self._plan is not None and self._plan[1] == mkey and not self._paused_until and (
                    movie_gone(error) or self._failed_run >= MAX_FAILED_RUN):
                self._backoff = min(MAX_BACKOFF, max(1.0, 2 * self._backoff))
                self._paused_until, self._paused_id = now + self._backoff, next(self._ids)

    def _note_stale(self, movie, mkey):
        """Under the lock: a movie found changed on disk loses its cached frames and its
        prefetch, and is reported (once) to on_changed. True if the UI must be woken."""
        if not is_stale(movie) or mkey in self._stale_seen:
            return False
        self._stale_seen.add(mkey)
        self.cache.drop(mkey)
        if self._plan is not None and self._plan[1] == mkey:
            self._plan = None
        if self._plan_todo is not None and self._plan_todo[2] == mkey:
            self._plan_todo = None
        self._changed.append(movie)
        return self._wake_needed()

    def _plan_job(self, gen, movie, mkey, make):
        """Make the latest plan (outside the lock: it costs O(movie length) numpy work)."""
        try:
            plan = self._make_plan(movie, mkey, make())
        except Exception:           # never kill a worker over a plan: no prefetch then
            plan = None
        with self._cond:
            self._planning = False
            if self._plan_todo is not None and self._plan_todo[0] == gen:
                self._plan_todo = None
                if not is_stale(movie):
                    self._install(plan)
            self._cond.notify_all()

    def _check(self, movie, mkey, job_id):
        try:
            movie.check_changed()
        except Exception:           # e.g. the share is down: not a change
            pass
        with self._cond:
            del self._running[job_id]
            self._checking.discard(mkey)
            wake = self._note_stale(movie, mkey)
            self._cond.notify_all()
        if wake:
            self._wake()

    def _read(self, movie, mkey, f, is_prefetch, job_id):
        try:
            a, cacheable = read_frame(movie, f)
            error = None
        except Exception as e:  # any reader failure is reported to the requests
            a, cacheable, error = None, False, e
        with self._cond:            # the next read may start while this frame is analysed,
            self._read_done(job_id, mkey, f, error, cacheable, is_prefetch)    # so a .dax stream stays busy
            wanted = any(r.wants_stats(f) for r in self._inflight.get((mkey, f), ()))
            self._cond.notify_all()
        stats = None
        if a is not None and self.analyse is not None and wanted:
            stats = self._analyse(a)
        wake = False
        with self._cond:            # (the frame stays in _inflight: it is not read twice)
            if a is not None and cacheable and not is_stale(movie):
                kept = self.cache.put((mkey, f), a, stats, self._farther(mkey, f) if is_prefetch else None)
                if not kept and is_prefetch and self._plan is not None and self._plan[1] == mkey:
                    self._plan_pos = len(self._plan[2])     # the cache is full of nearer frames
            wake |= self._note_stale(movie, mkey)
            for req in self._inflight.pop((mkey, f), []):
                if req.cancelled:
                    continue
                if req.priority < AHEAD:    # the next step through z is asked for once this one is drawn
                    self._wanted_at = self._user_at[self._servers.get(mkey)] = time.monotonic()
                if error is None:
                    wake |= self._arrived(req, f, a, stats)
                    continue
                req.errors[f] = error
                req.waiting.discard(f)
                if not req.waiting:
                    wake |= self._finish(req)
            self._cond.notify_all()
        if wake:
            self._wake()

    def _work(self):
        me = threading.current_thread()
        while True:
            with self._cond:
                while True:
                    if self._stop:
                        return
                    job, wake = self._next_job()
                    if wake or job is not None:
                        break
                    if len(self._threads) - self._busy > 1 and len(self._threads) > self.workers:
                        self._threads.remove(me)    # a spare no longer needed
                        return
                    self._cond.wait(self._wait_time())
                if job is not None:
                    self._busy += 1
                    self._start_threads()           # all taken by stuck reads: a spare
            if wake:
                self._wake()
            if job is None:
                continue
            try:
                if job[0] == "check":
                    self._check(*job[1:])
                elif job[0] == "plan":
                    self._plan_job(*job[1:])
                else:
                    self._read(*job[1:])
            finally:
                with self._cond:
                    self._busy -= 1

    def _stats_work(self):
        """The statistics thread: B&C statistics of planes already read, one at a time."""
        while True:
            with self._cond:
                while not self._stop and not self._stats_jobs:
                    self._cond.wait()
                if self._stop:
                    return
                req, f = self._stats_jobs.pop(0)
                self._stats_busy = True
            a = req.results[f]
            s = self._analyse(a)
            wake = False
            with self._cond:
                self._stats_busy = False
                if s is not None:
                    self.cache.add_stats((req.mkey, f), a, s)
                if not req.cancelled:
                    req.stats[f] = s
                    req.waiting.discard(f)
                    wake = not req.waiting and self._finish(req)
                self._cond.notify_all()
            if wake:
                self._wake()
