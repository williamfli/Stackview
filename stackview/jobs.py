r"""Background file-system jobs (listing folders, reading movie metadata) on plain daemon
threads: a thread pool that is joined at exit (concurrent.futures, QThreadPool) would keep
the closed app alive while a job hangs on a share that stopped answering.

Per location (a drive or \\server\share), at most `per_location` jobs that the user waits
for run at once, the newest first; background jobs (reads ahead) run only while fewer than
`per_location` jobs of any kind run there, lowest rank first. So a share that stops
answering holds a few threads, never all of them, and the user's jobs never wait for
background ones. Threads are kept (`threads`), and more are started, up to `max_threads`,
when all are busy (e.g. stuck on shares that stopped answering). A user job may be held
until a given time (or until promoted).

A NAS server answers nothing else from this PC while it lists a folder cold (a round folder of
the lab NAS: ~2 s for a zarr round of ~210 stores, up to ~5 s, ~1 s for a dax round; 27-80 ms
warm; one connection per PC, for both its shares): reads of the
movie shown must not wait behind listings nobody waits for. So in a `quiet` pool (the
Files dock's listings), background jobs start on a server only when no job of that pool
runs there and `gate` says that the server has had no reads (frames, by the FrameLoaders;
metadata, by the metadata pool) queued or running for a while (quiet()): one at a time,
between the user's reads. One that started cannot be stopped: hooks run just before it (the
metadata reader then checks the movies it read ahead there, so opening one meanwhile needs
nothing from the server), and as they take a while (requests on the server), the gate is
asked again after them (a step through z made meanwhile goes first). One failing as if its
share were down (Job.halts) halts the others of its location until the pool's owner has
counted that failure (Pool.resume), so that a share failing at once is not sent a burst of
them. Nor does one start for USER_QUIET_S after the user did something
in the Files dock or opened a movie (what they do next may need the server; REMOTE_QUIET_S
after a remote command, as the next one comes from the user's words to Claude), and the end
of the reads of the movie shown counts as such (the user may move on then): long enough that
a user looking at a movie in memory rarely meets one (a click during one waits for it).
Reads that say nothing of what the user does next (activity()'s third time: the planes of
the neighbours read ahead, the metadata read ahead) hold a listing back only while they run
and QUIET_S after; a check of the movie shown for a change on disk and a prefetch planned
(at every step through z, also of a movie in memory) only while they run.

An experiment's listings (the Files dock lists every round of an experiment it shows) are
background listings too, one at a time with the others, but under a rule of their own
(wait_load), as the user asked for them by showing the experiment: they start soon, without
ever holding up what the user waits for. Not while reads the user waits for (sources'
load_activity: the frames of the movie shown or opening, the metadata of a movie opening;
the user's own listings, in the pool) or reads ahead (the movies likely opened next: they go
first) are queued or running on the server, nor within LIST_QUIET_S after such a read, nor
within after_user() after the user's last action (user_active: a click, a key, an open,
Next/Previous, a stackctl command; and a step through the movie shown, calm_load, read from
memory or not: the next step, press or click may need the server; LIST_AFTER_USER_S, 6 s, or
three times the median cold listing measured on the slowest server: a zarr round took ~2 s
on the lab NAS, up to ~5 s, and the user's next click often comes a few seconds later), nor
until the user's first action, or for START_QUIET_S, after a window opens (calm_start: this
process's own, not shared, and not said to be the user's), so that stepping through z or
FOVs is never interrupted and loading resumes a moment after it stops; and while the movie
shown is prefetched there, slice_s() (PREFETCH_SLICE_S, or two median cold listings there)
after the last background listing there ended: the prefetch and the listings share the
server, slice by slice. load_hold says why the next one waits (USER: for the user, START: for
the user's first action in a window just opened), so that the Files dock says so (or nothing
yet). The idle rule above (QUIET_S, USER_QUIET_S, REMOTE_QUIET_S) is for the other listings
nobody waits for.

The NAS connection is the PC's, not the window's: with `share(folder)` (the settings folder,
which all the user's windows use) the gate of every StackView process of the user sees the
others' reads, calm and listings (a small file per process in folder\gate, written when that
changes, and every HEARTBEAT_S while reads or a listing run there; removed when it says
nothing any more, and when the process's last window closes: unshare), and a named mutex per
server lets one background listing at a time run there across them all; a process whose
listing waits for another's says so (its state's "waiting") and waits on the mutex (LOCK_WAIT_S
at most: it takes it as soon as the other's listing ends, rather than noticing that by reading
the other's state), and the other gives way for YIELD_S once its listing ends, so that two
windows loading experiments take turns, the server never idle between them. Just before a
background listing begins, the other processes' states are read afresh (a few small local
files): a step the user made in another window a moment before holds it back too, and the
calm after what they did there (after_user) too. (A movie read ahead in another window is not
checked before this window's listing: opened during it, its check waits for it, ~2 s for a
zarr round.)
"""
import ctypes
import itertools
import json
import ntpath
import os
import sys
import threading
import time
import weakref
from collections import Counter

QUIET_S = 0.5                   # a server without reads this long (and USER_QUIET_S) may get a background listing
POLL_S = 0.1                    # ... asked again this often while it has reads
USER_QUIET_S = 30.0             # nor during this long after the user did something (user_active): 5 s
#                                 left a click 5-10 s after the movie shown was in memory waiting 2-3 s
REMOTE_QUIET_S = 60.0           # ... after a remote command (the next comes typed to Claude)
GONE_S = 60.0                   # a process's state file this old is removed (the process ended)
SHARE_S = 0.2                   # the others' state is read this often while a background listing here waits
STALE_S = 2.0                   # a state of reads or a listing running not rewritten this long is ignored
HEARTBEAT_S = 1.0               # ... so it is rewritten this often (a state of times only holds by itself)
WANTED_S = 1.0                  # the others' state is read while a background listing asked this recently
LIST_QUIET_S = 1.5              # an experiment's listing waits this long after a read the user waited for, or a
#                                 step through z (wait_load): ~ the pause between two steps through z
LIST_AFTER_USER_S = 6.0         # ... and this long after the user's last action (user_active: a click or key in the
#                                 Files dock, an open, Next/Previous, a stackctl command), or LIST_AFTER_MEDIANS times
LIST_AFTER_MEDIANS = 3.0        # the median cold listing measured on a server, if longer: a click a few seconds
#                                 after the one before never meets a round being listed (a zarr round of the lab NAS:
#                                 1.9 s on 2026-10-27, up to 4.7 s; a listing that began cannot be stopped)
PREFETCH_SLICE_S = 2.0          # ... and this long after a listing ended there while the movie shown is prefetched
SLICE_MEDIANS = 2.0             # there, or this many median cold listings there, if longer: the movie is read within
#                                 ~1.15x its time alone, the experiment loaded within ~1.1-1.2x (simulated zarr rounds
#                                 of 2026-10-27: 3.8 s; 2 s left the movie 1.55x)
TYPICAL_LISTING_S = 1.9         # the cold listing assumed on a server until MEDIAN_OF listings were measured there
MEDIAN_OF = 3                   # (the lab NAS on 2026-10-27: zarr rounds a median of 1.9 s; dax rounds 0.8-1.1 s)
COLD_LISTING_S = 0.15           # a background listing shorter than this was not cold (a small folder, a warm one):
#                                 not counted; the last LISTINGS_KEPT of a server are
LISTINGS_KEPT = 20
YIELD_S = 2 * SHARE_S + POLL_S  # a process that ended a background listing on a server gives way there this long
#                                 to another process waiting to list there (else it takes the mutex again at once:
#                                 the other would wait for its whole experiment's load): long enough for the other
#                                 to read that it ended (SHARE_S) and ask again (POLL_S)
WAITING_S = 0.5                 # ... which says so in its state file while it asked this lately
HALT_S = 2.0                    # a background job failing as if its share were down (Job.halts) halts the others of
#                                 its location until its pool's owner has counted it (Pool.resume), this long at most
LOCK_WAIT_S = 1.0               # a background listing waits this long at most for another process's on its server
#                                 (then asks again), taking the server's mutex as soon as that one ends
USER, START = "user", "start"   # why an experiment's listing waits (Gate.load_hold): for the user; for the user's
#                                 first action in a window just opened (calm_start)


def quiet():
    """How long a server must have had no reads before a background listing there."""
    return max(QUIET_S, USER_QUIET_S)


def location(path):
    r"""The drive or \\server\share a path is on: its jobs hang together."""
    return ntpath.splitdrive(path)[0].casefold()


def server(path):
    r"""The server a path is on (\\server for a share, else its drive): one connection,
    which a cold listing holds up for every share of that server."""
    drive = ntpath.splitdrive(path)[0].replace("/", "\\")
    if drive[:8].upper() == "\\\\?\\UNC\\":
        drive = "\\\\" + drive[8:]
    if drive.startswith("\\\\") and drive[2:3] not in ("?", "."):
        return "\\\\" + drive[2:].split("\\")[0].casefold()
    return drive.casefold()


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = ctypes.c_void_p
    k.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
    k.WaitForSingleObject.restype = ctypes.c_uint32
    k.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    k.ReleaseMutex.argtypes = (ctypes.c_void_p,)
    return k


class Gate:
    """Where reads go on: sources (FrameLoaders, the metadata pool) answer activity(server)
    -> (reads there queued or running now, when one was last asked for, began or ended) and
    servers() (those they have read from). Hooks run just before a background listing holds
    a server up (see listing)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sources = weakref.WeakSet()
        self._hooks = []                # weakref.WeakMethod of hook(server)
        self._listing = {}              # server -> when the background listing running there began
        self._ended = {}                # server -> when the last background listing there ended
        self._calm_until = 0.0          # no background listing before then (time.monotonic)
        self._load_calm = 0.0           # ... no experiment's listing (wait_load): the calm after the user, shared
        self._start_calm = False        # ... nor while a window just opened waits for the user's first action
        self._start_until = 0.0         #     (calm_start), until then: this process's own, not shared
        self._took = {}                 # server -> the last cold background listings' durations there (s)
        self._dir = None                # shared with the other processes there (see share)
        self._tag = ""                  # ... and the names of the mutexes
        self._others = (0.0, [])        # (time.monotonic read, the other processes' states)
        self._asked = 0.0               # when wait() last ran (the others' state is read meanwhile)
        self._poke = threading.Event()  # wakes the sharing thread
        self._mutexes = {}              # server -> named mutex handle (Windows)
        self._elsewhere = {}            # server -> time.monotonic before which another process lists there
        self._waiting = {}              # server -> when a background listing here last waited for another
        #                                 process's there (the others give way: YIELD_S)
        self._k32 = None
        self._thread = None             # the sharing thread
        self._users = 0                 # windows of this process sharing (share / unshare)
        self._file_lock = threading.Lock()      # the state file: written, or removed for good

    def add(self, source):
        with self._lock:
            self._sources.add(source)

    def discard(self, source):
        with self._lock:
            self._sources.discard(source)

    def add_hook(self, method):
        """method(server) runs on a listing's thread just before a background listing on
        `server` begins (the server then answers nothing else for ~1-2 s)."""
        with self._lock:
            self._hooks.append(weakref.WeakMethod(method))

    def remove_hook(self, method):
        """The hook added with add_hook runs no more (its window closed)."""
        with self._lock:
            self._hooks = [h for h in self._hooks if h() is not None and h() != method]

    def listing(self, server):
        """When the background listing running on `server` began (time.monotonic), or None."""
        with self._lock:
            return self._listing.get(server)

    def _begin_listing(self, server, hooks=True):
        """On the thread of a background listing about to begin: 0 if another process lists
        on that server and did not end within LOCK_WAIT_S (the listing waits), else its hooks
        run (hooks False: a job that holds the server up for no time, e.g. modification times,
        runs none) and 1, or 2 when it waited for the other's listing to end (what the gate
        says may have changed meanwhile: it is asked again, Pool._still_free)."""
        got = self._lock_server(server)
        if not got:
            with self._lock:
                self._elsewhere[server] = time.monotonic() + POLL_S
            self._wants(server)
            return 0
        with self._lock:
            self._waiting.pop(server, None)
            self._listing[server] = time.monotonic()
            self._hooks = [h for h in self._hooks if h() is not None]
            hooks = [h() for h in self._hooks] if hooks else []
        self.poke()
        for hook in hooks:
            if hook is not None:
                try:
                    hook(server)
                except Exception:       # (a hook never stops the listing)
                    pass
        return got

    def _end_listing(self, server, ran=True, took=None):
        """The background listing on `server` ended (ran False: it did not begin after all,
        the gate closing meanwhile: no end is recorded, so no prefetch slice starts); took: how
        long it held the server (a folder listed), counted once it was cold (COLD_LISTING_S)."""
        with self._lock:
            self._listing.pop(server, None)
            if ran:
                self._ended[server] = time.monotonic()
            if took is not None and took >= COLD_LISTING_S:
                kept = self._took.setdefault(server, [])
                kept.append(took)
                del kept[:-LISTINGS_KEPT]
        self._unlock_server(server)
        self.poke()

    def typical(self, server):
        """The median of the last cold background listings on `server` (TYPICAL_LISTING_S
        until MEDIAN_OF were measured): how long the next one there holds it up."""
        with self._lock:
            kept = sorted(self._took.get(server, ()))
        if len(kept) < MEDIAN_OF:
            return TYPICAL_LISTING_S
        n = len(kept)
        return kept[n // 2] if n % 2 else (kept[n // 2 - 1] + kept[n // 2]) / 2

    def after_user(self):
        """How long an experiment's listing waits after the user's last action (user_active):
        LIST_AFTER_USER_S, or LIST_AFTER_MEDIANS times the median cold listing of the slowest
        server measured (or assumed: TYPICAL_LISTING_S), if longer."""
        with self._lock:
            servers = list(self._took)
        typical = max([self.typical(s) for s in servers] or [TYPICAL_LISTING_S])
        return max(LIST_QUIET_S, LIST_AFTER_USER_S, LIST_AFTER_MEDIANS * typical)

    def slice_s(self, server):
        """The prefetch's slice of `server` between two background listings there while the
        movie shown is prefetched there: PREFETCH_SLICE_S, or SLICE_MEDIANS times the median
        cold listing there, if longer (wait_load)."""
        return max(PREFETCH_SLICE_S, SLICE_MEDIANS * self.typical(server))

    def calm(self, seconds):
        """No background listing on any server for this long (e.g. a window just opened:
        its first movie, clicked or sent by stackctl, gets the servers first)."""
        with self._lock:
            self._calm_until = max(self._calm_until, time.monotonic() + seconds)
        self.poke()

    def calm_load(self, seconds):
        """No experiment's listing on any server for this long (wait_load), here or in the
        user's other windows: the user did something (a step through the movie shown)."""
        with self._lock:
            self._load_calm = max(self._load_calm, time.monotonic() + seconds)
        self.poke()

    def calm_start(self, seconds):
        """A window opened: no experiment's listing for this long, unless the user does
        something first (user_active): then for after_user() after that (a stackctl open that
        started StackView: after its open; the window's first movie has the share first). Not
        shared with the user's other windows (the new window's reads hold theirs back, as any
        reads do), nor the user's (load_hold: START)."""
        with self._lock:
            self._start_until = max(self._start_until, time.monotonic() + seconds)
            self._start_calm = True

    def user_active(self, remote=False, own=True):
        """The user did something (a click or key in the window, an open; remote: a remote
        command): what comes next may need a server, which a listing nobody waits for would
        hold up (an experiment's: for after_user(), the user's next click may come seconds
        later; the other listings nobody waits for: USER_QUIET_S, REMOTE_QUIET_S). own False:
        done for the user, not by them (a folder listed for them arrives, the view lays out a
        folder): it does not end the calm of a window just opened (calm_start)."""
        after = self.after_user()
        with self._lock:
            now = time.monotonic()
            if own and self._start_calm:
                self._start_calm, self._start_until = False, 0.0
            self._load_calm = max(self._load_calm, now + after)
        self.calm(max(USER_QUIET_S, REMOTE_QUIET_S) if remote else USER_QUIET_S)

    def wait(self, server, fresh=False):
        """0 if a background listing may start on `server` now, else the seconds to wait
        before asking again. fresh: the other processes' states read now (just before the
        listing begins), not those the sharing thread read lately."""
        if fresh:
            self._read_others_now()
        now = time.monotonic()
        with self._lock:
            sources = list(self._sources)
            calm = self._calm_until
            elsewhere = self._elsewhere.get(server, 0.0)
        if elsewhere > now:
            return elsewhere - now
        if self._yields(server, now):
            return POLL_S
        last = light = 0.0
        for s in sources:
            busy, when, *rest = s.activity(server)
            if busy:
                return POLL_S
            last = max(last, when)
            light = max(light, rest[0] if rest else 0.0)
        here = max(0.0, max(last + quiet(), light + QUIET_S, calm) - now)
        return max(here, self._wait_others(server, now))

    def wait_load(self, server, fresh=False):
        """0 if an experiment's listing may start on `server` now, else the seconds to wait
        before asking again (see the module docstring; fresh: as for wait). Another process's
        listing there does not count: the mutex waits for it (_begin_listing)."""
        return self.load_hold(server, fresh)[0]

    def load_hold(self, server, fresh=False):
        """(wait_load, why it waits: USER, for the user: reads they wait for or reads ahead
        there, the calm after what they did or a step, here or in another window; START, for
        the calm of this window just opened, where the user did nothing yet (calm_start); ""
        otherwise: no wait, the prefetch's slice, another process's listing): the Files dock
        says loading is paused for the user (USER), and says nothing yet for START."""
        if fresh:
            self._read_others_now()
        now = time.monotonic()
        with self._lock:
            sources = list(self._sources)
            calm = self._load_calm
            start = self._start_until if self._start_calm else 0.0
            elsewhere = self._elsewhere.get(server, 0.0)
            ended = self._ended.get(server, 0.0)
        if elsewhere > now:
            return elsewhere - now, ""
        if self._yields(server, now):
            return POLL_S, ""
        until, prefetch = calm, False
        for s in sources:
            user, user_at, ahead, ahead_at, pre = load_activity(s, server)
            if user or ahead:
                return POLL_S, USER
            until = max(until, user_at + LIST_QUIET_S, ahead_at + QUIET_S)
            prefetch |= pre
        others, pre, end = self._wait_others_load(server, now)
        user, start = max(0.0, until - now, others), max(0.0, start - now)
        if prefetch or pre:
            until = max(until, max(ended, end) + self.slice_s(server))
        wait = max(0.0, until - now, others, start)
        return wait, "" if wait <= 0 else USER if user >= wait else START if start >= wait else ""

    # ---- shared with the user's other StackView processes ------------------------------------
    def _wants(self, server):
        """A background listing here waits for another process's on `server`: said in this
        process's state, so that the other gives way once its listing ends (_yields)."""
        now = time.monotonic()
        with self._lock:
            new = now - self._waiting.get(server, -WAITING_S) >= WAITING_S
            self._waiting[server] = now
        if new:
            self.poke()

    def _yields(self, server, now):
        """Whether a background listing here gives way on `server` to another process's that
        waits to list there: this process ended one there within YIELD_S (the mutex freed, it
        would take it again at once), so that the user's windows take turns there."""
        if self._dir is None:
            return False
        with self._lock:
            ended = self._ended.get(server, 0.0)
        if now - ended >= YIELD_S:
            return False
        for st in self._others[1]:
            try:
                if server in st.get("waiting", ()):
                    return True
            except (TypeError, AttributeError):
                continue
        return False

    def share(self, folder):
        """Share the reads, calm and background listings with the other processes that
        share the same folder (see the module docstring). Each window sharing counts, until
        it calls unshare(). False if the folder cannot be used."""
        d = os.path.join(folder, "gate")
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            return False
        import hashlib            # (OpenSSL's DLL, ~30 ms: imported on a thread at the window's first paint)
        user = os.environ.get("USERNAME") or os.environ.get("USER")
        if not user:              # (getpass: ~45 ms to import; Windows always sets USERNAME)
            import getpass
            user = getpass.getuser()
        tag = hashlib.sha256(f"{user.casefold()}|{os.path.normcase(os.path.abspath(folder))}".encode()).hexdigest()
        with self._lock:
            self._users += 1
            if self._dir == d:
                return True
            old, self._dir, self._tag, self._others = self._dir, d, tag[:16], (0.0, [])
            start = self._thread is None
            if start:
                self._thread = threading.Thread(target=self._share_loop, daemon=True, name="stackview-gate")
        if old is not None:
            _remove(os.path.join(old, f"{os.getpid()}.json"))
        _remove_gone(d, os.path.join(d, f"{os.getpid()}.json"))
        if start:
            self._thread.start()
        self.poke()
        return True

    def unshare(self, every=False):
        """A window that shared closes (every: the process ends): once no window of this
        process shares, its state file is removed now (the process may end at once, with
        os._exit: nothing would remove it) and no longer written."""
        with self._lock:
            self._users = 0 if every else max(0, self._users - 1)
            if self._users:
                return
            d, self._dir = self._dir, None
        if d is not None:
            with self._file_lock:       # (not while the sharing thread writes it)
                _remove(os.path.join(d, f"{os.getpid()}.json"))

    def poke(self):
        """Activity began (or a listing, or a calm): tell the other processes soon."""
        if self._dir is not None:
            self._poke.set()

    def _state(self):
        """(What the other processes must know of this one, in wall-clock times, or None when
        nothing here holds them back; whether reads or a listing run here: then it must be
        rewritten every HEARTBEAT_S to count; the time.monotonic when it says nothing any more
        otherwise; its gist: what, changed, makes it worth writing again)."""
        now = time.monotonic()
        offset = time.time() - now
        with self._lock:
            sources = list(self._sources)
            listing = list(self._listing)
            calm, load_calm = self._calm_until, self._load_calm
            ended = dict(self._ended)
            waiting = sorted(k for k, t in self._waiting.items() if now - t < WAITING_S)
        ended = {k: t for k, t in ended.items() if now - t < self.slice_s(k)}
        servers, loads, live, until = {}, {}, bool(listing or waiting), max(calm, load_calm)
        for s in sources:
            for server in list(s.servers()):
                busy, when = s.activity(server)[:2]
                user, user_at, ahead, ahead_at, pre = load_activity(s, server)
                if not (busy or now - when < max(quiet(), LIST_QUIET_S) or user or ahead or pre
                        or now - ahead_at < QUIET_S):
                    continue
                b, w = servers.get(server, (False, 0.0))
                servers[server] = (b or busy, max(w, when))
                u, ua, a, aa, p = loads.get(server, (False, 0.0, False, 0.0, False))
                loads[server] = (u or user, max(ua, user_at), a or ahead, max(aa, ahead_at), p or pre)
                live |= busy
                until = max(until, when + quiet(), user_at + LIST_QUIET_S, ahead_at + QUIET_S)
        if not servers and not listing and not waiting and calm <= now and load_calm <= now:
            return None, False, now, None
        gist = (sorted((k, b, None if b else w) for k, (b, w) in servers.items()), sorted(listing), calm,
                sorted((k, u, None if u else ua, a, None if a else aa, p) for k, (u, ua, a, aa, p) in loads.items()),
                load_calm, sorted(ended.items()), waiting)
        return ({"pid": os.getpid(), "servers": {k: [b, w + offset] for k, (b, w) in servers.items()},
                 "listing": listing, "calm": max(calm, now) + offset,
                 "load": {k: [u, ua + offset, a, aa + offset, p] for k, (u, ua, a, aa, p) in loads.items()},
                 "load_calm": max(load_calm, now) + offset, "ended": {k: t + offset for k, t in ended.items()},
                 "waiting": waiting},
                live, until, gist)

    def _share_loop(self):
        """Write this process's state while it holds the others back (removed when it says
        nothing any more): when it changes (reads begin or end on a server, a listing begins
        or ends, a calm begins), and every HEARTBEAT_S while reads or a listing run here (a
        state of times only, e.g. a calm, holds by itself: it is not rewritten, so an idle
        window costs nothing); read the others' while a background listing here waits."""
        wrote, said, at, live, until = None, None, 0.0, False, 0.0
        while True:
            now = time.monotonic()
            timeout = None if wrote is None else max(0.02, (at + HEARTBEAT_S if live else until) - now)
            if now - self._asked < WANTED_S:
                timeout = SHARE_S if timeout is None else min(timeout, SHARE_S)
            self._poke.wait(timeout)
            self._poke.clear()
            try:
                with self._file_lock:
                    d = self._dir
                    if d is None:       # no window shares any more: unshare removed the file
                        wrote = None
                        continue
                    mine = os.path.join(d, f"{os.getpid()}.json")
                    state, live, until, gist = self._state()
                    if wrote is not None and (state is None or wrote != mine):
                        _remove(wrote)      # (nothing to say, or another folder now)
                        wrote = None
                    if state is not None and (wrote is None or gist != said
                                              or (live and time.monotonic() - at >= HEARTBEAT_S - 0.05)):
                        _write(mine, state)
                        wrote, said, at = mine, gist, time.monotonic()
                if time.monotonic() - self._asked < WANTED_S:
                    self._others = (time.monotonic(), self._read_others(d, mine))
            except Exception:           # never stops sharing (e.g. a file locked for a moment)
                pass
            time.sleep(0.02)            # (pokes come in bursts, e.g. a key held on the z slider)

    def _read_others_now(self):
        """The other processes' states read now (on the calling thread: a few small local files)."""
        d = self._dir
        if d is not None:
            try:
                self._others = (time.monotonic(), self._read_others(d, os.path.join(d, f"{os.getpid()}.json")))
            except Exception:           # (as the sharing thread: never fails the caller)
                pass

    def _read_others(self, d, mine):
        out, wall = [], time.time()
        try:
            entries = [e for e in os.scandir(d) if e.name.endswith(".json") and e.path != mine]
        except OSError:
            return out
        for e in entries:
            try:
                age = wall - e.stat().st_mtime
                if age > GONE_S:
                    _remove(e.path)         # (a process that ended without removing it: killed)
                    continue
                with open(e.path, encoding="utf-8") as f:
                    st = json.load(f)
                if not (isinstance(st, dict) and isinstance(st.get("servers"), dict)):
                    continue
                live = bool(st.get("listing")) or bool(st.get("waiting")) or any(
                    isinstance(v, list) and v and v[0] is True for v in st["servers"].values())
                if live and age > STALE_S:
                    continue                # not rewritten: its process ended or hangs
                out.append(st)
            except (OSError, ValueError):
                continue
        return out

    def _wait_others(self, server, now):
        """What the other processes ask of a background listing on `server`: the seconds
        to wait (0: nothing)."""
        if self._dir is None:
            return 0.0
        self._asked = now
        read, others = self._others
        if now - read > 2 * SHARE_S + 0.1:
            self._poke.set()
            return POLL_S               # not known yet: ask again
        wall, out = time.time(), 0.0
        for st in others:
            try:
                busy, when = st["servers"].get(server, (False, 0.0))
                if server in st.get("listing", ()):
                    self._wants(server)
                    return POLL_S
                if busy:
                    return POLL_S
                out = max(out, float(when) + quiet() - wall, float(st.get("calm", 0.0)) - wall)
            except (TypeError, ValueError, AttributeError):
                continue
        return max(0.0, out)

    def _wait_others_load(self, server, now):
        """What the other processes ask of an experiment's listing on `server` (wait_load):
        (seconds to wait, whether one prefetches there, when a background listing of theirs
        ended there last, in time.monotonic)."""
        if self._dir is None:
            return 0.0, False, 0.0
        self._asked = now
        read, others = self._others
        if now - read > 2 * SHARE_S + 0.1:
            self._poke.set()
            return POLL_S, False, 0.0              # not known yet: ask again
        wall, out, prefetch, ended = time.time(), 0.0, False, 0.0
        for st in others:
            try:
                if server in st.get("listing", ()):
                    self._wants(server)     # (it gives way once it ends; the mutex waits for that end)
                load = st.get("load")
                if not isinstance(load, dict):     # (an older StackView: its reads as the user's)
                    busy, when = st["servers"].get(server, (False, 0.0))
                    if busy:
                        return POLL_S, False, 0.0
                    out = max(out, float(when) + LIST_QUIET_S - wall)
                    continue
                user, user_at, ahead, ahead_at, pre = load.get(server, (False, 0.0, False, 0.0, False))
                if user or ahead:
                    return POLL_S, False, 0.0
                out = max(out, float(user_at) + LIST_QUIET_S - wall, float(ahead_at) + QUIET_S - wall,
                          float(st.get("load_calm", 0.0)) - wall)
                prefetch |= bool(pre)
                ended = max(ended, float(st.get("ended", {}).get(server, 0.0)) - wall + now)
            except (TypeError, ValueError, AttributeError):
                continue
        return max(0.0, out), prefetch, ended

    def _lock_server(self, server):
        """Take the mutex of background listings on `server` (shared by the processes): 1 at
        once, 2 after another process's listing ended (waited for LOCK_WAIT_S at most, saying
        so: _wants), 0 if it did not end."""
        if self._dir is None or sys.platform != "win32":
            return 1
        try:
            with self._lock:
                if self._k32 is None:
                    self._k32 = _kernel32()
                h = self._mutexes.get(server)
                if h is None:
                    import hashlib
                    name = hashlib.sha256(f"{self._tag}|{server}".encode()).hexdigest()[:24]
                    h = self._mutexes[server] = self._k32.CreateMutexW(None, False, f"Local\\stackview-list-{name}")
            if not h:
                return 1
            if self._k32.WaitForSingleObject(h, 0) in (0, 0x80):      # (0x80: its holder ended)
                return 1
            self._wants(server)
            return 2 if self._k32.WaitForSingleObject(h, int(LOCK_WAIT_S * 1000)) in (0, 0x80) else 0
        except (OSError, AttributeError):
            return 1

    def _unlock_server(self, server):
        h = self._mutexes.get(server)
        if h and self._k32 is not None:
            self._k32.ReleaseMutex(h)   # (fails harmlessly if it was not taken: not shared then)


def _write(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    for attempt in range(3):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:         # a reader has it open just now
            time.sleep(0.005)
    _remove(tmp)


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _remove_gone(d, mine):
    """Remove the state files in folder d (and their .tmp) of processes that ended without
    removing them (killed): not rewritten for GONE_S."""
    try:
        old = [e.path for e in os.scandir(d) if e.name.endswith((".json", ".tmp")) and e.path != mine
               and time.time() - e.stat().st_mtime > GONE_S]
    except OSError:
        return
    for path in old:
        _remove(path)


def load_activity(source, server):
    """(reads the user waits for queued or running on `server`, when one was last asked for or
    ended, reads ahead queued or running there, when one last began or ended, whether the
    movie shown is prefetched there) of a source of the gate (see Gate.wait_load); a source
    without load_activity: its reads as the user's."""
    la = getattr(source, "load_activity", None)
    if la is not None:
        return la(server)
    busy, when = source.activity(server)[:2]
    return busy, when, False, 0.0, False


gate = Gate()


class Job:
    """fn() run on a pool thread; then done(job) on that thread, unless the job was
    cancelled first. result, or error (the exception fn raised). A user job held until
    `hold_until` (time.monotonic) waits until then, or until promoted."""
    _order = itertools.count()

    def __init__(self, fn, path, background=False, rank=0.0, done=None, hold_until=0.0):
        self.fn, self.done = fn, done
        self.location = location(path)
        self.server = server(path)
        self.background = background
        self.rank = rank
        self.hold_until = hold_until
        self.seq = next(self._order)
        self.rule = None                # "load": a background job of a quiet pool waits for gate.wait_load
        self.hooks = True               # ... and the gate's hooks run before it (see Gate.add_hook)
        self.halts = None               # halts(error): a background job failing so halts the background jobs
        #                                 of its location until Pool.resume (or HALT_S)
        self.result = self.error = None
        self.started = self.finished = self.cancelled = False


class Pool:
    def __init__(self, name, threads=4, max_threads=8, per_location=2, quiet=False):
        """quiet: background jobs wait for the gate (see the module docstring)."""
        self.name = name
        self.keep_threads, self.max_threads, self.per_location = threads, max_threads, per_location
        self.quiet = quiet
        self.threads = []               # alive or recently ended (pruned on submit)
        self._cond = threading.Condition()
        self._pending = []
        self._user = Counter()          # location -> user jobs running
        self._all = Counter()           # location -> jobs running
        self._servers = Counter()       # server -> jobs running
        self._user_servers = Counter()  # ... user jobs running
        self._active = {}               # server -> when a user job there was last submitted or ended
        self._light = {}                # ... a background job (a read ahead: see Gate)
        self._halted = {}               # location -> time.monotonic until which no background job starts there
        self._wait = None               # when the workers look again for a job held or gated (s)
        self._idle = 0

    def submit(self, job):
        with self._cond:
            self._pending.append(job)
            (self._light if job.background else self._active)[job.server] = time.monotonic()
            self.threads[:] = [t for t in self.threads if t.is_alive()]
            if len(self.threads) < self.keep_threads or (self._idle == 0 and len(self.threads) < self.max_threads):
                t = threading.Thread(target=self._work, daemon=True, name=self.name)
                t.start()
                self.threads.append(t)
            self._cond.notify_all()
        gate.poke()
        return job

    def cancel(self, job):
        """A job not started is dropped; a running one finishes without done()."""
        if job is None:
            return
        with self._cond:
            job.cancelled = True
            if not job.started and job in self._pending:
                self._pending.remove(job)

    def promote(self, job):
        """A background (or held) job becomes a job the user waits for now (one not
        started yet is taken first; a running one keeps its place)."""
        with self._cond:
            if job.background or job.hold_until:
                job.background, job.hold_until = False, 0.0
                if not job.started:
                    job.seq = next(Job._order)      # the newest: taken first
                    self._cond.notify_all()

    def hold(self, held, until):
        """The user jobs held and not started among `held` wait until `until` at least (or
        until promoted)."""
        with self._cond:
            for job in held:
                if job.hold_until and not job.started:
                    job.hold_until = max(job.hold_until, until)
            self._cond.notify_all()

    def rerank(self, ranks):
        """New ranks for background jobs not started ({job: rank})."""
        with self._cond:
            for job, rank in ranks.items():
                job.rank = rank
            self._cond.notify_all()

    def resume(self, location):
        """Background jobs start on `location` again (a failure that halted them was counted: Job.halts)."""
        with self._cond:
            if self._halted.pop(location, None) is not None:
                self._cond.notify_all()

    def activity(self, server):
        """(jobs on `server` waiting or running, when a user job / a background job there was
        last submitted or ended): the gate's question to a pool of reads."""
        with self._cond:
            busy = bool(self._servers[server]) or any(j.server == server for j in self._pending)
            return busy, self._active.get(server, 0.0), self._light.get(server, 0.0)

    def load_activity(self, server):
        """(user jobs on `server` waiting or running, when one was last submitted or ended,
        background jobs there waiting or running, when one was, False): the question of
        gate.wait_load to a pool of reads (the metadata of a movie opening, of movies read ahead)."""
        with self._cond:
            pending = [j.background for j in self._pending if j.server == server]
            running = self._servers[server]
            users = self._user_servers[server]
            return ((users > 0 or (False in pending)), self._active.get(server, 0.0),
                    (running > users or (True in pending)), self._light.get(server, 0.0), False)

    def servers(self):
        with self._cond:
            return list(set(self._active) | set(self._light))

    def _take(self):
        """Under the lock: the newest user job (not held) whose location has a free slot,
        else the background job of lowest rank whose location runs fewer than per_location
        jobs (in a quiet pool: none on its server, which the gate lets through). Sets _wait."""
        best, waits, gates = None, [], {}
        now = time.monotonic()
        users = {j.server for j in self._pending if not j.background}      # (held ones too)
        for j in self._pending:
            if j.hold_until > now:
                waits.append(j.hold_until - now)
            elif j.background and self._halted.get(j.location, 0.0) > now:
                waits.append(self._halted[j.location] - now)
            elif j.background:
                ok = self._all[j.location] < self.per_location
                if ok and self.quiet:
                    g = (j.server, j.rule)
                    if g not in gates:
                        if self._servers[j.server] or (j.rule == "load" and j.server in users):
                            gates[g] = POLL_S       # (an experiment's listing: after the user's of this pool)
                        else:
                            gates[g] = gate.wait_load(j.server) if j.rule == "load" else gate.wait(j.server)
                    ok = gates[g] <= 0
                    if not ok and not self._servers[j.server]:
                        waits.append(gates[g])
                if ok and (best is None or (best.background and (j.rank, j.seq) < (best.rank, best.seq))):
                    best = j
            elif self._user[j.location] < self.per_location and (best is None or best.background or j.seq > best.seq):
                best = j
        self._wait = min(waits) if waits else None
        if best is not None:
            self._pending.remove(best)
        return best

    def _still_free(self, job):
        """After the hooks of a background job of a quiet pool (they ask the server about the
        movies read ahead: 30-300 ms on the NAS), or its wait for another process's listing to
        end, whether the gate still lets it hold the server up: reads the user waits for may
        have been asked for meanwhile (a step through z made just as the gate opened, here or
        in another window: their states read afresh), or a user job of this pool."""
        with self._cond:
            if self._user_servers[job.server] or any(not j.background and j.server == job.server
                                                     for j in self._pending):
                return False
        return (gate.wait_load(job.server, fresh=True) if job.rule == "load"
                else gate.wait(job.server, fresh=True)) <= 0

    def _work(self):
        while True:
            with self._cond:
                job = self._take()
                while job is None:
                    self._idle += 1
                    self._cond.wait(self._wait)     # (a held or gated job: look again then)
                    self._idle -= 1
                    job = self._take()
                job.started = True
                user = not job.background
                self._all[job.location] += 1
                self._user[job.location] += user
                self._servers[job.server] += 1
                self._user_servers[job.server] += user
            listing = self.quiet and not user
            begun = listing and gate._begin_listing(job.server, job.hooks)
            if listing and (not begun or job.cancelled or ((job.hooks or begun == 2) and not self._still_free(job))):
                if begun:                   # the hooks took a while (requests on the server): reads the user
                    gate._end_listing(job.server, ran=False)    # waits for came meanwhile, they go first
                with self._cond:            # (or another process lists there now): it waits (the gate says how long)
                    self._all[job.location] -= 1
                    self._servers[job.server] -= 1
                    job.started = False
                    if not job.cancelled:
                        self._pending.append(job)
                    self._cond.notify_all()
                continue
            began = time.monotonic()
            try:
                job.result = job.fn()
            except Exception as e:          # OSError, or e.g. a NUL in a typed path: the thread lives on
                job.error = e
            finally:
                if listing:                 # (a listing's time measures the server's: Gate.typical)
                    gate._end_listing(job.server, took=time.monotonic() - began if job.hooks and job.error is None
                                      and not job.cancelled else None)
                with self._cond:
                    self._all[job.location] -= 1
                    self._user[job.location] -= user
                    self._servers[job.server] -= 1
                    self._user_servers[job.server] -= user
                    (self._active if user else self._light)[job.server] = time.monotonic()
                    if job.error is not None and not user and job.halts is not None and not job.cancelled:
                        try:
                            if job.halts(job.error):
                                self._halted[job.location] = time.monotonic() + HALT_S
                        except Exception:
                            pass
                    job.finished = True
                    self._cond.notify_all()
            if not job.cancelled and job.done is not None:
                try:
                    job.done(job)
                except RuntimeError:        # its receiver is gone (app closing)
                    pass
