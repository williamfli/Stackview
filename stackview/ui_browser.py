"""The Files dock: a path bar and a lazily listed tree of folders and movies.

Folders are listed in background threads (browse.list_folder, on a jobs.Pool shared by all
browsers), so the UI never waits on a slow share, the user's listings newest first. A share
that stops answering holds at most a few threads (until its timeout), so other folders are
still listed. Nothing is watched: F5 / Refresh lists the open folders again.

On the lab NAS a round folder takes ~2 s to list the first time (a zarr round of ~210 stores;
up to ~5 s; a dax round of ~1270 entries: ~1 s; browse.LISTER asks Windows for names and kinds
only, as quick there as os.scandir), then 27-80 ms for minutes: so the sub-folders of every
folder the user lists (the root, a folder expanded) nearest the selection are listed ahead in
the background (the round after the one shown, the one before; further ones as the selection
moves on); the user's own listings never wait for them.
And the last listing of each folder is kept across sessions (listing_cache), with the
folder's modification time then: a folder shows it at once, and its modification time (one
quick request) tells whether its entries changed since; only then is it listed again, and
the tree is updated in place (rows added and removed; selection, expansion and scroll
position stay). Rows listed ahead are checked the same way when a reveal shows them.

While the NAS lists a folder cold it answers nothing else from this PC, frame reads
included: so listings ahead wait until the server has had no reads and the user did nothing
for a while, one at a time (jobs.Pool quiet, jobs.gate); the folders the reveal of a movie
opened needs, and a folder whose rows shown are found out of date, are listed once the first
image of the movie opened is drawn (release_held), at most REVEAL_HOLD_S after (and only
while the focus is in them). A listing that began cannot be stopped: so few are listed ahead
(not those the cache shows).

An experiment (browse.is_experiment: a folder of rounds, HAL's Experiments folder) that the
dock shows (its root, a folder expanded, the folder of the round of a movie shown) is loaded
instead: every round of it not known to be current is listed (_exp_show), so that moving
through its rounds needs no listing; one experiment at a time. A round whose listing is
kept (in the listing cache, or listed in this session) with the folder's modification time
of now (one quick request a round, asked for all of them at once) is current; the others are
listed one at a time, the round of the focus first, then outward (the next, the previous,
...), each as soon as the user waits for nothing from the server and paused a moment, the
reads ahead done (jobs.Gate.wait_load), sharing the server with the prefetch of the movie
shown. The dock says so below the list ("Loading <project>: 12/40 rounds", once listing its
rounds takes LOAD_NOTE_MS: the modification times alone say nothing; "... (paused while you
browse)" while its next round has waited for the user LOAD_HELD_S), its room kept while
an experiment is shown so that the list never moves, and the round being listed has a busy
mark. An experiment shown again (expanded again, F5, the root again) is checked again (new
rounds, rounds changed: the round being acquired), and every EXPERIMENT_RECHECK_S while it is
shown, then quietly, as listings ahead are. The round of a movie opened in it (any way)
while it loads is left to its load, not listed for the reveal of the movie (a cold listing
after its image would hold up the next press and the first steps through z): its kept rows
show meanwhile, and the selection follows once it is listed (without moving the list when the
user used it meanwhile, or comes over REVEAL_LATE_S after the image with the mouse over it:
they may be aiming at another row: the round left stays expanded then); Next/Previous Movie
meanwhile, and Up and Down in the list while the row still selected is the movie of before,
go by name (by_name: the next FOV's file looked up, one or two quick requests, or read ahead),
as Next/Previous Round do, so that nothing waits for that listing (only past a round's end or a
gap is the round listed for the user: presses made meanwhile go on from the movie reached). (A periodic
check's requests wait as listings ahead do: a round of it is listed after the image, as
elsewhere.) A share whose listings failed (it may be down) is tried again by any request
that works there, or after QUIET_RETRY_S, 2x, 4x ...; the rounds whose modification time it
did not give, or whose listing failed meanwhile, are listed in that pass once it answers.

Next/Previous Round (step_round, find_round) goes to the movie of the same name (the same
FOV) in the next or previous round of the experiment, as the dock lists its rounds, without
waiting for any listing: a round whose listing of this session shows the movie needs no
request, nor a movie read ahead (the open checks its file); any other round is asked for the
file itself (one quick request on the NAS, 21-44 ms; a cold listing of the round: ~2 s).
Rounds without the movie are skipped. Presses made while a round is looked up go on from the
round it finds (one at a time: a key held while the NAS lists a folder repeats ~30 times a
second), and stay at the last (first) round once past it (a round press made from a FOV a
step by name found, not opened yet: that FOV opens when no round further has it). Until the movie a round step opens
is shown, it is the current movie of the next step (Next/Previous Round or Movie), as the
dock may not list its round yet.
"""
import math
import ntpath
import os
import re
import time
from collections import Counter

from PySide6.QtCore import (QAbstractItemModel, QEvent, QItemSelectionModel, QModelIndex, QObject,
                            QPersistentModelIndex, QPoint, QRect, Qt, QTimer, Signal)
from PySide6.QtGui import QPainter, QPalette, QPen
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHBoxLayout, QLabel, QLineEdit, QMenu,
                               QSizePolicy, QStyle, QToolButton, QTreeView, QVBoxLayout, QWidget)

from . import browse, jobs
from .browse import DIR, MOVIES
from .listing_cache import ListingCache

PATH_ROLE = int(Qt.UserRole) + 1
KIND_ROLE = int(Qt.UserRole) + 2
# PySide6 enum arithmetic and comparisons cost ~10-40 us each, and the view calls flags()
# and data() for every visible row on each paint: precompute them.
_DISPLAY, _DECORATION, _TOOLTIP = int(Qt.DisplayRole), int(Qt.DecorationRole), int(Qt.ToolTipRole)
_DIR_FLAGS = Qt.ItemIsEnabled | Qt.ItemIsSelectable
_MOVIE_FLAGS = _DIR_FLAGS | Qt.ItemNeverHasChildren
OPEN_DELAY_MS = 250            # keyboard moves in quick succession open the movie after this pause,
QUICK_OPEN_MS = 180            # a single one (no move REPEAT_S before it) after this, from the release:
#                                longer than the gap between quick taps (~60-150 ms up), so that the
#                                first of them opens nothing either
REPEAT_S = 0.6
HOLD_S = 1.2                   # a key held repeats within this (Windows: after 0.25-1 s, then ~30/s)
MODIFIER_KEYS = {Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_AltGr, Qt.Key_Meta}
SLOW_LISTING_MS = 300          # then the dock says "Listing..."
LIST_THREADS = 4               # listing threads kept, and more (up to MAX_LIST_THREADS) when they are
MAX_LIST_THREADS = 12          # all busy, e.g. stuck on shares that stopped answering (4 per share)
PER_LOCATION = 2               # the user's listings of one drive or \\server\share running at once;
#                                listings ahead: one at a time per server, when it has no reads (jobs)
AHEAD_FOLDERS = 2              # sub-folders of a folder listed ahead besides the one holding the focus:
#                                the nearest it (the next round, the previous one), more as it moves
CHEAP_FOLDER = 200             # a folder of fewer sub-folders than this (and no movies: a share root, a
#                                project, Experiments) lists in ms even cold: shown from the cache, it is
#                                listed again at once, not later (a round: ~1-2 s cold)
REVEAL_HOLD_S = 2.0            # the folders of a movie opened (or out of date) are listed after its first
#                                image, or this long
REVEAL_LATE_S = 1.0            # a reveal arriving this long after the movie's image, the mouse over the list,
#                                selects it without moving the list (the user may be aiming at another row)
AHEAD_FAILS = 2                # listings ahead failing in a row on a share (no listing there working
#                                between them): it may be down, so no more listings ahead there until
#                                a request there works (a listing, a modification time, a file looked
#                                up, a movie's metadata); a single failure is retried
RETRY_RANK = 1e7               # ... once, after the other listings ahead
QUIET_RETRY_S = 30.0           # ... or until this long has passed: then one listing is tried (failing, the
QUIET_RETRY_MAX_S = 480.0      # wait doubles, up to this), so that loading never stays paused for nothing
FOLDER_ERRORS = {2, 3, 5, 267}  # Windows errors of one folder (not found, path not found, access
#                                denied, not a folder), not of its share: that folder is skipped
SAVE_DELAY_MS = 3000           # new listings are saved to the listing cache after this
EXPERIMENT_RANK = -1e6         # an experiment's listings go before the listings ahead (by distance from the focus)
EXPERIMENT_RECHECK_S = 120.0   # an experiment shown is checked again this often (new rounds, the round acquired)
LOAD_TRIES = 2                 # a round whose listing fails (not the folder's own error) is tried this often
STAMP_FAILS = 3                # modification times failing in a row (the share may be down): no more are asked
LOAD_NOTE_MS = 300             # the dock says it loads an experiment once that takes this long (an experiment all
#                                current needs its rounds' modification times only: ~0.3 s for 90 on the NAS)
LOAD_DONE_MS = 1500            # ... and then that it is loaded, this long
LOAD_HELD_S = 1.0              # ... and that it is paused while the user browses once its next round waits this long
#                                for them (jobs.Gate.load_hold: the user's reads, the calm after what they did),
LOAD_HELD_MS = 500             # asked this often while no round is being listed
EXPERIMENT_FRESH_S = 5.0       # an experiment shown again is listed again (its new rounds) unless listed this lately
WANTS_KEPT = 8                 # folders shown not known yet to be experiments, looked at again as rows come
ROUND_WAIT_S = 5.0             # Next/Previous Round waits this long at most for the rounds of its experiment
#                                to be listed (the dock shows another folder)
ROUNDS_NAMED = 5               # a note on the rounds skipped names this many of them at most
UNLISTED, LISTING, LISTED, FAILED = range(4)
_MISSING = object()
_FOV_NUMBER = re.compile(r"^(.*?)(\d+)(\.[^.]*)$")    # a movie's name by its number: Conv_zscan_ 009 .dax
location = jobs.location
_pool = jobs.Pool("stackview-list", LIST_THREADS, MAX_LIST_THREADS, PER_LOCATION, quiet=True)
_threads = _pool.threads


def is_slow(path):
    """Whether folders there may be slow to list (a network share): they are listed ahead
    and their listings kept across sessions. A local disk lists at once."""
    return browse.is_network(path)


def _cheap(entries):
    """Whether a folder whose last listing held these entries (_Nodes, or (name, kind)) is
    quick to list even cold: a few folders, no movies (each with its sidecars on the NAS)."""
    if not entries:
        return False
    kinds = [e.kind if isinstance(e, _Node) else e[1] for e in entries]
    return len(kinds) < CHEAP_FOLDER and all(k == DIR for k in kinds)


def folder_error(err):
    """Whether a listing's error is the folder's own (access denied, deleted since its parent
    was listed), not a sign that its share stopped answering."""
    code = getattr(err, "winerror", None)
    if code is not None:              # (a share that is gone also gives FileNotFoundError: 53, 67)
        return code in FOLDER_ERRORS
    return isinstance(err, (PermissionError, FileNotFoundError, NotADirectoryError))


class _Node:
    __slots__ = ("name", "kind", "parent", "row", "children", "state", "error", "path", "job", "fresh", "retried",
                 "cached", "stamp", "unsure", "loaded", "listed_at", "deferred")

    def __init__(self, name, kind, parent, path):
        self.name, self.kind, self.parent, self.path = name, kind, parent, path
        self.row = 0
        self.children = []
        self.state = UNLISTED if kind == DIR else LISTED
        self.error = None
        self.job = None              # the listing running or waiting
        self.fresh = False           # listed for the user this session (not cached, not listed ahead)
        self.retried = False         # its listing ahead failed once and was tried again
        self.cached = False          # its rows are the listing cache's (an earlier session's): not listed yet
        self.stamp = None            # its modification time when its rows were listed (None: unknown)
        self.unsure = False          # its rows were found out of date while the focus was elsewhere:
#                                      checked again when the focus comes in
        self.loaded = 0.0            # when an experiment's load last listed it or found it current (time.monotonic)
        self.listed_at = 0.0         # when it was last listed (or checked unchanged)
        self.deferred = False        # a round a reveal left to its experiment's load (its kept rows shown):
#                                      not checked nor listed when expanded meanwhile (_exp_lists)


class _Experiment:
    """An experiment being loaded (or loaded) by the dock: one pass over its rounds."""

    def __init__(self, node, name, recheck):
        self.node, self.name = node, name
        self.recheck = recheck       # the periodic check (listings as listings ahead: quietly)
        self.shown = True            # shown since (the root, or expanded): not collapsed meanwhile
        self.stamps = None           # path key -> a round's modification time now (None: its folder's own
        #                              error), once asked
        self.stamps_job = None
        self.unknown = set()         # path keys of the rounds whose time the share did not give (its error):
        #                              neither current nor changed: asked again once it answers
        self.restamped = False       # ... asked again once in this pass (a blip: the share answered the others)
        self.seen = {}               # path key -> a round's modification time found changed by a check meanwhile
        self.done = set()            # the rounds listed, or found current, in this pass (or skipped)
        self.tries = Counter()       # round -> its listings that failed in this pass
        self.share_skipped = set()   # rounds skipped after LOAD_TRIES failures not of their folder (the share
        #                              may be down): listed in this pass after all once it answers (_go_ahead)
        self.finished = False
        self.listing = False         # rounds to list in this pass (its modification times came): said by the dock
        self.held_since = None       # since when its next round waits for the user (no round being listed), or for
        #                              the user's first action in a window just opened (jobs.Gate.calm_start)
        self.held = False            # ... for the user LOAD_HELD_S at least: the dock says so
        self.start = False           # ... for the user's first action: the dock says nothing yet (nothing was done)


class _Lister(QObject):
    """Lists folders on the shared pool (see the module docstring); done is emitted from
    the pool's thread and queued to the UI thread."""
    done = Signal(object)        # the jobs.Job (job.node, job.generation)
    began = Signal(object)       # an experiment's listing begins (its busy mark)
    called = Signal(object)      # a job of call() is done

    def __init__(self, list_folder=browse.list_folder, stamp=browse.folder_stamp, stat_file=os.stat):
        super().__init__()
        self.generation = 0
        self.list_folder = list_folder
        self.stamp = stamp
        self.stat_file = stat_file   # a file looked up by its name (Next/Previous Round)

    def call(self, fn, path, callback):
        """fn() on the pool as a job the user waits for (on `path`'s share): never behind
        listings nobody waits for, and holding an experiment's listings back; then
        callback(job) on the UI thread (job.result, or job.error), unless the job was
        cancelled first."""
        job = jobs.Job(fn, path, False, 0.0, self.called.emit)
        job.callback = callback
        return _pool.submit(job)

    def submit(self, node, background=False, rank=0.0, ahead=False, hold_until=0.0, check=False, exp=None):
        """ahead: a listing ahead (background too); hold_until: a user listing held until then;
        check: the folder's modification time only (job.result); exp: an experiment's listing
        ("load": under jobs.Gate.wait_load's rule; "idle": that of listings ahead). A listing on
        a share takes the folder's modification time first (job.stamp: a change made meanwhile
        then shows as one later)."""
        path, stamped = node.path, is_slow(node.path)
        job = jobs.Job(None, path, background, rank, self._done, hold_until)
        job.node, job.generation, job.ahead, job.check, job.relist, job.stamp = (
            node, self.generation, ahead, check, False, None)
        job.exp, job.stamps, job.running = exp is not None, False, False
        job.rule = "load" if exp == "load" else None
        if background:               # failing, not by the folder's own error (the share may be down): no
            job.halts = lambda err: not folder_error(err)     # listing nobody waits for starts there until
        #                              the dock has counted it (_listed), so that AHEAD_FAILS stop them
        job.fn = (lambda: self.stamp(path)) if check else (lambda: self._read(job, path, stamped))
        return _pool.submit(job)

    def submit_stamps(self, node, paths, background, hold_until=0.0, rank=EXPERIMENT_RANK - 2):
        """The modification times of these folders (an experiment's rounds), one after the
        other: job.result (see _stamps); job.keys, the path keys asked for; job.broke, whether
        it broke off (STAMP_FAILS failed in a row: the share may be down)."""
        job = jobs.Job(None, node.path, background, rank, self._done, hold_until)
        job.fn, job.broke = (lambda: self._stamps(paths, job)), False
        job.node, job.generation, job.ahead, job.check, job.relist, job.stamp = (
            node, self.generation, False, False, False, None)
        job.exp, job.stamps, job.running = True, True, False
        job.keys = [browse.path_key(p) for p in paths]
        job.hooks = False            # (a few ms a round, holding nothing up: nothing to check before it)
        return _pool.submit(job)

    def _stamps(self, paths, job=None):
        """{path key: modification time, or None when the folder's own error says it cannot be
        read (gone, access denied: its listing says so)}; a folder whose time the share did not
        give (its error, or not asked after STAMP_FAILS of them in a row: it may be down, and
        job.broke is set) has no key: unknown, not changed (asked again, see _exp_stamped)."""
        out, fails = {}, 0
        for path in paths:
            key = browse.path_key(path)
            try:
                out[key], fails = self.stamp(path), 0
            except Exception as e:
                if folder_error(e):
                    out[key] = None
                    continue
                fails += 1
                if fails >= STAMP_FAILS:
                    if job is not None:
                        job.broke = True
                    break
        return out

    def _read(self, job, path, stamped):
        if job.cancelled:            # (dropped while the gate's hooks ran: not listed)
            return None
        if job.exp:                  # (the dock marks the folder as being listed)
            job.running = True
            self.began.emit(job)
        try:
            if stamped:
                try:
                    job.stamp = self.stamp(path)
                except Exception:    # unknown: it is listed again when next checked
                    pass
            return self.list_folder(path)
        finally:
            job.running = False

    def _done(self, job):
        self.done.emit(job)


class MovieTreeModel(QAbstractItemModel):
    revealed = Signal(QModelIndex)       # reveal() reached its node
    root_listed = Signal(str)            # error text, "" when the root was listed
    experiment_progress = Signal(object)  # (name, rounds done, rounds, "checking" | "loading" | "held" | "paused" |
    #                                       "done"), or None ("checking": its rounds' modification times, nothing to say
    #                                       yet; "held": its next round waits for the user, "paused": for the share)

    def __init__(self, lister=browse.list_folder, parent=None, cache=None, stamp=browse.folder_stamp,
                 stat_file=os.stat):
        super().__init__(parent)
        self.root = None
        self.cache = cache               # ListingCache or None
        self._lister = _Lister(lister, stamp, stat_file)
        self._lister.done.connect(self._listed)
        self._lister.began.connect(self._began)
        self._lister.called.connect(self._called)
        self._exp = None                 # the experiment loaded (_Experiment)
        self._wants = {}                 # path key -> (path, force): folders shown, maybe experiments
        self._want_last = None           # ... the key of the one shown last
        self.is_open = lambda index: False      # whether the view shows a folder expanded (FileBrowser)
        self._exp_timer = QTimer(self)
        self._exp_timer.setSingleShot(True)
        self._exp_timer.setInterval(int(EXPERIMENT_RECHECK_S * 1000))
        self._exp_timer.timeout.connect(self._exp_recheck)
        self._hold_timer = QTimer(self)  # asks whether the load waits for the user (_exp_hold)
        self._hold_timer.setInterval(LOAD_HELD_MS)
        self._hold_timer.timeout.connect(self._exp_hold)
        self._reveal = None              # (path, folders already re-listed for it, whether a round of the
        #                                  experiment loaded on the way is left to its load)
        self._hold_until = 0.0           # the listings of that reveal wait until then (see reveal)
        self._jobs = set()               # listings of this root not delivered yet
        self._calls = set()              # jobs of call() not delivered yet
        self._focus = None               # the path whose neighbourhood is listed ahead first
        self.shown = None                # the movie the main window shows (FileBrowser.show_movie)
        self._quiet = set()              # locations where listing ahead stopped (listings failed)
        self._fails = Counter()          # location -> listings ahead failed there in a row
        self._retries = Counter()        # location -> listings tried there after QUIET_RETRY_S (2x, 4x, ...)
        self._quiet_since = {}           # location -> (generation, time) it went quiet: its retry's token
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DELAY_MS)
        self._save_timer.timeout.connect(lambda: self.cache is not None and self.cache.save_soon())
        style = QApplication.style()     # two shared icons: no per-file icon lookups
        self._icons = {DIR: style.standardIcon(QStyle.SP_DirIcon),
                       "movie": style.standardIcon(QStyle.SP_FileIcon),
                       "busy": style.standardIcon(QStyle.SP_BrowserReload)}   # a round being listed

    # ---- structure -------------------------------------------------------------------------
    def set_root(self, path, later=False):
        """later: the root shows its cached listing and is listed again as a listing nobody
        waits for (the root remembered from the last session), unless it is a small folder
        (_cheap): then at once."""
        self.beginResetModel()
        self._lister.generation += 1
        for job in self._jobs:
            if not job.started:           # (one that began goes on: a listing is kept, see _listed)
                _pool.cancel(job)
        self._jobs.clear()
        self._quiet.clear()
        self._fails.clear()
        self._retries.clear()
        self._quiet_since.clear()
        self.root = None if path is None else _Node(path, DIR, None, path)
        self._reveal = None
        self._exp, self._wants = None, {}
        self._exp_timer.stop()
        self.experiment_progress.emit(None)
        self.endResetModel()
        if self.root is not None:
            self._want_last = browse.path_key(path)
            self._wants[self._want_last] = (path, False)
            self._list(self.root, later=later)

    def node(self, index):
        return index.internalPointer() if index.isValid() else self.root

    def index_of(self, node):
        if node is None or node is self.root:
            return QModelIndex()
        return self.createIndex(node.row, 0, node)

    def index(self, row, column, parent=QModelIndex()):
        p = self.node(parent)
        if p is None or column != 0 or not 0 <= row < len(p.children):
            return QModelIndex()
        return self.createIndex(row, 0, p.children[row])

    def parent(self, index):
        if not index.isValid():
            return QModelIndex()
        return self.index_of(index.internalPointer().parent)

    def rowCount(self, parent=QModelIndex()):
        n = self.node(parent)
        return 0 if n is None else len(n.children)

    def columnCount(self, parent=QModelIndex()):
        return 1

    def hasChildren(self, parent=QModelIndex()):
        n = self.node(parent)
        if n is None or n.kind != DIR:
            return False                  # movies, .zarr folders included, are leaves
        return n.state != LISTED or bool(n.children)    # a failed folder: expanding it retries

    def canFetchMore(self, parent):
        n = self.node(parent)
        return n is not None and n.kind == DIR and n.state == UNLISTED

    def fetchMore(self, parent):
        """The view lays out a folder expanded (the user's expand, before expanded() comes):
        one with rows to show already (from the cache, or of an earlier listing) shows them and
        is checked (see _recheck); one without is listed now."""
        n = self.node(parent)
        if n is not None and n.state == UNLISTED:
            jobs.gate.user_active(own=False)  # (first: a click in its rows may come next)
            if self._left_to_load(n):
                return                        # (its experiment's load lists it, or finds it current)
            self._list(n, later=True)

    @staticmethod
    def _shows_cache(n):
        """Whether expanding `n` shows rows of the listing cache (an earlier session's, or none
        listed yet: the cache's, if it has them), rows found out of date, or rows an
        experiment's load listed (or found current), not those of a listing of this session
        for the user: then it is checked (see _recheck), not listed at once (a cold round holds
        the NAS up for ~1-2 s, a click in its rows included)."""
        return n.state != FAILED and (n.cached or n.unsure or n.loaded or not n.children)

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        return _DIR_FLAGS if index.internalPointer().kind == DIR else _MOVIE_FLAGS

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        n = index.internalPointer()
        if role == _DISPLAY:
            return n.name
        if role == _DECORATION:
            if n.kind != DIR:
                return self._icons["movie"]
            return self._icons["busy" if n.job is not None and n.job.exp and n.job.running else DIR]
        if role == _TOOLTIP and n.state == FAILED:
            return n.error
        if role == PATH_ROLE:
            return n.path
        if role == KIND_ROLE:
            return n.kind
        return None

    # ---- listing ---------------------------------------------------------------------------
    def _list(self, node, ahead=False, rank=0.0, later=False, hold=None, exp=None):
        """List a folder for the user; or ahead (in the background, by rank; exp: an
        experiment's listing, see _exp_pump); or later (rows to show already, from the listing
        cache or an earlier listing: see _recheck; with no rows to show, a small folder or a
        local disk, now); or, else, for the user once `hold` (time.monotonic) passes or
        release_held() comes. The user's listing never waits: one of this folder still waiting
        becomes the user's (one being checked is listed instead; one waiting in the background
        becomes held). A folder not listed yet in this session shows its cached listing
        meanwhile."""
        job = node.job
        cached = None
        if not ahead and not node.children and node.state in (UNLISTED, LISTING) and self.cache is not None \
                and is_slow(node.path):
            cached = self.cache.get(node.path)
        rows = cached or node.children
        if later and (_cheap(rows) or not rows or not is_slow(node.path)):
            later = False                 # (a small folder: listed now, it holds the server up for ms; no rows: now)
        if later:
            self._recheck(node, cached)
            return
        if job is not None and job.check:
            self._drop(job)               # (being checked: listed instead)
            job = None
        if node.state == LISTING and job is not None:
            if ahead:
                pass
            elif hold is None:
                _pool.promote(job)
            elif job.background and not job.started:
                _pool.cancel(job)
                self._jobs.discard(job)
                node.job = self._lister.submit(node, hold_until=hold)
                self._jobs.add(node.job)
        else:
            node.state = LISTING          # (before rows come: the view asks canFetchMore meanwhile)
            node.job = self._lister.submit(node, ahead, rank, ahead, hold or 0.0, exp=exp)
            self._jobs.add(node.job)
        if cached:
            self._show_cached(node, cached)

    def _show_cached(self, node, items):
        self._set_children(node, items)
        node.cached = True
        node.stamp = self.cache.stamp(node.path)
        self._exp_try()                   # (rows to tell whether it is an experiment)

    def _recheck(self, node, cached):
        """Rows to show already (the listing cache's, or of an earlier listing: listed ahead,
        or found out of date): they show, and the folder's modification time (one quick
        request, see browse.folder_stamp) tells whether they are still its entries. If not (or
        not known), it is listed, held as the folders of a reveal are (_checked): a round
        listed cold holds the NAS up for ~1-2 s, a click in its rows included. A folder being
        checked, listed or held stays as it is; one waiting to be listed ahead is checked."""
        job = node.job
        if node.state == LISTING and job is not None:
            if not (job.ahead and job.background and not job.started):
                return
            self._drop(job)
        node.state = LISTING
        node.job = self._lister.submit(node, check=True)
        self._jobs.add(node.job)
        if cached:
            self._show_cached(node, cached)

    def _checked(self, node, job):
        """A folder's modification time came (see _recheck). The same as when its rows were
        listed: they are its entries (nothing to list). Else (or unknown): it is listed once
        the first image of the movie being opened is drawn (release_held), at most
        REVEAL_HOLD_S from now, unless neither the focus (the selection, the folder expanded
        last) nor the movie shown is in it: then it is checked again when the focus comes in
        (unsure). A round a reveal left to its experiment's load (deferred) stays the load's
        (with the modification time found now)."""
        if job.error is None:
            self._answers(job.location)
        if job.error is None and node.stamp is not None and job.result == node.stamp:
            node.deferred = False
            node.state, node.error, node.fresh, node.cached, node.unsure = LISTED, None, True, False, False
            node.listed_at = time.monotonic()
            if self.cache is not None:
                self.cache.put(node.path, [(c.name, c.kind) for c in node.children], node.stamp)
                if not self._save_timer.isActive():
                    self._save_timer.start()
            if node is self.root:
                self.root_listed.emit("")
            self._exp_listed(node)
            self._continue_reveal()
            if self._attached(node):
                self._list_ahead(node)
            return
        if job.error is None and node.deferred and self._exp_lists(node):
            self._exp.seen[browse.path_key(node.path)] = job.result     # (changed: listed, not found current)
            node.state, node.deferred = LISTED if node.children else UNLISTED, True
            self._exp_pump()
            return
        node.deferred = False
        if self._focused(node):
            node.state = LISTING
            node.job = self._lister.submit(node, hold_until=max(time.monotonic() + REVEAL_HOLD_S, self._hold_until))
            node.job.relist = True
            self._jobs.add(node.job)
        else:
            node.state, node.unsure = LISTED, True

    def _focused(self, node):
        """Whether the focus (the selection, the folder expanded last) or the movie shown is
        in `node` (or there is no focus)."""
        focus, shown = self._focus, self.shown
        return (focus is None or node is self.root or browse.is_within(focus, node.path)
                or (shown is not None and browse.is_within(shown, node.path)))

    def relist(self, node):
        if node is not None and node.kind == DIR:
            self._list(node)          # (one listing waits: it goes now)

    def expanded(self, index, by_user=True):
        """The view expanded a folder: it is listed now rather than when the view lays it out;
        one whose listing failed is listed again, one listed ahead is listed again for the
        user (its rows stay: ~40 ms, the server knows it now), and one being listed ahead goes
        first. One shown from the listing cache (an earlier session's rows) is checked (see
        _recheck): listed only if it changed since, as a cold round would hold the NAS up for
        seconds, a click on one of its rows included (F5, Next/Previous at its end: at once).
        Expanded by a reveal (not by the user): it has rows (the movie revealed), so it is
        checked too (one waiting to be listed ahead too); a listing under way stays as it is."""
        n = self.node(index)
        if n is None or n.kind != DIR:
            return
        if by_user:
            jobs.gate.user_active()
            if self._focus is None or not browse.is_within(self._focus, n.path):
                self.set_focus(n.path)    # (its neighbours are listed ahead)
        self.want_experiment(n.path)      # (shown: loaded if it is one)
        if (n.state == LISTED and n.fresh) or self._left_to_load(n):
            return
        self._list(n, later=self._shows_cache(n) if by_user else True)

    def collapsed(self, index):
        """The view collapsed a folder: an experiment collapsed is no longer shown (expanded
        again, it is checked again; it is not checked periodically meanwhile)."""
        e = self._exp
        if e is not None and self.node(index) is e.node:
            e.shown = False

    def _held(self):
        return self._hold_until if self._hold_until > time.monotonic() else None

    def release_held(self):
        """The listings held for a reveal (see reveal) go now."""
        self._hold_until = 0.0
        for job in self._jobs:
            if job.hold_until and not job.started:
                _pool.promote(job)

    # ---- listing ahead ---------------------------------------------------------------------
    def _list_ahead(self, node):
        """List ahead the sub-folders of a folder listed for the user (not deeper): the one
        that holds the focus and the AHEAD_FOLDERS nearest it (the next round, the previous
        one; without a focus there, the first ones). Each cold listing holds the server up
        for ~1-2 s, and one that began cannot be stopped, so no more: as the focus moves,
        those waiting further away are dropped and the nearest ones listed; and not those
        whose last listing is in the listing cache (expanded, they show it at once, and are
        listed again later). Only on a share (see is_slow), and not in the experiment loaded
        (all its rounds are listed: _exp_pump)."""
        if not is_slow(node.path) or (self._exp is not None and node is self._exp.node):
            return
        anchor = self._anchor(node)
        held = anchor is not None and node.children[anchor].kind == DIR       # (the focus is in a sub-folder)
        near = sorted((self._rank(c.row, anchor), c.row) for c in node.children
                      if c.kind == DIR)[:AHEAD_FOLDERS + held]
        rows = {row for _, row in near}
        for j in [j for j in self._jobs if j.ahead and j.background and not j.started
                  and j.node.parent is node and j.node.row not in rows]:
            self._drop(j)
        if jobs.location(node.path) in self._quiet:
            return
        ranks = {}
        for rank, row in near:
            c = node.children[row]
            if c.state == UNLISTED and not self._kept(c):
                self._list(c, ahead=True, rank=rank)
            elif c.job is not None and c.job.ahead and c.job.background and not c.job.started and c.job.rank != rank:
                ranks[c.job] = rank
        if ranks:
            _pool.rerank(ranks)

    def _kept(self, node):
        """Whether the listing cache shows the folder's rows (an earlier session's) when expanded."""
        return node.cached or (not node.children and self.cache is not None and self.cache.has(node.path))

    def _drop(self, job):
        """A listing not begun is dropped; its folder is listed when expanded."""
        _pool.cancel(job)
        self._jobs.discard(job)
        if job.node.job is job:
            job.node.job, job.node.state = None, UNLISTED

    def _anchor(self, parent):
        """Row of the child of `parent` that is or holds the focus (the selection, or the
        movie shown), or None."""
        focus = self._focus
        if parent is None or focus is None or not browse.is_within(focus, parent.path):
            return None
        parts = browse.relative_parts(focus, parent.path)
        name = parts[0].casefold() if parts else None
        return next((c.row for c in parent.children if c.name.casefold() == name), None)

    @staticmethod
    def _rank(row, anchor):
        """Order of the listings ahead among siblings: by distance from the focus, the next
        one first (the round after the one shown), else top down."""
        if anchor is None:
            return 1e6 + row
        d = row - anchor
        return 2 * d - 1 if d > 0 else -2 * d

    def set_focus(self, path):
        """The selection or the movie shown moved (or a folder was expanded): the folders
        listed ahead follow it (see _list_ahead), in the folders on its way. The folders found
        out of date and held for listing (_checked) that it left (and the movie shown is not
        in) are not listed (they are checked again when it comes back, as are those on its way)."""
        if path == self._focus:
            return
        self._focus = path
        if path is not None:
            for j in [j for j in self._jobs if j.relist and not j.started and not self._focused(j.node)]:
                _pool.cancel(j)
                self._jobs.discard(j)
                if j.node.job is j:
                    j.node.job, j.node.state, j.node.unsure = None, LISTED, True
        self._exp_pump()                  # (the order of an experiment's listings follows it)
        node = self.root
        if path is None or node is None or not browse.is_within(path, node.path):
            return
        for part in browse.relative_parts(path, node.path) + [None]:
            if node.fresh:                # (its sub-folders are listed ahead)
                self._list_ahead(node)
            if part is None:
                break
            node = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
            if node is None or node.kind != DIR:
                break
            if node.unsure and node.job is None and node.state == LISTED:
                self._list(node, later=True)

    def _stop_ahead(self, loc):
        """No more listings ahead on a location whose listings fail (it may be down), until a
        request there works (_answers), or one listing is tried after QUIET_RETRY_S (then twice
        as long after each failure)."""
        first = loc not in self._quiet
        self._quiet.add(loc)
        for j in [j for j in self._jobs if j.ahead and j.background and j.location == loc]:
            self._drop(j)
        if first:
            wait = min(QUIET_RETRY_MAX_S, QUIET_RETRY_S * 2 ** self._retries[loc])
            token = self._quiet_since[loc] = (self._lister.generation, time.monotonic())
            QTimer.singleShot(int(wait * 1000), self, lambda: self._retry_quiet(loc, token))

    def _retry_quiet(self, loc, token):
        if loc not in self._quiet or self._quiet_since.get(loc) != token or token[0] != self._lister.generation:
            return                                # (it answered meanwhile, or another root)
        self._retries[loc] += 1
        self._fails[loc] = AHEAD_FAILS - 1        # (one more failure stops them again)
        self._go_ahead(loc)

    def _answers(self, loc):
        """A request on `loc` worked (a listing, a modification time, a file looked up, a
        movie's metadata: share_answers): listings ahead stopped there (it seemed down) go on."""
        self._retries.pop(loc, None)
        if loc in self._quiet:
            self._fails.pop(loc, None)
            self._go_ahead(loc)

    def share_answers(self, path):
        """A request on the share of `path` worked (the window read a movie's metadata there)."""
        self._answers(jobs.location(path))

    def _go_ahead(self, loc):
        """Listing ahead (and the experiment's load) on `loc` again: the rounds the load skipped
        for failures that were the share's (it was down) are listed in this pass after all."""
        self._quiet.discard(loc)
        e = self._exp
        if e is not None and jobs.location(e.node.path) == loc:
            e.done -= e.share_skipped
            e.share_skipped.clear()
            e.tries.clear()
            e.restamped = False           # (the times it did not give: asked again)
        for n in self._listed_nodes():
            if n.fresh and n.state == LISTED and jobs.location(n.path) == loc:
                self._list_ahead(n)
        self._exp_pump()

    def shutdown(self):
        """The window closes: the listings not begun are dropped, and none is delivered."""
        self._lister.generation += 1
        for job in list(self._jobs):
            self._drop(job)
        self._jobs.clear()
        for job in self._calls:
            _pool.cancel(job)
        self._calls.clear()
        self._reveal = None
        self._exp, self._wants = None, {}
        self._exp_timer.stop()

    def refresh(self, is_open):
        """List again the root and the listed folders for which is_open(index) is true
        (expanded in the view); the other listed folders are listed again when next
        expanded (the view calls fetchMore), their old entries shown meanwhile. Listings
        held for a reveal go now."""
        self.release_held()
        for n in self._listed_nodes():
            if n is self.root or is_open(self.index_of(n)):
                if n.state != LISTING:
                    n.state = UNLISTED
                self._list(n)             # (one listing waits: it goes now)
            elif n.state != LISTING:
                n.state = UNLISTED
        e = self._exp                     # the experiment shown: its rounds checked again
        if e is not None and self._attached(e.node) and self._in_view(e.node, is_open):
            self.want_experiment(e.node.path, force=True)

    def _listed_nodes(self):
        """Folders listed at least once (including ones marked for listing again)."""
        out, stack = [], [self.root] if self.root else []
        while stack:
            n = stack.pop()
            if n.kind == DIR and (n.state != UNLISTED or n.children):
                out.append(n)
                stack.extend(n.children)
        return out

    def _listed(self, job):
        try:
            self._deliver(job)
        finally:
            if job.error is not None:     # (it halted the listings nobody waits for there: counted now)
                _pool.resume(job.location)

    def _deliver(self, job):
        self._jobs.discard(job)
        node = job.node
        if (job.error is None and not job.check and not job.stamps and self.cache is not None
                and is_slow(node.path) and isinstance(job.result, list)):
            # kept whatever the dock shows now (another root meanwhile: a round of the experiment
            # left was listed, ~1-2 s of the NAS, and is found current when the user comes back)
            self.cache.put(node.path, job.result, job.stamp)
            if not self._save_timer.isActive():
                self._save_timer.start()
        if job.generation != self._lister.generation or not self._attached(node):
            return                          # an earlier root, or a folder removed meanwhile
        if job.stamps:
            self._exp_stamped(job)
            return
        if node.job is not job:
            return
        node.job = None
        if job.check:
            self._checked(node, job)
            return
        err = job.error
        ahead = job.ahead and job.background    # (one the user asked for meanwhile is theirs)
        if job.exp:
            self._repaint(node)             # (its busy mark goes)
        if not job.background:              # the user may click in it next: no listing nobody
            jobs.gate.user_active(own=False)    # waits for starts just now
        if err is not None:
            if ahead and job.exp:           # (rows listed before stay; else listed for the user when expanded)
                node.state = LISTED if node.children else UNLISTED
                self._exp_failed(node, err, job.location)
                return
            if ahead:                       # listed for the user when expanded
                node.state = UNLISTED
                if not folder_error(err):   # the share may be down: a second failure in a row stops
                    self._fails[job.location] += 1
                    if self._fails[job.location] >= AHEAD_FAILS:
                        self._stop_ahead(job.location)
                    elif not node.retried:
                        node.retried = True
                        self._list(node, ahead=True, rank=job.rank + RETRY_RANK)
                return
            err = (err.strerror if isinstance(err, OSError) else None) or str(err) or type(err).__name__
            node.state, node.error = FAILED, err   # entries listed before stay (e.g. a share that dropped)
            idx = self.index_of(node)
            if idx.isValid():
                self.dataChanged.emit(idx, idx)  # expander and tooltip
        else:                               # (an experiment's listing of a folder listed for the user keeps it so)
            fresh = not ahead or (job.exp and node.fresh)
            node.state, node.error, node.fresh, node.cached, node.unsure = LISTED, None, fresh, False, False
            node.deferred = False
            node.listed_at = time.monotonic()
            node.stamp = job.stamp
            if job.exp:
                node.loaded = time.monotonic()
            self._set_children(node, job.result)    # (kept in the listing cache above)
            self._fails.pop(job.location, None)
            self._answers(job.location)     # (the share answers again: listings ahead go on there)
        if node is self.root:
            self.root_listed.emit(err or "")
        if err is None:                     # (first: a round of the experiment it shows is left to its load)
            self._exp_listed(node)
            self._exp_try()
        self._continue_reveal()             # (before: the folders it needs are its, not listed ahead)
        if err is None and not ahead and self._attached(node):
            self._list_ahead(node)

    def _attached(self, node):
        while node.parent is not None:
            p = node.parent
            if node.row >= len(p.children) or p.children[node.row] is not node:
                return False
            node = p
        return node is self.root

    def _set_children(self, node, items):
        """Merge a new listing: unchanged entries keep their nodes (expansion, selection,
        listed sub-folders); both lists are in the same order, so removals then inserts."""
        parent = self.index_of(node)
        keys = {(name.casefold(), kind) for name, kind in items}
        old = node.children
        r = len(old) - 1
        while r >= 0:                       # remove runs of vanished entries, last first
            if (old[r].name.casefold(), old[r].kind) in keys:
                r -= 1
                continue
            end = r
            while r >= 0 and (old[r].name.casefold(), old[r].kind) not in keys:
                r -= 1
            self.beginRemoveRows(parent, r + 1, end)
            del old[r + 1:end + 1]
            for r2 in range(r + 1, len(old)):
                old[r2].row = r2
            self.endRemoveRows()
        i = 0
        new = list(items)
        j = 0
        while j < len(new):
            if i < len(old) and (old[i].name.casefold(), old[i].kind) == (new[j][0].casefold(), new[j][1]):
                i, j = i + 1, j + 1
                continue
            k = j                           # a run of new entries goes in before old[i]
            while k < len(new) and not (i < len(old) and (old[i].name.casefold(), old[i].kind)
                                            == (new[k][0].casefold(), new[k][1])):
                k += 1
            self.beginInsertRows(parent, i, i + k - j - 1)
            old[i:i] = [_Node(name, kind, node, node.path.rstrip("\\") + "\\" + name)
                        for name, kind in new[j:k]]
            for r2 in range(i, len(old)):
                old[r2].row = r2
            self.endInsertRows()
            i += k - j
            j = k
        for r2, n in enumerate(old):
            n.row = r2
        if not old:                         # hasChildren may have changed: repaint the expander
            idx = self.index_of(node)
            if idx.isValid():
                self.dataChanged.emit(idx, idx)

    # ---- experiments: every round listed ----------------------------------------------------
    def want_experiment(self, path, force=False):
        """The dock shows the folder `path` (its root, a folder expanded, the folder of the round
        of a movie shown): if it is an experiment, it is loaded (_exp_show) once it has rows to
        tell (at once if it has). force: F5 (its rounds are checked again)."""
        key = browse.path_key(path)
        self._wants.pop(key, None)
        self._wants[key] = (path, force)
        self._want_last = key
        while len(self._wants) > WANTS_KEPT:
            del self._wants[next(iter(self._wants))]
        self._exp_try()

    def _exp_try(self):
        """Load the folder shown last that is an experiment, among those still to tell (the
        others shown before it are forgotten); a folder of movies is none. One shown before
        the last that is found an experiment only now (one of its sub-folders listed since:
        browse.is_experiment) does not replace the experiment loaded: the user moved on."""
        if not self._wants or self.root is None:
            return
        for key, (path, force) in reversed(list(self._wants.items())):
            idx = self.find(path)
            node = self.node(idx) if idx.isValid() or browse.path_key(path) == browse.path_key(self.root.path) else None
            if node is None or not node.children:
                continue                  # (rows to come: looked at again then)
            if any(c.kind != DIR for c in node.children):
                del self._wants[key]      # (a round)
                continue
            if self._is_experiment(node):
                if self._exp is not None and self._exp.node is not node and key != self._want_last:
                    continue              # (not the folder shown last: kept to tell, should none be loaded)
                for k in list(self._wants):
                    del self._wants[k]
                    if k == key:
                        break
                self._exp_show(node, force)
                return

    def _is_experiment(self, node):
        if node.kind != DIR or not is_slow(node.path) or len(node.children) > browse.EXPERIMENT_MAX:
            return False
        cache, by_name = self.cache, {c.name: c for c in node.children}

        def known(name):                 # (the kinds of its entries: rows listed, or the listing cache's)
            c = by_name[name]
            if c.children or (c.state == LISTED and not c.cached):
                return {k.kind for k in c.children}
            return cache.kinds(c.path) if cache is not None else None
        return browse.is_experiment([(c.name, c.kind) for c in node.children], known)

    def _exp_show(self, node, force=False):
        """Load an experiment the dock shows, or check it again (shown again, F5): every round
        not known to be current is listed (see the module docstring). One experiment at a time:
        the listings not begun of the one loaded before are dropped (the rounds it listed stay
        listed and kept: coming back to it, they are found current)."""
        e = self._exp
        if e is not None and e.node is node and e.shown and not force:
            self._exp_pump()              # (the focus may have moved: the order follows it)
            return
        self._exp_start(node, recheck=False)

    def _exp_start(self, node, recheck):
        """A pass over the experiment's rounds: their modification times (those whose listing
        is known), then the listings of the others (_exp_pump). recheck: the periodic one, whose
        requests wait as listings ahead do (it never interrupts the user) and which the dock
        does not announce. Until the modification times come, the dock says nothing new (a line
        shown keeps its count: F5 or the experiment shown again during its load)."""
        old = self._exp
        if old is not None:
            self._exp_drop(old)
            if old.node is not node:      # (another experiment: the line about the one before goes)
                self.experiment_progress.emit(None)
        e = self._exp = _Experiment(node, browse.experiment_name(node.path), recheck)
        if old is not None and old.node is node and not recheck:     # (F5, shown again: a load paused for the
            e.held, e.held_since, e.start = old.held, old.held_since, old.start      # user stays so)
        self._exp_timer.stop()
        if node.state == LISTED and node.job is None and time.monotonic() - node.listed_at > EXPERIMENT_FRESH_S:
            # (its rounds now, new ones included: listed in ms)
            if recheck:
                self._list(node, ahead=True, rank=EXPERIMENT_RANK - 1, exp="idle")
            else:
                self._list(node)
        known = [c for c in self._exp_order(e) if self._known_stamp(c) is not None]
        if known:
            hold = 0.0 if recheck else (self._held() or 0.0)      # (after the image of a movie opening)
            e.stamps_job = self._lister.submit_stamps(node, [c.path for c in known], recheck, hold)
            self._jobs.add(e.stamps_job)
        else:
            e.stamps = {}
        self._exp_pump()

    def _exp_order(self, e):
        """The experiment's rounds, in the order they are listed: from the round of the focus
        outward (the next one first), else from the top."""
        anchor = self._anchor(e.node)
        return sorted((c for c in e.node.children if c.kind == DIR), key=lambda c: (self._rank(c.row, anchor), c.row))

    def _known_stamp(self, node):
        """The modification time a folder had when its rows (or its listing kept) were listed,
        or None (not known)."""
        if node.children and node.stamp is not None:
            return node.stamp
        return self.cache.stamp(node.path) if self.cache is not None else None

    def _exp_stamped(self, job):
        """The rounds' modification times came. Those the share did not give (its error: a
        blip, or it went down) are unknown: not listed (they are most likely current). When it
        answered the others, they are asked again at once, once (a blip; the load goes on);
        when it answered none, the times broke off (STAMP_FAILS failed in a row) or they failed
        again, the share may be down: no more listings there (the load pauses, saying so) until
        a request there works, and they are asked again then, as listings ahead go on
        (_go_ahead)."""
        e = self._exp
        if e is None or job is not e.stamps_job:
            return
        e.stamps_job = None
        got = job.result if job.error is None and isinstance(job.result, dict) else {}
        e.stamps = {**(e.stamps or {}), **got}
        e.unknown = {k for k in job.keys if k not in got}
        again = e.restamped               # (these were asked again: before _answers asks them anew)
        if got:
            self._answers(job.location)   # (the share answers: loading goes on if it seemed down)
        if e.unknown and (job.broke or not got or again):
            self._stop_ahead(job.location)
        self._exp_pump()
        self._continue_reveal()           # (a round found current whose rows lack the movie revealed: listed)

    def _exp_restamp(self, e):
        """The modification times the share did not give are asked again (it answers now)."""
        paths = [c.path for c in self._exp_order(e) if browse.path_key(c.path) in e.unknown]
        if not paths:
            e.unknown = set()
            return
        e.restamped = True
        e.stamps_job = self._lister.submit_stamps(e.node, paths, e.recheck)
        self._jobs.add(e.stamps_job)

    def _exp_pump(self):
        """The experiment's rounds that need it are listed (asked for in order, each when the
        server may take it: jobs.Gate.wait_load); the others count as done: found current (the
        same modification time as their listing kept), listed in this pass (by it or for the
        user), or skipped (the folder's own error; failed LOAD_TRIES times). Then the progress."""
        e = self._exp
        if e is None:
            return
        node = e.node
        if not self._attached(node):      # (gone from the tree: e.g. a refresh found it deleted)
            self._exp_stop()
            return
        if e.stamps is not None:
            quiet = jobs.location(node.path) in self._quiet
            if e.unknown and not quiet and e.stamps_job is None and not e.restamped:
                self._exp_restamp(e)
            anchor = self._anchor(node)
            ranks, new = {}, []
            for c in node.children:
                if c.kind != DIR or c in e.done:
                    continue
                key = browse.path_key(c.path)
                if key in e.unknown and key not in e.seen:
                    continue              # (its time not given by the share: asked again once it answers)
                now = e.seen.get(key, e.stamps.get(key, _MISSING))
                if now is not _MISSING and now is not None and now == self._known_stamp(c):
                    self._exp_current(e, c, now)
                    continue
                job = c.job
                if job is not None and not (job.exp and job.background) and not (job.ahead and job.background
                                                                                 and not job.started):
                    continue              # (listed or checked for the user, or held for a reveal: done then)
                rank = EXPERIMENT_RANK + self._rank(c.row, anchor) + RETRY_RANK * e.tries[c]  # (failed: after the rest)
                if job is not None and job.exp:
                    if not job.started and job.rank != rank:
                        ranks[job] = rank
                    continue
                if quiet:
                    continue
                new.append((rank, c.row, c))
            if ranks:
                _pool.rerank(ranks)
            for rank, _, c in sorted(new):    # (asked for in their order: a pool thread idle takes the first at once)
                if c.job is not None:
                    self._drop(c.job)     # (waiting to be listed ahead: the experiment's now)
                self._list(c, ahead=True, rank=rank, exp="idle" if e.recheck else "load")
        self._exp_progress()

    def _exp_current(self, e, node, stamp):
        """A round found current: its listing kept (or its rows) are its entries."""
        e.done.add(node)
        node.loaded, node.stamp, node.deferred = time.monotonic(), stamp, False
        if node.job is None and node.children and node.state == UNLISTED:
            node.state = LISTED           # (its rows: marked to be listed again by a refresh)
        if self.cache is not None:
            self.cache.touch(node.path, stamp)

    def _exp_lists(self, node):
        """Whether the experiment loaded will list (or find current) the round `node` in this
        pass soon, between the reads the user waits for (jobs.Gate.wait_load): not done yet, its
        share answering, and the pass a load. Not a periodic check: its requests wait as
        listings ahead do (30 s after the user, a minute after a stackctl command), so a round
        it would list is listed for a reveal, after the image of the movie opened, as elsewhere
        (warm, ~45 ms, when listed within minutes)."""
        e = self._exp
        return (e is not None and not e.recheck and node.parent is e.node and node.kind == DIR
                and node not in e.done and jobs.location(node.path) not in self._quiet)

    def _left_to_load(self, node):
        """A round a reveal left to its experiment's load, whose rows (kept) show: expanded, it
        is not checked nor listed (the load lists it soon, the round of the focus first)."""
        return node.deferred and bool(node.children) and self._exp_lists(node)

    def _exp_listed(self, node):
        """A folder was listed (or checked, unchanged): a round of the experiment counts as
        done; the experiment itself may have new rounds."""
        e = self._exp
        if e is None:
            return
        if node.parent is e.node:
            e.done.add(node)
            self._exp_pump()
        elif node is e.node:
            self._exp_pump()

    def _exp_failed(self, node, err, loc):
        """An experiment's listing failed: the folder's own error (access denied, deleted) or
        LOAD_TRIES failures skip it in this pass; as listings ahead, two failing in a row on a
        share stop them there until a request there works (the share may be down: the dock
        says loading is paused), and the rounds skipped meanwhile are listed then after all."""
        if not folder_error(err):
            self._fails[loc] += 1
            if self._fails[loc] >= AHEAD_FAILS:
                self._stop_ahead(loc)
        e = self._exp
        if e is not None and node.parent is e.node:
            e.tries[node] += 1
            if folder_error(err) or e.tries[node] >= LOAD_TRIES:
                e.done.add(node)
                if not folder_error(err):
                    e.share_skipped.add(node)
        self._exp_pump()

    def _exp_progress(self):
        e = self._exp
        if e is None:
            return
        rounds = [c for c in e.node.children if c.kind == DIR]
        done = sum(c in e.done for c in rounds)
        paused = jobs.location(e.node.path) in self._quiet
        # (rounds skipped while the share is down are not loaded: listed once it answers)
        complete = e.stamps is not None and done == len(rounds) and not (paused and e.share_skipped)
        if complete != e.finished:        # (finished, or new rounds came)
            e.finished = complete
            if complete:
                self._exp_timer.start()   # (checked again then, if still shown)
            else:
                self._exp_timer.stop()
        if e.stamps is not None and not complete:
            e.listing = True              # (rounds to list: from now on the dock may say so)
        if e.recheck:
            return                        # (quietly)
        if e.finished:
            state = "done"
        elif not e.listing:               # (its rounds' modification times first: a pass that finds every
            state = "checking"            # round current says nothing, however long they take)
        elif paused:
            state = "paused"
        else:                             # (a window just opened waits for the user's first action: nothing yet)
            self._exp_wait(e)
            state = "checking" if e.start else "held" if e.held else "loading"
        if e.listing and state in ("loading", "held", "checking"):
            if not self._hold_timer.isActive():
                self._hold_timer.start()
        else:
            self._hold_timer.stop()
            if state != "checking":       # (F5 during a load paused for the user: still so once checked)
                e.held_since, e.held, e.start = None, False, False
        loaded = sum(c in e.done and c not in e.share_skipped for c in rounds)
        self.experiment_progress.emit((e.name, loaded, len(rounds), state))

    def _exp_hold(self):
        """Every LOAD_HELD_MS while an experiment loads: when no round of it is being listed
        and its next one waits for the user (jobs.Gate.load_hold: their reads, the reads ahead,
        the calm after a click or a step) LOAD_HELD_S at least, the dock says loading is paused
        while they browse; once a round is listed (or the wait is the share's), it says it
        loads again. A shorter wait (between two rounds) changes nothing. While a window just
        opened waits for the user's first action (or START_QUIET_S), nothing was done: the
        dock says nothing yet (as while the rounds' modification times are asked for); once
        the user acts, the wait is theirs, and has lasted since then (no spinner in between)."""
        e = self._exp
        if e is None or e.recheck or e.finished or not e.listing:
            self._hold_timer.stop()
            return
        if self._exp_wait(e):
            self._exp_progress()

    def _exp_wait(self, e):
        """What the next round of the experiment `e` waits for, no round of it being listed
        (see _exp_hold): e.held (the user, LOAD_HELD_S at least) and e.start (the user's first
        action in a window just opened). True when that changed."""
        now = time.monotonic()
        if any(j.exp and j.running for j in self._jobs):
            e.held_since, start = None, False
        else:
            wait, why = jobs.gate.load_hold(jobs.server(e.node.path))
            start = wait > 0 and why == jobs.START
            e.held_since = (e.held_since or now) if wait > 0 and why else None
        held = e.held_since is not None and now - e.held_since >= LOAD_HELD_S and not start
        changed = (held, start) != (e.held, e.start)
        e.held, e.start = held, start
        return changed

    def _exp_drop(self, e):
        """The experiment's requests not begun are dropped (listings the user asked for meanwhile stay):
        also one taken by the pool whose listing has not begun (its gate's hooks running: it would
        be put back to wait, then list a round of the experiment left)."""
        for j in [j for j in self._jobs if j.exp and not j.running and not j.finished and (j is e.stamps_job or (
                j.background and (j.node.parent is e.node or j.node is e.node)))]:
            self._drop(j)

    def _exp_stop(self):
        if self._exp is not None:
            self._exp_drop(self._exp)
        self._exp = None
        self._exp_timer.stop()
        self._hold_timer.stop()
        self.experiment_progress.emit(None)

    def _exp_recheck(self):
        """Every EXPERIMENT_RECHECK_S: the experiment still shown is checked again, quietly."""
        e = self._exp
        if e is None or not self._attached(e.node) or not e.shown:
            return
        if self._in_view(e.node, self.is_open):
            self._exp_start(e.node, recheck=True)
        else:                             # (below a folder collapsed: looked at again then, nothing asked)
            self._exp_timer.start()

    def _in_view(self, node, is_open):
        """Whether the folder `node` shows its rows: the root, or expanded with every folder above
        it (a folder collapsed hides those below it, which the view still says are expanded)."""
        while node is not None and node is not self.root:
            if not is_open(self.index_of(node)):
                return False
            node = node.parent
        return node is self.root

    def loaded_experiment(self):
        """(path of the experiment loaded, whether its load is finished), or None."""
        e = self._exp
        return None if e is None else (e.node.path, e.finished)

    def _began(self, job):
        if job.node.job is job:
            self._repaint(job.node)
        e = self._exp
        if e is not None and (e.held or e.start or e.held_since is not None):    # (a round is listed: loading again)
            e.held_since, e.held, e.start = None, False, False
            self._exp_progress()

    def _repaint(self, node):
        idx = self.index_of(node)
        if idx.isValid():
            self.dataChanged.emit(idx, idx)

    # ---- reveal ----------------------------------------------------------------------------
    def reveal(self, path, hold_until=None, experiment=None):
        """Find `path` below the root, listing folders on the way (asynchronously), then
        emit revealed(index). A name missing from a listing re-lists that folder once
        (a movie recorded after it was listed). hold_until (time.monotonic): those listings
        wait until then or release_held(); a folder whose cached listing shows the way is
        checked instead (see _recheck); the listings held for an earlier reveal wait for this
        one's image too; and a round of the experiment loaded (experiment: the folder of the
        rounds beside it, shown now) is left to its load (_exp_lists): its kept rows show
        meanwhile, and the reveal goes on once they show the way (a cold listing of the round
        right after the image would hold up the next press and the first steps through z)."""
        self._reveal = (path, set(), bool(hold_until))
        self._hold_until = hold_until or 0.0
        if hold_until:                  # (the listings held for an earlier one wait for this image too)
            _pool.hold([j for j in self._jobs if j.hold_until and not j.started], hold_until)
        if experiment is not None:      # (first: its rounds are its load's; its modification times held too)
            self.want_experiment(experiment)
        self._continue_reveal()

    def _show_kept(self, node):
        """A folder without rows shows its listing kept, if any (not checked)."""
        if not node.children and self.cache is not None and is_slow(node.path):
            cached = self.cache.get(node.path)
            if cached:
                self._show_cached(node, cached)

    def _continue_reveal(self):
        if self._reveal is None or self.root is None:
            return
        path, relisted, defer = self._reveal
        if not browse.is_within(path, self.root.path):
            self._reveal = None
            return
        hold = self._held()
        node = self.root
        for part in browse.relative_parts(path, self.root.path):
            child = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
            if defer and (child is None or node.state == UNLISTED) and self._exp_lists(node):
                self._show_kept(node)       # (a round of the experiment loaded: its load lists it)
                child = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
                node.deferred = True
                if child is None:
                    return                  # continues when its load lists it
                node = child
                continue
            if node.state == UNLISTED or (node.state == LISTING and child is None):
                # (one being listed ahead goes first; held: one whose cached listing shows the
                # way is checked, see _recheck)
                self._list(node, later=hold is not None, hold=hold)
                child = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
                if child is None:
                    if hold is not None:
                        self._list(node, hold=hold)     # (not in its cached listing: wait for it)
                    return                  # continues when the listing arrives
            if node.state == FAILED:        # e.g. the share was down: try once more
                if id(node) not in relisted:
                    relisted.add(id(node))
                    self._list(node, hold=hold)
                    return
                break
            if child is None:
                if id(node) not in relisted:
                    relisted.add(id(node))
                    self._list(node, hold=hold)
                    return
                break                       # not listed (e.g. a store not named .zarr)
            node = child
        self._reveal = None
        self.revealed.emit(self.index_of(node))

    def find(self, path):
        """Index of an already listed path, or an invalid index."""
        if self.root is None or not browse.is_within(path, self.root.path):
            return QModelIndex()
        node = self.root
        for part in browse.relative_parts(path, self.root.path):
            node = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
            if node is None:
                return QModelIndex()
        return self.index_of(node)

    # ---- Next/Previous Round -----------------------------------------------------------------
    def node_at(self, path):
        """The node of an already listed path (the root's included), or None."""
        if self.root is None or not browse.is_within(path, self.root.path):
            return None
        node = self.root
        for part in browse.relative_parts(path, self.root.path):
            node = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
            if node is None:
                return None
        return node

    def knows(self, node, name):
        """What the dock knows of `name` in the folder `node`: (True or False: in its rows, else in
        its listing kept in the listing cache; None: neither is known, whether that is a listing
        of this session found current: listed, or found unchanged by its modification time, by
        the user, ahead or by its experiment's load)."""
        current = node.state != FAILED and not node.unsure and bool(node.loaded or (node.listed_at and not node.cached))
        key = name.casefold()
        if node.children or (node.state == LISTED and current):
            return any(c.name.casefold() == key for c in node.children), current
        items = self.cache.get(node.path) if self.cache is not None and is_slow(node.path) else None
        if items:                         # (a round its experiment's load found current, not expanded yet)
            return any(n.casefold() == key for n, _ in items), bool(node.loaded)
        return None, False

    def list_way(self, path):
        """List the first folder on the way from the root to the folder `path` that has no rows
        (for the user; called again as rows come): True once `path` has rows."""
        node = self.root
        if node is None or not browse.is_within(path, node.path):
            return False
        for part in browse.relative_parts(path, node.path) + [None]:
            if not node.children:
                if node.state in (UNLISTED, FAILED):
                    self._list(node)
                return False
            if part is None:
                return True
            node = next((c for c in node.children if c.name.casefold() == part.casefold()), None)
            if node is None or node.kind != DIR:
                return False
        return False

    def call(self, fn, path, callback):
        """fn() on the listing pool, for the user (see _Lister.call)."""
        job = self._lister.call(fn, path, callback)
        self._calls.add(job)
        return job

    def _called(self, job):
        self._calls.discard(job)
        if job.error is None or folder_error(job.error):
            self._answers(job.location)   # (a file found, or not there: the share answers)
        if not job.cancelled:
            job.callback(job)


class _RoundSearch:
    """A Next/Previous Round looking for its movie (FileBrowser.find_round): round after round
    in its direction, each known to hold it (a listing of this session that shows it, or the
    movie read ahead) or asked for the file (one request: a round not listed in this session, or
    whose listing does not show it, as a round being recorded may hold it since), until one has
    it; done(found, skipped, end) then (see find_round)."""

    def __init__(self, browser, path, rounds, row, delta, done):
        self.browser, self.done, self.delta = browser, done, delta
        self.name = ntpath.basename(path)
        self.rounds = rounds
        self.i = math.floor(row) + 1 if delta > 0 else math.ceil(row) - 1
        self.skipped = []                # names of the rounds found without the movie
        self.job = None                  # the file asked for now
        self.over = False

    def at(self):
        """The movie the search looks for now (in the round it is at), or None past the ends."""
        if 0 <= self.i < len(self.rounds):
            return self.rounds[self.i].path.rstrip("\\") + "\\" + self.name
        return None

    def cancel(self):
        self.over = True
        if self.job is not None:
            _pool.cancel(self.job)
            self.job = None

    def step(self):
        """Look at the round it is at: done at once when it is known to hold the movie, or when
        there is none (past the last or first round); else its file is asked for."""
        if self.over:
            return
        b, path = self.browser, self.at()
        if path is None:
            self._finish(None, END)
            return
        has, current = b.model.knows(self.rounds[self.i], self.name)
        if (has and current) or b.movie_known(path):
            self._finish(path, "")
            return
        stat = b.model._lister.stat_file
        self.job = b.model.call(lambda: stat(path), path, self._looked)

    def _looked(self, job):
        if self.over or job is not self.job:
            return
        self.job = None
        err = job.error
        if err is None:
            self._finish(self.at(), "")
        elif folder_error(err):          # not there (nor maybe its round): the next round
            self.skipped.append(self.rounds[self.i].name)
            self.i += self.delta
            self.step()
        else:                            # the share does not answer
            err = (err.strerror if isinstance(err, OSError) else None) or str(err) or type(err).__name__
            self._finish(None, f"{self.rounds[self.i].name} cannot be read: {err}")

    def _finish(self, found, end):
        self.over = True
        self.done(found, list(self.skipped), end)


END = "end"                            # find_round's end: no round further holds the movie


def join_or(names):
    """'A', 'A or B', 'A, B or C'; at most ROUNDS_NAMED names, then how many more."""
    names = list(names)
    if len(names) > ROUNDS_NAMED:
        return ", ".join(names[:ROUNDS_NAMED]) + f" or {len(names) - ROUNDS_NAMED} more"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def experiment_dir(path):
    """The folder of the rounds beside the round of the movie `path` (the folder above its
    folder), or None: a movie in a drive or share root has no rounds beside it."""
    folder = browse.parent_dir(path) if path else None
    return browse.parent_dir(folder) if folder else None


def no_rounds_text(path):
    """Why Next/Previous Round from the movie `path` cannot go anywhere (experiment_dir None)."""
    return f"{ntpath.basename(path)} is not in a round of an experiment"


def round_end_text(path, delta, skipped):
    """Why Next (delta +1) / Previous (-1) Round from `path` (a movie's path in the round the
    search started from) found nothing: that round is the last (first) of the experiment, or
    no round after (before) it has the movie (skipped: the rounds found without it)."""
    name = ntpath.basename(path)
    here = ntpath.basename(ntpath.dirname(path))
    if skipped:
        return f"{name}: no round {'after' if delta > 0 else 'before'} {here} has it (not in {join_or(skipped)})"
    return f"{name}: {here} is the {'last' if delta > 0 else 'first'} round of its experiment"


class _RoundStep:
    """Next/Previous Round presses still to open (FileBrowser.step_round)."""

    def __init__(self, origin, delta):
        self.origin = origin             # the movie the presses started from
        self.left = browse.parent_dir(origin)    # the round left: collapsed once the movie found is selected
        self.delta = delta               # the direction of the last press
        self.base = origin               # ... and the movie it went on from (in the round reached before)
        self.search = None               # the _RoundSearch of the last press, while it looks
        self.found = None                # the movie found last (it opens after the pause)
        self.skipped = []                # rounds found without the movie
        self.due = False                 # the pause is over: it opens once found
        self.queue = []                  # ("round" | "movie", direction) of the presses made while the search
        #                                  looked (Next/Previous Round or Movie): made in turn from the movie it
        #                                  finds (never from a round not confirmed)
        self.end = 0                     # the direction in which the last search found no round further:
        #                                  presses that way stay at the round found (a key held past the end)
        self.end_note = ""               # ... and the note saying so (kept once its movie opens)
        self.fallback = None             # (movie, direction) of a step by name the presses started from, found and
        #                                  not opened yet: it opens if no round further has the FOV (as a press
        #                                  past the end stays at the movie reached)


class _NameStep:
    """Next/Previous Movie presses by name still to open (FileBrowser.step_movie from a movie
    the dock does not list: its round not listed yet, or left to its experiment's load)."""

    def __init__(self, origin, delta):
        self.origin = origin             # the movie the presses started from
        self.delta = delta               # the direction of the last press
        self.job = None                  # the lookup of the movie after the one before, while it runs (one
        #                                  of FileBrowser.name_candidates, in turn)
        self.base = origin               # ... that movie
        self.found = None                # the movie found last (it opens after the pause)
        self.queue = []                  # ("movie" | "round", direction) of the presses made while it looked:
        #                                  made in turn from the movie it finds
        self.due = False                 # the pause is over: it opens once found
        self.note = ""                   # a note to say once its movie is open (a round step made from it found
        #                                  no round further: _open_fallback)


class _HeldKeys(QObject):
    """The keys that moved the selection and are still held down. A held key repeats only
    after the system's repeat delay (Windows: 0.5 s by default), longer than the pause
    before a move opens its movie: nothing opens until they are released. Releases are
    watched in the whole application (the focus may have moved), only while a key is held."""
    released = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.keys = set()
        self.until = 0.0                 # a release missed (e.g. in another program): held until then

    def press(self, key):
        """A press of `key`, repeats included; a tuple of keys: any of them released ends it (a
        key with Shift, e.g. Ctrl+Shift+. which Qt may report as Ctrl+>)."""
        if not self.keys:
            QApplication.instance().installEventFilter(self)
        self.keys.add(key)
        self.until = time.monotonic() + HOLD_S

    def held(self):
        if self.keys and time.monotonic() >= self.until:
            self._clear()
        return bool(self.keys)

    def _clear(self):
        self.keys.clear()
        QApplication.instance().removeEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyRelease and not event.isAutoRepeat():
            k = event.key()
            self.keys = {x for x in self.keys if x != k and not (isinstance(x, tuple) and k in x)}
        if not self.keys or time.monotonic() >= self.until:
            self._clear()
            self.released.emit()
        return False


class _Spinner(QWidget):
    """A small busy indicator: an arc going round while it spins."""
    STEP_MS = 80

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(self.STEP_MS)
        self._timer.timeout.connect(self._turn)

    def spin(self, on):
        if on and not self._timer.isActive():
            self._timer.start()
        elif not on:
            self._timer.stop()
        self.update()

    def spinning(self):
        return self._timer.isActive()

    def _turn(self):
        self._angle = (self._angle + 30) % 360
        self.update()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self.palette().color(QPalette.Highlight if self._timer.isActive() else QPalette.Mid), 2)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(self.rect().adjusted(2, 2, -2, -2), -self._angle * 16, 270 * 16)


class _LoadingLine(QWidget):
    """The Files dock's line about the experiment it loads: a spinner, and "Loading <project>:
    12/40 rounds" (all of it in the tooltip). The count and what the load waits for ("(paused
    while you browse)": its tail) are never cut, so that the line never looks stuck: the
    project's name is shortened in its middle instead, or the tail goes on a second line when
    one is too narrow even then. While an experiment is shown its height is kept (keep_room),
    shown or not: that of its longest text at the dock's width, one line or two."""
    INDENT = 18                          # the spinner and the space after it: the text is this much narrower
    STATES = {"held": " (paused while you browse)",      # what the load waits for, after the count: short
              "paused": " (share not answering)"}        # enough to fit a line of the dock (240 px, Segoe UI 9)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.spinner = _Spinner()
        policy = self.spinner.sizePolicy()
        policy.setRetainSizeWhenHidden(True)    # (the text stays where it is when it goes)
        self.spinner.setSizePolicy(policy)
        self.label = QLabel()
        self.label.setTextFormat(Qt.PlainText)
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # (the dock's width: the text fits it)
        self.progress = None             # (name, done, total, state)
        self._room = None                # (name, rounds, text width) of the experiment shown: its room kept
        self._lines = 2                  # ... the lines of text it has room for
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.spinner, 0, Qt.AlignTop)
        lay.addWidget(self.label, 1)

    def keep_room(self, progress, width):
        """While an experiment is shown (progress: (name, done, total, state); None: none), the
        line's height is that of its longest text, "Loading <name>: <total>/<total> rounds"
        and the longest of STATES, at the text width `width` (the dock's): one line when it
        fits, the name shortened to "Loading …:" at most, else two; the same whether the line
        shows or not, and whatever it says (_lay_out)."""
        self._room = None if progress is None else (progress[0], progress[2], width)
        if self._room is None:
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)      # (QWIDGETSIZE_MAX)
            return
        name, total, width = self._room
        fm = self.label.fontMetrics()
        tail = f"{total}/{total} rounds" + max(self.STATES.values(), key=fm.horizontalAdvance)
        self._lines = 1 if self._head(fm, "Loading", name, max(40, width) - fm.horizontalAdvance(" " + tail)) else 2
        text = fm.boundingRect(QRect(0, 0, 100000, 1000), int(Qt.AlignLeft), "\n".join(["Xg"] * self._lines))
        m = self.label.contentsMargins()
        self.setFixedHeight(max(self.spinner.height(), text.height() + m.top() + m.bottom()))
        self._lay_out()

    @staticmethod
    def _head(fm, word, name, width):
        """"Loading <name>:" in `width` (the name shortened in its middle if need be), or ""
        when even "Loading …:" does not fit."""
        head = f"{word} {name}:"
        if fm.horizontalAdvance(head) <= width:
            return head
        room = width - fm.horizontalAdvance(f"{word} :")
        short = fm.elidedText(name, Qt.ElideMiddle, max(0, room))
        return f"{word} {short}:" if short and fm.horizontalAdvance(f"{word} {short}:") <= width else ""

    def set_progress(self, progress):
        self.progress = progress
        self.spinner.setVisible(progress is not None and progress[3] != "done")
        self.spinner.spin(progress is not None and progress[3] == "loading")
        self._lay_out()

    def text(self):
        return self.label.text()

    def _lay_out(self):
        if self.progress is None:
            self.label.setText("")
            return
        name, done, total, state = self.progress
        if state == "done":
            word, tail = "Loaded", f"{total} rounds"
        else:
            word, tail = "Loading", f"{done}/{total} rounds" + self.STATES.get(state, "")
        one = f"{word} {name}: {tail}"
        self.label.setToolTip(one)
        fm = self.label.fontMetrics()
        width = max(40, self.label.width() if self.label.isVisible() else self.width() - self.INDENT)
        head = f"{word} {name}:" if fm.horizontalAdvance(one) <= width else "" if (
            self._room is not None and self._lines > 1) else self._head(fm, word, name, width - fm.horizontalAdvance(
                " " + tail))
        if head:                          # (one line: the name shortened in its middle if need be)
            self.label.setText(f"{head} {tail}")
        else:                             # (two: the tail whole on the second, unless the dock is narrower still)
            head = self._head(fm, word, name, width) or fm.elidedText(f"{word} {name}:", Qt.ElideRight, width)
            self.label.setText(head + "\n" + fm.elidedText(tail, Qt.ElideRight, width))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._lay_out()


class _Tree(QTreeView):
    """A tree view that tells whether a change of its current item comes from the user's
    keys or mouse (user_input), not from the model (rows removed by a refresh), the focus
    (Qt makes the first row current when the tree gets the focus) or the code."""

    def __init__(self, held_keys):
        super().__init__()
        self.user_input = False
        self.held_keys = held_keys
        self.key_hook = lambda event: False     # a key the browser takes instead (FileBrowser._tree_key)
        self.used = lambda: None                # the user used the list (a click, the wheel)

    def _user(self, handler, event):
        self.user_input = True
        try:
            handler(self, event)
        finally:
            self.user_input = False

    def keyPressEvent(self, event):
        if event.key() not in MODIFIER_KEYS:
            self.held_keys.press(event.key())
        jobs.gate.user_active()
        if self.key_hook(event):
            event.accept()
            return
        self._user(QTreeView.keyPressEvent, event)

    def mousePressEvent(self, event):
        jobs.gate.user_active()
        self.used()
        if event.button() == Qt.RightButton:    # (its menu: the current row, and what it opens, stay)
            event.accept()
            return
        self._user(QTreeView.mousePressEvent, event)

    def wheelEvent(self, event):
        self.used()
        super().wheelEvent(event)

    def mouseMoveEvent(self, event):
        self._user(QTreeView.mouseMoveEvent, event)


class FileBrowser(QWidget):
    """Path bar (Enter goes there), Up, Refresh, and the tree. A click or Enter on a movie
    asks for it at once; a keyboard move asks after OPEN_DELAY_MS without further moves.
    Nothing else that changes the current item (a refresh, the focus, a reveal) opens one."""
    open_requested = Signal(str)         # a movie path
    beside_requested = Signal(str)       # a movie path to show beside the movie shown (its row's menu)
    round_open_requested = Signal(str, str)     # Next/Previous Round: a movie path, and a note (rounds skipped) or ""
    note_requested = Signal(str)         # a note for the status bar (Next/Previous Round found no round)
    shown_requested = Signal()           # the user picked the movie shown: an open still to come is dropped
    root_changed = Signal(str)           # by the user (path bar, Up): to be remembered
    pending_changed = Signal()           # pending_path changed
    tree_changed = Signal()              # another root, or a movie revealed: the neighbours may differ
    rounds_changed = Signal()            # rows came or went in the rounds beside the movie shown (or their folder)
    dropped = Signal(str)                # a file or folder was dropped on the dock (the main window places it)

    def __init__(self, lister=browse.list_folder, parent=None, cache=None, stamp=browse.folder_stamp,
                 stat_file=os.stat):
        super().__init__(parent)
        self.shown_path = None           # the movie the main window shows
        self.pending_path = None         # a movie selected by keyboard (or Next/Previous), opening after the pause
        self.movie_known = lambda path: False   # whether a movie's file was found lately (read ahead: the
        #                                         main window's), so that Next/Previous Round needs no request
        self._revealing = False
        self._restoring = False          # the root is the one remembered from the last session
        self._moves = 0                  # the user's moves of the current item
        self._moves_at_reveal = 0        # ... when the last reveal started (a later one wins over it), or when
        #                                  the movie it shows was asked for from the dock (_open_pending)
        self._roots = 0                  # the user's changes of the folder shown (path bar, Up)
        self._roots_at_show = 0          # ... when the movie shown was shown (show_movie)
        self._asked = None               # (path key, _moves) of the movie the dock last asked to open
        self._used = 0                   # the user's uses of the list (a click, the wheel, the scroll bar, a folder
        #                                  expanded or collapsed): a reveal after one leaves the list where it is
        self._used_at_reveal = 0         # ... when the last reveal started
        self._image_at = None            # when the movie shown had its first image (release_held): a reveal
        #                                  later than REVEAL_LATE_S after it leaves the list where it is
        self._last_move = 0.0            # when the last keyboard move (or Next/Previous) was made
        self._step_after_reveal = None   # (path key, delta, whether that movie opens if the step goes nowhere, its
        #                                  path) of step_movie, once that movie is revealed (its round listed for
        #                                  the user: presses made meanwhile go on from it)
        self._round = None               # Next/Previous Round presses still to open (_RoundStep)
        self._round_wait = None          # (delta, movie, until, fallback): a press waiting for the rounds of its
        #                                  experiment
        self._round_collapse = None      # (path key of a movie a round step opens, the round it left): collapsed
        #                                  when that movie is revealed
        self._round_opening = None       # the movie a round step (or a step by name) is opening (its round maybe
        #                                  not listed: the selection still names the movie before): the current
        #                                  movie of the next step, until it is shown (or another open, a move of
        #                                  the user's); one that failed to open stays so (round_open_over)
        self._name_step = None           # Next/Previous Movie presses by name still to open (_NameStep)
        self._note_on_show = None        # (path key, note): said once that movie is shown (an open clears the notes)
        self._opened_by = None           # (path key, delta, "movie" | "round") of the movie a Next/Previous (Movie,
        #                                  a keyboard move; or Round) opened: movie_step, round_step
        self._move_dir = 0               # the direction (+1, -1; 0: not known) of the last move of the selection
        #                                  by the user's keys or Next/Previous (pending_step)
        self._scroll_anchor = None       # (top row, its y) while rows above it come and go
        self.model = MovieTreeModel(lister, self, cache if cache is not None else ListingCache(), stamp, stat_file)
        self.model.revealed.connect(self._select_revealed)
        self.model.root_listed.connect(self._root_listed)
        for sig in (self.model.rowsInserted, self.model.rowsRemoved):
            sig.connect(self._rows_changed)
        for sig in (self.model.rowsAboutToBeInserted, self.model.rowsAboutToBeRemoved):
            sig.connect(self._anchor_scroll)       # before the view's own slots ...

        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Folder")
        self.path_edit.returnPressed.connect(self._go_typed)
        style = self.style()
        self.up_button = QToolButton()
        self.up_button.setIcon(style.standardIcon(QStyle.SP_FileDialogToParent))
        self.up_button.setToolTip("Up one folder")
        self.up_button.setAutoRaise(True)
        self.up_button.clicked.connect(self.go_up)
        self.refresh_button = QToolButton()
        self.refresh_button.setIcon(style.standardIcon(QStyle.SP_BrowserReload))
        self.refresh_button.setToolTip("Refresh (F5)")
        self.refresh_button.setAutoRaise(True)
        self.refresh_button.clicked.connect(self.refresh)
        self.note = QLabel()
        self.note.setStyleSheet("color: #808080;")
        self.note.setWordWrap(True)
        self.note.hide()
        self.loading = _LoadingLine()          # an experiment being loaded (see the module docstring)
        self.loading.hide()
        self._load_timer = QTimer(self)        # ... said once loading takes LOAD_NOTE_MS
        self._load_timer.setSingleShot(True)
        self._load_timer.setInterval(LOAD_NOTE_MS)
        self._load_timer.timeout.connect(self._show_loading)
        self._done_timer = QTimer(self)        # ... and that it is loaded, for LOAD_DONE_MS
        self._done_timer.setSingleShot(True)
        self._done_timer.setInterval(LOAD_DONE_MS)
        self._done_timer.timeout.connect(self.loading.hide)
        self._progress = None
        self._room = None                      # the progress of the experiment shown, whose line's room is kept
        self.model.experiment_progress.connect(self._experiment_progress)

        self.held_keys = _HeldKeys(self)
        self.held_keys.released.connect(self._keys_released)
        self.tree = _Tree(self.held_keys)
        self.tree.setModel(self.model)
        for sig in (self.model.rowsInserted, self.model.rowsRemoved):
            sig.connect(self._keep_scroll)         # ... and after them
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setAnimated(False)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tree.setTextElideMode(Qt.ElideMiddle)
        self.tree.clicked.connect(self._open_now)
        self.tree.activated.connect(self._open_now)       # Enter (and double-click)
        self.tree.selectionModel().currentChanged.connect(self._current_changed)
        self.tree.expanded.connect(self._expanded)
        self.tree.collapsed.connect(self._collapsed)
        self.tree.key_hook = self._tree_key
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._row_menu)
        self.tree.used = self._dock_used
        for bar in (self.tree.verticalScrollBar(), self.tree.horizontalScrollBar()):
            bar.actionTriggered.connect(self._dock_used)     # (dragged, or its arrows or page clicked)
        self.model.is_open = self.tree.isExpanded

        self._open_timer = QTimer(self)
        self._open_timer.setSingleShot(True)
        self._open_timer.setInterval(OPEN_DELAY_MS)
        self._open_timer.timeout.connect(self._open_after_pause)
        self._slow_timer = QTimer(self)
        self._slow_timer.setSingleShot(True)
        self._slow_timer.setInterval(SLOW_LISTING_MS)
        self._slow_timer.timeout.connect(lambda: self._set_note("Listing..."))

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(2)
        bar.addWidget(self.path_edit, 1)
        bar.addWidget(self.up_button)
        bar.addWidget(self.refresh_button)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)
        lay.addLayout(bar)
        lay.addWidget(self.note)
        lay.addWidget(self.tree, 1)
        lay.addWidget(self.loading)            # (below the list: when it shows or goes, no row moves)
        self._update_bar()
        self._expand_folder = None             # the folder to expand once a reveal reaches it (select_folder)
        self.setAcceptDrops(True)              # files and folders dragged from Explorer (see dropEvent)
        self.path_edit.setAcceptDrops(False)   # (not typed into the path bar as file:/// text)

    # ---- files and folders dropped on the dock ---------------------------------------------
    @staticmethod
    def _dropped_paths(event):
        return [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._dropped_paths(event):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if self._dropped_paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Accept the drop and hand it on once the drop is over (Explorer waits meanwhile)."""
        paths = self._dropped_paths(event)
        if paths:
            event.acceptProposedAction()
            QTimer.singleShot(0, self, lambda: self.dropped.emit(paths[0]))

    # ---- root ------------------------------------------------------------------------------
    @property
    def root(self):
        return None if self.model.root is None else self.model.root.path

    def set_root(self, path, by_user=False, later=False):
        self._open_timer.stop()
        self._restoring = False
        self._step_after_reveal = None         # a pending Next/Previous belongs to the old tree
        self._drop_round()
        self._round_collapse = None
        self._set_pending(None)
        self.model.set_root(path, later)
        self._update_bar()
        self._set_note("")
        if path and not self.model.rowCount():
            self._slow_timer.start()           # "Listing..." only when it takes a while (nothing cached)
        if by_user:
            self._roots += 1
        if by_user and path:
            self.root_changed.emit(path)
        self.tree_changed.emit()

    def save_listings(self):
        """Write the listing cache now (the app is closing)."""
        if self.model.cache is not None:
            self.model.cache.flush()

    def restore_root(self, path):
        """The root remembered from the last session (its cached listing shown, if any, and
        listed again when the share has no reads). If it cannot be listed (it no longer
        exists, or its share is down), the dock starts empty, without a note."""
        self.set_root(path, later=True)
        self._restoring = True

    def release_held(self):
        """The movie shown has its first image: the folders its reveal waits for are listed now."""
        if self._image_at is None:
            self._image_at = time.monotonic()
        self.model.release_held()

    def _expanded(self, index):
        if not self._revealing:
            self._dock_used()
        self.model.expanded(index, by_user=not self._revealing)

    def _collapsed(self, index):
        if not self._revealing:
            self._dock_used()
        self.model.collapsed(index)

    def _dock_used(self, *args):
        """The user used the list (a click, the wheel or the scroll bar, a folder expanded or
        collapsed): a reveal begun before arrives without moving it (_select_revealed)."""
        self._used += 1

    def _tree_key(self, event):
        """Up and Down in the list while it cannot select the movie shown and the row still
        selected is the movie of before: the dock shows the folder of the movie shown, only its
        row missing (its round not in the rows yet: left to its experiment's load, or not
        listed), the current row is another movie, and the user did not move the selection nor
        change the folder shown (path bar, Up) since it was shown. They go from the movie shown,
        by name as Ctrl+. and Ctrl+, do, not from that row. Otherwise (a folder row, no row,
        another folder shown) they move the selection as usual. True when taken."""
        if event.key() not in (Qt.Key_Up, Qt.Key_Down) or event.modifiers() not in (Qt.NoModifier,
                                                                                     Qt.KeypadModifier):
            return False
        shown, cur = self.shown_path, self.tree.currentIndex()
        folder = browse.parent_dir(shown) if shown else None
        node = self.model.node_at(folder) if folder else None
        if (node is None or node.kind != DIR or self._moves != self._moves_at_reveal
                or self._roots != self._roots_at_show or self.model.find(shown).isValid()
                or not cur.isValid() or cur.data(KIND_ROLE) not in MOVIES
                or browse.path_key(cur.data(PATH_ROLE) or "") == browse.path_key(shown)):
            return False
        self.step_movie(1 if event.key() == Qt.Key_Down else -1, event.key())
        return True

    def share_answers(self, path):
        """The window read a movie's metadata on the share of `path`: it answers (listings
        ahead stopped there, as it seemed down, go on)."""
        self.model.share_answers(path)

    def shutdown(self):
        """The window closes: no folder is listed for it any more."""
        self._open_timer.stop()
        self._drop_round()
        self.model.shutdown()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)

    def go_up(self):
        jobs.gate.user_active()
        up = browse.parent_dir(self.root) if self.root else None
        if up:
            self.set_root(up, by_user=True)

    def refresh(self):
        jobs.gate.user_active()
        self.model.refresh(self.tree.isExpanded)

    def _go_typed(self):
        jobs.gate.user_active()
        path = browse.norm_path(self.path_edit.text())
        if path is None:
            self._set_note("Type a full folder path, e.g. D:\\data or \\\\server\\share\\folder")
            return
        low = path.lower()
        if self.root and browse.path_key(path) == browse.path_key(self.root):
            self.refresh()                       # Enter on the shown folder keeps the tree
        elif low.endswith((".dax", ".zarr", ".inf")):
            shown = self.shown_path is not None and browse.path_key(path) == browse.path_key(self.shown_path)
            if shown:                            # (the movie shown is not opened again)
                self.shown_requested.emit()
            else:
                self.open_requested.emit(path)   # the main window opens and reveals it
            self._update_bar()                   # the bar shows the folder of the tree again
        else:
            self.set_root(path, by_user=True)

    def _root_listed(self, err):
        self._slow_timer.stop()
        restoring, self._restoring = self._restoring, False
        if err and restoring:
            self.set_root(None)
            return
        self._set_note(f"Cannot list this folder: {err}" if err else "")

    def _update_bar(self):
        self.path_edit.setText(self.root or "")
        self.path_edit.setCursorPosition(len(self.path_edit.text()))   # show the end of a long path
        self.path_edit.setToolTip(self.root or "")
        self.up_button.setEnabled(bool(self.root) and browse.parent_dir(self.root) is not None)

    def _set_note(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def _experiment_progress(self, progress):
        """The experiment loaded: the line says how far its load is once listing its rounds
        takes LOAD_NOTE_MS (a load over sooner says nothing: no flicker; nor do its rounds'
        modification times, nor the wait of a window just opened for the user's first action:
        "checking", during which a line shown keeps its count), then that
        it is loaded, LOAD_DONE_MS. Its room below the list is kept while an experiment is
        shown, so that the list never changes size when it shows or goes."""
        if progress is None:
            self._progress = None
            self._load_timer.stop()
            self._done_timer.stop()
            self.loading.hide()
            self._keep_room(None)
            return
        self._keep_room(progress)
        if progress[3] == "checking":
            if not self.loading.isVisibleTo(self):
                self._load_timer.stop()        # (said once rounds are listed: not for the times alone)
                self._progress = progress
            return
        self._progress = progress
        if progress[3] == "done":
            self._load_timer.stop()
            if self.loading.isVisibleTo(self) and not self._done_timer.isActive():
                self.loading.set_progress(progress)
                self._done_timer.start()
            return
        self._done_timer.stop()
        if self.loading.isVisibleTo(self):
            self.loading.set_progress(progress)
        elif not self._load_timer.isActive():
            self._load_timer.start()

    def _show_loading(self):
        if self._progress is not None and self._progress[3] in ("loading", "held", "paused"):
            self.loading.show()
            self.loading.set_progress(self._progress)

    def _keep_room(self, progress):
        """The loading line's room is kept (hidden or not) while an experiment is shown
        (progress: its last; None: none shown), its height that of its text at the dock's width
        (_LoadingLine.keep_room)."""
        on = progress is not None
        policy = self.loading.sizePolicy()
        if policy.retainSizeWhenHidden() != on:
            policy.setRetainSizeWhenHidden(on)
            self.loading.setSizePolicy(policy)
        self._room = progress
        self.loading.keep_room(progress, self._text_width())

    def _text_width(self):
        """The width of the loading line's text: the dock's, less its margins and the spinner."""
        m = self.layout().contentsMargins()
        return self.width() - m.left() - m.right() - _LoadingLine.INDENT

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._room is not None:            # (narrower or wider: its text may take one line more or less)
            self.loading.keep_room(self._room, self._text_width())

    def loading_text(self):
        """What the line about the experiment loaded says ("" when it is hidden)."""
        return self.loading.text() if self.loading.isVisibleTo(self) else ""

    # ---- the shown movie -------------------------------------------------------------------
    def show_movie(self, path, step=None, hold=False):
        """The main window opened `path` (by any route): show and select it in the tree
        without opening it again. A movie outside the root moves the root to its grandparent
        (the main window remembers it with the movie's folder). step: step_movie's delta,
        made once this movie is revealed; any other show_movie (or root) cancels it. hold:
        on a share, the folders to list on the way wait for release_held() (the movie's first
        image: a cold listing would hold up its reads), F5 or REVEAL_HOLD_S; its round, in an
        experiment loaded, is left to the load (see MovieTreeModel.reveal)."""
        self.shown_path = self.model.shown = path
        self._round_opening = None               # (shown now; or another movie opened since)
        self._restoring = False
        key = browse.path_key(path)
        note, self._note_on_show = self._note_on_show, None
        if note is not None and note[0] == key:  # (after the open cleared the notes of the movie before)
            self.note_requested.emit(note[1])
        name = self._name_step
        if name is not None and browse.path_key(name.origin) != key:
            self._drop_name()                    # (a step by name from another movie: another one shown)
            self._open_timer.stop()
            self._set_pending(None)
        self._set_pending(self.pending_path)     # opened: no longer pending
        if self.root is None or not browse.is_within(path, self.root):
            self.set_root(browse.default_root(path))
        if step is not None:
            self._step_after_reveal = (key, step, False, path)
        elif self._step_after_reveal is not None and self._step_after_reveal[0] != key:
            self._step_after_reveal = None       # (a step from this movie, asked while it opened, stays)
        asked, self._asked = self._asked, None   # (opened from the dock: the moves made since it was asked win)
        self._moves_at_reveal = asked[1] if asked is not None and asked[0] == key else self._moves
        self._roots_at_show = self._roots
        self._used_at_reveal = self._used
        self._image_at = None
        self.model.set_focus(path)
        hold = hold and step is None and is_slow(path)
        experiment = experiment_dir(path)        # (the folder of its round)
        self.model.reveal(path, time.monotonic() + REVEAL_HOLD_S if hold else None,
                          experiment if experiment and browse.is_within(experiment, self.root) else None)

    def show_folder(self, path):
        """The main window opened what the folder `path` holds as one image (a MERlin output):
        no movie of the tree is the one shown; the root moves to the folder above it when it
        is outside the root, and its row is selected once listed."""
        self.shown_path = self.model.shown = None
        self._round_opening = None
        self._restoring = False
        self._drop_name()
        self._open_timer.stop()
        self._set_pending(None)
        self._step_after_reveal = None
        if self.root is None or not browse.is_within(path, self.root):
            self.set_root(browse.parent_dir(path) or path)
        self.select_folder(path)

    def select_folder(self, path, expand=False):
        """Select the row of a folder below the root (its parents listed and expanded on the
        way), without opening anything; expand: and expand it (its movies listed)."""
        self._expand_folder = browse.path_key(path) if expand else None
        self._moves_at_reveal = self._moves
        self._roots_at_show = self._roots
        self._used_at_reveal = self._used
        self.model.reveal(path)

    def neighbours(self, path):
        """(previous, next) movie in the folder of `path` as the tree lists it: None at either
        end. When the tree shows that folder but not `path` in it (not listed yet, or a round
        left to its experiment's load; a movie recorded since), the movies beside it by name
        (by_name); both None when it does not show the folder (another folder shown)."""
        idx = self.model.find(path) if path else QModelIndex()
        if not idx.isValid():
            folder = self.model.node_at(browse.parent_dir(path)) if path and browse.parent_dir(path) else None
            return self.by_name(path) if folder is not None and folder.kind == DIR else (None, None)
        parent, out = idx.parent(), []
        for delta in (-1, 1):
            row, found = idx.row() + delta, None
            while found is None and 0 <= row < self.model.rowCount(parent):
                j = self.model.index(row, 0, parent)
                if j.data(KIND_ROLE) in MOVIES:
                    found = j.data(PATH_ROLE)
                row += delta
            out.append(found)
        return tuple(out)

    def by_name(self, path):
        """(previous, next) movie beside the movie `path` by name, for a folder the dock does not
        list with it: the first of name_candidates either way, None at either end or without a
        name to go by. A guess: looked up before it opens (step_movie, stackctl next), or read
        ahead (its open checks its file)."""
        return tuple((self.name_candidates(path, delta) or [None])[0] for delta in (-1, 1))

    def name_candidates(self, path, delta):
        """The movies that may be after (delta +1) or before (-1) the movie `path` by name, in
        the order to look them up: the one beside it in its folder's rows kept (an earlier
        listing, the listing cache's: none there at its end); else the name numbered one above
        (below: Conv_zscan_010.dax after Conv_zscan_009.dax), and the one beside it in a round
        beside that the dock lists (the next, the previous: an experiment's rounds hold the same
        FOVs) when that is another (a FOV that round lacks would be skipped: it comes second, a
        round may be numbered otherwise); without a number, that one. [] when none."""
        folder = browse.parent_dir(path)
        if folder is None:
            return []
        name = ntpath.basename(path)
        low, ext = name.casefold(), ntpath.splitext(name)[1].casefold()
        joined = lambda n: folder.rstrip("\\") + "\\" + n     # noqa: E731
        m = _FOV_NUMBER.match(name)
        numbered = None
        if m is not None and int(m.group(2)) + delta >= 0:
            stem, digits, rest = m.groups()
            numbered = joined(f"{stem}{str(int(digits) + delta).zfill(len(digits))}{rest}")
        for names, own in self._rows_beside(path, folder):
            movies = [n for n in names if ntpath.splitext(n)[1].casefold() == ext]
            keys = [n.casefold() for n in movies]
            if low in keys:
                i = keys.index(low) + delta
                hit = joined(movies[i]) if 0 <= i < len(movies) else None
                if own:                   # (its own rows: what its folder held)
                    return [hit] if hit else []
                out = [p for p in (numbered, hit) if p]
                return [p for i, p in enumerate(out) if browse.path_key(p) not in {browse.path_key(q) for q in out[:i]}]
        return [numbered] if numbered else []

    def _rows_beside(self, path, folder):
        """(movie names, whether they are the folder's own) of the folder's rows kept (or of the
        listing cache), then of the rounds next to it and before it that the dock lists
        (name_candidates)."""
        node = self.model.node_at(folder)
        if node is not None and node.children:
            yield [c.name for c in node.children if c.kind in MOVIES], True
        elif self.model.cache is not None and is_slow(folder):
            items = self.model.cache.get(folder)
            if items:
                yield [n for n, k in items if k in MOVIES], True
        got = self.rounds_of(path)
        if got is not None:
            rounds, row = got
            for i in (math.floor(row) + 1, math.ceil(row) - 1):
                if 0 <= i < len(rounds) and rounds[i].children and browse.path_key(rounds[i].path) != \
                        browse.path_key(folder):
                    yield [c.name for c in rounds[i].children if c.kind in MOVIES], False

    def look_beside(self, path, delta, done):
        """The movie after (delta +1) or before (-1) the movie `path` by name (name_candidates,
        in turn), for a movie the dock does not list: done(found) on the UI thread, maybe at once:
        its path if it is there (read ahead: no request; else its file looked up, one or two
        quick requests on a share, ~25 ms each on the NAS, where listing a round cold takes
        ~2 s), else None (no name to go by, not there, or the share does not answer: its
        folder is to be listed). Ctrl+. walks the candidates the same way (_name_look)."""
        self._look_first(self.name_candidates(path, delta), done)

    def _look_first(self, cands, done, started=None):
        """done(the first of the movies `cands` that is there, or None), looking them up in turn
        (a movie read ahead needs no request: done then maybe at once); started(job) as each
        lookup begins (the one to cancel while it runs)."""
        target = cands[0] if cands else None
        if target is None or self.movie_known(target):
            done(target)
            return
        stat = self.model._lister.stat_file

        def looked(job):
            if job.error is None:
                done(target)
            elif len(cands) > 1 and folder_error(job.error):     # (not there: the next one)
                self._look_first(cands[1:], done, started)
            else:
                done(None)
        job = self.model.call(lambda: stat(target), target, looked)
        if started is not None:
            started(job)

    def _anchor_scroll(self, parent, first, last):
        """Rows are about to come or go in view: keep the row at the top of the list where it
        is (rows inserted or removed above it must not move the list under the user)."""
        if self._scroll_anchor is not None or (parent.isValid() and not self.tree.isExpanded(parent)):
            return
        top = self.tree.indexAt(QPoint(1, 1))
        if top.isValid():
            self._scroll_anchor = (QPersistentModelIndex(top), self.tree.visualRect(top).top())

    def _keep_scroll(self, *args):
        anchor, self._scroll_anchor = self._scroll_anchor, None
        if anchor is None or not anchor[0].isValid():
            return
        self.tree.scrollTo(QModelIndex(anchor[0]), QAbstractItemView.PositionAtTop)
        if anchor[1] and self.tree.verticalScrollMode() == QAbstractItemView.ScrollPerPixel:
            bar = self.tree.verticalScrollBar()
            bar.setValue(bar.value() - anchor[1])

    def _view_anchor(self):
        """(the row at the top of the list, its y, the scroll bars' values): what keeps the rows
        in view where they are (_restore_anchor) while folders expand or collapse elsewhere."""
        top = self.tree.indexAt(QPoint(1, 1))
        return (QPersistentModelIndex(top), self.tree.visualRect(top).top() if top.isValid() else 0,
                self.tree.verticalScrollBar().value(), self.tree.horizontalScrollBar().value())

    def _restore_anchor(self, anchor):
        top, y, value, across = anchor
        self.tree.horizontalScrollBar().setValue(across)
        p = QModelIndex(top) if top.isValid() else QModelIndex()
        shown = p.isValid()
        q = p.parent()
        while shown and q.isValid():      # (a row in a folder collapsed meanwhile is not shown)
            shown, q = self.tree.isExpanded(q), q.parent()
        bar = self.tree.verticalScrollBar()
        if not shown:
            bar.setValue(value)
            return
        self.tree.scrollTo(p, QAbstractItemView.PositionAtTop)
        if y and self.tree.verticalScrollMode() == QAbstractItemView.ScrollPerPixel:
            bar.setValue(bar.value() - y)

    def _select_revealed(self, index):
        """A reveal arrived: select it, unless the user moved the selection since it began
        (their choice, and the movie it is about to open, win). The list moves only when the
        row is not in view (a row just clicked stays under the mouse), and not at all when the
        user used the list since the reveal began (scrolled, clicked, a folder expanded), or it
        comes more than REVEAL_LATE_S after the movie's image with the mouse over the list (a
        round left to its experiment's load is listed seconds later: the user may be aiming at
        another row by then): the rows in view then stay where they are, the movie selected
        where it is."""
        step, self._step_after_reveal = self._step_after_reveal, None
        self.tree_changed.emit()
        if not index.isValid() or self._moves != self._moves_at_reveal:
            return
        tree = self.tree
        late = self._image_at is not None and time.monotonic() - self._image_at > REVEAL_LATE_S
        still = self._used != self._used_at_reveal or (late and tree.viewport().underMouse())
        self._revealing = True
        try:
            anchor = self._view_anchor() if still else None
            p = index.parent()
            while p.isValid():
                tree.expand(p)
                p = p.parent()
            fold, self._round_collapse = self._round_collapse, None
            if fold is not None and fold[0] == browse.path_key(index.data(PATH_ROLE)) and not still:
                self._collapse_round(fold[1], index)     # (first: the rows it takes away would move the row;
            #                                              the list kept still: the round left stays expanded)
            if anchor is not None:
                auto = tree.hasAutoScroll()
                tree.setAutoScroll(False)     # (the view scrolls to a new current row otherwise)
                try:
                    tree.selectionModel().setCurrentIndex(index, QItemSelectionModel.ClearAndSelect)
                finally:
                    tree.setAutoScroll(auto)
                self._restore_anchor(anchor)
            else:
                in_view = tree.viewport().rect().contains(tree.visualRect(index))
                tree.selectionModel().setCurrentIndex(index, QItemSelectionModel.ClearAndSelect)
                if not in_view:
                    tree.scrollTo(index, QAbstractItemView.PositionAtCenter)
        finally:
            self._revealing = False
        expand, self._expand_folder = getattr(self, "_expand_folder", None), None
        if expand is not None and expand == browse.path_key(index.data(PATH_ROLE)) and index.data(KIND_ROLE) == DIR:
            tree.expand(index)
        if step is not None and step[0] == browse.path_key(index.data(PATH_ROLE)) \
                and index.data(KIND_ROLE) in MOVIES:
            if not self._step_tree(index, step[1]) and step[2]:     # (the step asked for before it was revealed)
                self._start_open_timer()          # (none further: the movie a step by name found opens)
                self._set_pending(index.data(PATH_ROLE))

    # ---- opening ---------------------------------------------------------------------------
    def _current_changed(self, current, previous):
        """Only the user's keys and mouse move the selection towards a movie to open."""
        self.model.set_focus(current.data(PATH_ROLE) or self.shown_path)
        if self._revealing or not self.tree.user_input:
            return
        self._drop_round()                    # (the user's move wins over a round step still to open,
        self._round_opening = None            # and over one opening: the selection is the current movie)
        if current.isValid():
            self._moves += 1
        if current.data(KIND_ROLE) not in MOVIES:
            self._open_timer.stop()
            self._set_pending(None)
            return
        same = previous.isValid() and current.parent() == previous.parent()
        self._move_dir = (1 if current.row() > previous.row() else -1) if same else 0
        self._start_open_timer()              # restarts: holding an arrow key opens nothing
        self._set_pending(current.data(PATH_ROLE))

    def _start_open_timer(self):
        """The pause before a keyboard move (or Next/Previous) opens its movie: short for a
        single move, longer when moves follow each other quickly (only the last opens)."""
        now = time.monotonic()
        quick, self._last_move = now - self._last_move >= REPEAT_S, now
        self._open_timer.start(QUICK_OPEN_MS if quick else OPEN_DELAY_MS)

    def _set_pending(self, path):
        if path is not None and self.shown_path is not None and browse.path_key(path) == browse.path_key(self.shown_path):
            path = None
        if path != self.pending_path:
            self.pending_path = path
            self.pending_changed.emit()

    def _open_after_pause(self):
        """A keyboard move (or Next/Previous) is over: open the movie, unless its key is still
        held (then after it is released), or a dialog is open, which acts on the movie shown
        (then once it is closed)."""
        if QApplication.activeModalWidget() is not None or self.held_keys.held():
            self._open_timer.start()
            return
        step = self._round
        if step is not None:                  # Next/Previous Round: its movie, once found
            step.due = True
            if step.search is None:
                self._open_round(step)
            return
        name = self._name_step
        if name is not None:                  # Next/Previous Movie by name: its movie, once found
            name.due = True
            if name.job is None and name.found is not None:
                self._open_name(name)
            return
        cur, pending = self.tree.currentIndex(), self.pending_path
        if pending is not None and browse.path_key(cur.data(PATH_ROLE) or "") != browse.path_key(pending):
            self._open_path(pending, self._move_dir)    # (the rows do not show it: never the row still selected)
            return
        self._open_now(cur, step=self._move_dir)

    def _keys_released(self):
        if self._open_timer.isActive():
            self._open_timer.start()          # the pause starts at the release

    def cancel_pending_open(self):
        """The main window opened a movie by another route: a keyboard move or Next/Previous
        still waiting to open is dropped (the movie the user picked stays)."""
        self._open_timer.stop()
        self._step_after_reveal = None
        self._drop_round()
        self._round_opening = None
        self._set_pending(None)

    def round_open_over(self, path, failed=False):
        """The open of the movie a round step asked for is over (opened, or dropped by another
        open or Close): it is no longer the current movie of the next step. One that failed
        (a .dax without its .inf, a store cut short) stays so while the same movie is shown and
        the user does not move the selection: the next press goes on past it, as the dock may
        not list its round to select it (the step from a selection moved onto it does so); a
        press that comes back to the movie shown makes that one current again (_back_to_shown)."""
        if failed:
            return
        if self._round_opening is not None and browse.path_key(path) == browse.path_key(self._round_opening):
            self._round_opening = None

    def round_step(self, path):
        """The direction (+1, -1) of the Next/Previous Round that opened the movie `path`, if one
        did (its movie still shown), else 0: the reads ahead go that way first."""
        return self._step_of(path, "round")

    def movie_step(self, path):
        """The direction (+1, -1) of the Next/Previous Movie (or keyboard move in the dock) that
        opened the movie `path`, if one did, else 0: the reads ahead go that way first."""
        return self._step_of(path, "movie")

    def _step_of(self, path, kind):
        d = self._opened_by
        return d[1] if d is not None and d[2] == kind and path and d[0] == browse.path_key(path) else 0

    def round_opened(self, path, delta):
        """The movie `path` is opened by a Next (delta +1) / Previous (-1) Round (stackctl too)."""
        self._opened_by = (browse.path_key(path), delta, "round")

    def movie_opened(self, path, delta):
        """The movie `path` is opened by a Next (delta +1) / Previous (-1) Movie (a keyboard move
        in the dock, stackctl next / prev too; delta 0: the direction is not known)."""
        self._opened_by = (browse.path_key(path), delta, "movie")

    @property
    def pending_step(self):
        """The direction (+1, -1) of the keyboard move or Next/Previous that selected the movie
        pending (it opens after the pause), else 0: the next press that way selects the movie
        beside it on that side, read ahead next."""
        return self._move_dir if self.pending_path is not None else 0

    def _row_menu(self, pos):
        """A movie's menu: Open Beside (the movie shown, its row and what opens next stay)."""
        index = self.tree.indexAt(pos)
        if not index.isValid() or index.data(KIND_ROLE) not in MOVIES:
            return
        path = index.data(PATH_ROLE)
        menu = QMenu(self.tree)
        menu.addAction("Open Beside", lambda: self.beside_requested.emit(path))
        self.exec_menu(menu, self.tree.viewport().mapToGlobal(pos))

    @staticmethod
    def exec_menu(menu, at):
        menu.exec(at)

    def _open_now(self, index, step=None):
        """Open the movie at `index` (a click, Enter; step: the movie selected by the keyboard
        move or Next/Previous whose pause is over, `step` its direction, 0 if not known: see
        movie_step)."""
        self._open_timer.stop()
        self._drop_round()
        if step is None:
            self._set_pending(None)
        if not index.isValid() or index.data(KIND_ROLE) not in MOVIES:
            self._set_pending(None)
            return
        path = index.data(PATH_ROLE)
        if self.shown_path is not None and browse.path_key(path) == browse.path_key(self.shown_path):
            self._back_to_shown()           # back to the movie shown: it stays (a movie still opening does not)
            return
        if step is None:
            self._opened_by = None
        else:
            self.movie_opened(path, step)
        self._open_pending(path, lambda: self.open_requested.emit(path))

    def _open_pending(self, path, emit):
        """emit() opens `path`, the movie pending (a step's, its pause over); then it is no
        longer pending (after: until the open has begun, the movie after it stays among the
        reads ahead, read on during the open: ui_main._plan_ahead). The user's moves made from
        now on win over its reveal once it is shown (show_movie): a press made while it opens
        (on a share its metadata take a moment) is not undone by its selection."""
        self._asked = (browse.path_key(path), self._moves)
        emit()
        if self.pending_path is not None and browse.path_key(self.pending_path) == browse.path_key(path):
            self._set_pending(None)

    def step_movie(self, delta, key=None):
        """Select the next (delta=+1) or previous (-1) movie in the folder of the current
        movie; it opens after the usual pause (key: the shortcut's key, held down: after its
        release). False at either end of the folder. The current movie is the one selected,
        unless the selection is still that of before the movie shown was opened another way
        (on a share its folder is listed once its image is drawn): then the movie shown; and
        before both, the movie a step is opening whose folder the dock may not list yet (a
        round step's, a step by name's), or the movie a step by name found and opens after the
        pause. When the dock does not list the current movie (its round not listed yet, or
        left to its experiment's load; the root moved up or away), the step goes by name
        (_step_by_name): no listing is waited for."""
        jobs.gate.user_active()
        if key is not None:
            self.held_keys.press(key)
        name, step = self._name_step, self._round
        busy = name if name is not None and name.job is not None else (
            step if step is not None and step.search is not None else None)
        if busy is not None:              # a press more while the movie before (a step by name's, or a round
            busy.queue.append(("movie", delta))     # step's) is looked up: made from the movie it finds
            busy.due = False
            self._start_open_timer()
            return True
        reveal = self._step_after_reveal
        if step is None and name is None and reveal is not None and len(reveal) > 3:
            if delta == reveal[1]:        # (a step by name lists its round for the user: a press more that way
                return True               # stays at the movie reached, as past a round's end; the other way, it is
            self._step_after_reveal = None      # made from that movie, and the step after the listing dropped)
            cur = self.model.find(reveal[3])
            if not cur.isValid():
                return self._step_by_name(reveal[3], delta, self.shown_path or reveal[3])
            return self._movie_from(reveal[3], delta, origin=self.shown_path)
        found = step.found if step is not None else None
        self._drop_round()
        base = found or (name.found if name is not None else None) or self._round_opening
        if found is not None:             # (the movie a round step found, not opened yet: on from it)
            return self._movie_from(found, delta, origin=step.origin)
        if base is not None:
            cur = self.model.find(base)
        else:
            cur = self.tree.currentIndex()
            if self._selection_stale(cur):
                base = self.shown_path
                cur = self.model.find(base)
        if base is not None and not cur.isValid():
            return self._step_by_name(base, delta, name.origin if name is not None else base)
        if not cur.isValid():
            return False
        return self._step_tree(cur, delta)

    def _movie_from(self, base, delta, queue=(), origin=None):
        """step_movie from the movie `base`, found by a step not opened yet (a round step's, from
        the movie `origin`): in its folder's rows if the dock lists it, else by name; then the
        presses `queue` made meanwhile, in turn. With no movie further, `base` opens."""
        cur = self.model.find(base)
        if not cur.isValid():
            step = _NameStep(origin or base, delta)
            step.base = base
            step.queue = list(queue)
            self._name_step = step
            self._start_open_timer()
            self._name_look(step)
            return True
        if not self._step_tree(cur, delta):
            self._moves += 1
            self.tree.setCurrentIndex(cur)
            self._start_open_timer()
            self._set_pending(base)
        for kind, d in queue:
            (self.step_movie if kind == "movie" else self.step_round)(d)
        return True

    def _step_tree(self, cur, delta):
        """step_movie from the movie at `cur`, in the rows of its folder."""
        parent, row = cur.parent(), cur.row() + delta
        while 0 <= row < self.model.rowCount(parent):
            idx = self.model.index(row, 0, parent)
            if idx.data(KIND_ROLE) in MOVIES:
                self._moves += 1
                self._move_dir = delta
                self.tree.setCurrentIndex(idx)
                self.tree.scrollTo(idx)
                self._start_open_timer()
                self._set_pending(idx.data(PATH_ROLE))
                return True
            row += delta
        self.model.relist(self.model.node(parent))   # at the end: movies recorded since?
        return False

    def _step_by_name(self, base, delta, origin):
        """step_movie from `base`, a movie the dock does not list: the movie beside it by name
        (by_name) is looked up (_name_look: one or two quick requests, none when it was read ahead,
        as the next and previous FOV of the movie shown are) and opens after the pause, as a
        keyboard move's would; presses made meanwhile go on from it. With no name to go by, or
        not there (a gap, the end of the round), the folder is listed for the user first and
        the step made in its rows (one listing: what the dock did before for every such step)."""
        step = _NameStep(origin, delta)
        step.base = base
        self._name_step = step
        self._start_open_timer()
        self._name_look(step)
        return True

    def _name_look(self, step):
        """The movie beside step.base by name (name_candidates, in turn, as look_beside walks
        them: _look_first): taken at once when read ahead, else looked up (step.job, the lookup
        running); then the presses made meanwhile, in turn (in a loop: those of movies read
        ahead need no request)."""
        while step is self._name_step:
            step.found, now = None, []

            def done(found, now=now):
                if step.job is None:      # (at once: a movie read ahead)
                    now.append(found)
                else:
                    self._name_looked(step, found)
            self._look_first(self.name_candidates(step.base, step.delta), done,
                             lambda job: setattr(step, "job", job))
            if not now or not self._name_found(step, now[0]):
                return

    def _name_looked(self, step, found):
        if step is not self._name_step:
            return
        step.job = None
        if self._name_found(step, found):
            self._name_look(step)

    def _name_found(self, step, found):
        """The movie a step by name found (None: none by name, or not there). True when a press
        made meanwhile is to be made from it (_name_look)."""
        if found is None:                 # (none by name: the press moved nothing)
            back = list(step.queue)
            while back and back[0] == ("movie", step.delta):
                back.pop(0)
            if back:                      # presses made meanwhile the other way (or Next/Previous Round): from
                kind, delta = back[0]     # step.base (presses past the end stay there, as round steps do)
                self._name_step = None
                if kind == "movie":
                    self._movie_from(step.base, delta, back[1:], step.origin)
                else:
                    self._set_pending(None)
                    self._round_from(step.base, delta, back[1:], (step.base, step.delta) if step.base != step.origin
                                     else None)
                return False
            self._name_step = None        # (none queued: its folder listed, then the step; from a movie found
            self._open_timer.stop()       # by the press before, that one opens if there is none further)
            self._set_pending(None)
            self._reveal_then_step(step.base, step.delta, opens=step.base != step.origin)
            return False
        step.found = found
        self._move_dir = step.delta
        self._set_pending(found)
        if step.queue:                    # the presses made meanwhile, from the movie found
            kind, delta = step.queue.pop(0)
            if kind == "movie":
                step.base, step.delta = found, delta
                return True
            rest, step.queue = step.queue, []     # (Next/Previous Round: from the round of the movie found,
            self._name_step = None                # which opens if no round further has it)
            self._round_from(found, delta, rest, (found, step.delta))
            return False
        if step.due and not self._open_timer.isActive():
            self._open_name(step)
        return False

    def _open_name(self, step):
        """The pause after steps by name is over and their movie found: it opens (_open_path)."""
        self._name_step = None
        self._open_path(step.found, step.delta, step.note)

    def _open_path(self, path, delta, note=""):
        """Open the movie `path` a step selected (its pause over; `delta` its direction), which
        the rows may not show (a step by name's: its round not listed): as from the dock, the
        current movie of the next step until it is shown (see _round_opening); `note` is said
        once it is."""
        self._open_timer.stop()
        if self.shown_path is not None and browse.path_key(path) == browse.path_key(self.shown_path):
            self._back_to_shown()
            return
        self._note_on_show = (browse.path_key(path), note) if note else None
        self._round_opening = path
        self.movie_opened(path, delta)
        self._open_pending(path, lambda: self.open_requested.emit(path))

    def _back_to_shown(self):
        """A step (by name, or a round step) came back to the movie shown, which stays: it is
        the current movie of the next step again, not a movie that failed to open before
        (_round_opening, kept so that a press went on past it: this one went back)."""
        failed, self._round_opening = self._round_opening, None
        d = self._opened_by
        if failed is not None and d is not None and d[0] == browse.path_key(failed):
            self._opened_by = None
        self._set_pending(None)
        self.shown_requested.emit()

    def _drop_name(self):
        step, self._name_step = self._name_step, None
        if step is not None and step.job is not None:
            _pool.cancel(step.job)
            step.job = None

    def _reveal_then_step(self, path, delta, opens=False):
        """Reveal `path` (a movie the dock does not list), listing its folder for the user now,
        then make the step from it (_select_revealed); opens: `path` opens if there is no movie
        further (a step by name found it, not opened yet). Presses made meanwhile (the listing
        may take seconds) go on from `path` (step_movie, step_round): those the same way stay
        there, as presses past a round's end do; another drops this step."""
        if self.root is None or not browse.is_within(path, self.root):
            self.set_root(browse.default_root(path))
        self._step_after_reveal = (browse.path_key(path), delta, opens, path)
        self._moves_at_reveal = self._moves
        self._used_at_reveal = self._used
        self.model.set_focus(path)
        self.model.reveal(path)

    def _selection_stale(self, cur):
        """Whether the current movie is the movie shown rather than the selection `cur`: the
        selection is no movie, or still that of before the movie shown was opened another way
        (on a share its folder is listed once its image is drawn)."""
        shown = self.shown_path
        stale = (shown and self._moves == self._moves_at_reveal and cur.isValid()
                 and browse.path_key(cur.data(PATH_ROLE)) != browse.path_key(shown))
        return bool((cur.data(KIND_ROLE) not in MOVIES or stale) and shown)

    # ---- Next/Previous Round ---------------------------------------------------------------
    def rounds_of(self, path):
        """The rounds beside the round of the movie `path`: the folders of its experiment (the
        folder above its folder) as the dock lists them (only those named as HAL names rounds
        when its own folder is), and where its round is among them: (rounds (nodes), its row,
        or row - 0.5 when the dock does not list it: it would come before that row); None when
        the dock has no rows of that folder (listed, or the listing cache's)."""
        folder = browse.parent_dir(path) if path else None
        exp = browse.parent_dir(folder) if folder else None
        node = self.model.node_at(exp) if exp else None
        if node is None or node.kind != DIR:
            return None
        here = ntpath.basename(folder.rstrip("\\"))
        hal = browse.is_round_name(here)
        rounds = [c for c in node.children if c.kind == DIR and (not hal or browse.is_round_name(c.name))]
        if not rounds:
            return None
        key = here.casefold()
        row = next((i for i, c in enumerate(rounds) if c.name.casefold() == key), None)
        if row is None:                   # (a round new since the experiment was listed)
            k = browse.natural_key(here)
            return rounds, sum(browse.natural_key(c.name) < k for c in rounds) - 0.5
        return rounds, row

    def want_rounds(self, path):
        """The rounds beside the movie `path` (rounds_of), or None after asking for the rows of
        its experiment: the dock shows that folder then (as the open of a movie in it would:
        browse.default_root), or lists the folders on the way to it."""
        got = self.rounds_of(path)
        if got is not None or not path:
            return got
        exp = browse.parent_dir(browse.parent_dir(path) or path)
        if exp is None:
            return None
        if self.root is None or not browse.is_within(exp, self.root):
            self.set_root(exp)
        else:
            self.model.list_way(exp)
        return None

    def round_neighbours(self, path):
        """(previous, next) movie named as `path` (the same FOV) in the rounds beside its round
        (rounds_of), passing the rounds whose rows (or listing kept) show it is not there; a
        round of no known rows counts (reading it ahead checks its file): None at either end,
        and both when the dock has no rows of its experiment."""
        got = self.rounds_of(path)
        if got is None:
            return None, None
        rounds, row = got
        name = ntpath.basename(path)
        out = []
        for delta in (-1, 1):
            i = math.floor(row) + 1 if delta > 0 else math.ceil(row) - 1
            hit = None
            while hit is None and 0 <= i < len(rounds):
                if self.model.knows(rounds[i], name)[0] is not False:
                    hit = rounds[i].path.rstrip("\\") + "\\" + name
                i += delta
            out.append(hit)
        return tuple(out)

    def find_round(self, path, delta, done):
        """Look for the movie named as `path` (the same FOV) in the round after (delta +1) or
        before (-1) its round (rounds_of), and on past the rounds without it (_RoundSearch).
        done(found, skipped, end) on the UI thread (maybe at once): found, the movie's path or
        None; skipped, the names of the rounds found without it; end, why none was found (END:
        no round further holds it; else the share's error), else "". Returns the search (its
        cancel() drops it), or None when the dock has no rows of the experiment (done is not
        called: see want_rounds)."""
        got = self.rounds_of(path)
        if got is None:
            return None
        search = _RoundSearch(self, path, *got, delta, done)
        search.step()
        return search

    def experiment_of(self, path):
        """The node of the folder of the rounds beside the movie `path` (rounds_of), or None."""
        got = self.rounds_of(path)
        return got[0][0].parent if got is not None else None

    @property
    def pending_round(self):
        """The direction (+1, -1) of a Next/Previous Round whose movie is pending, else 0."""
        step = self._round
        return step.delta if step is not None and step.found is not None and step.search is None else 0

    def step_round(self, delta, key=None):
        """Next (delta=+1) / Previous (-1) Round: the movie named as the current movie (as for
        step_movie: the selection, or the movie shown), the same FOV, in the next / previous
        round of its experiment (find_round); it opens after the usual pause (key: the
        shortcut's key, or keys, held down: after the release), so quick presses go on round
        after round and open the last only. Once found, the dock selects it if it lists it (its
        round expanded, the round left collapsed), else it does when it is opened. With no round
        further holding it, the status bar says so (note_requested) and the experiment's folder
        is listed again (rounds recorded since). A press made while the round reached is looked
        up is made from the round it finds (a key held while the NAS is busy repeats faster than
        it answers); presses past the last (first) round stay at the round found. The movie a
        round step is opening is the current movie before the selection (its round may not be
        listed). False when there is no current movie."""
        jobs.gate.user_active()
        if key is not None:
            self.held_keys.press(key)
        self._round_wait = None
        step = self._round
        if step is None:
            name = self._name_step                # (Next Movie by name still to open: from its movie)
            if name is not None and name.job is not None:     # (... still looked up: from the movie it finds)
                name.queue.append(("round", delta))
                name.due = False
                self._start_open_timer()
                return True
            reveal = self._step_after_reveal
            if name is None and reveal is not None and len(reveal) > 3:     # (a step by name lists its round for
                self._step_after_reveal = None    # the user: from the movie the presses reached, the step after the
                return self._round_from(reveal[3], delta,      # listing dropped; it opens if no round has it)
                                        (reveal[3], reveal[1]) if reveal[2] else None)
            base = (name.found or name.base) if name is not None else self._round_opening
            fallback = (name.found, name.delta) if name is not None and name.found else None
            if name is not None:
                self._drop_name()
                self._set_pending(None)
            if base is None:
                cur = self.tree.currentIndex()
                base = self.shown_path if self._selection_stale(cur) else cur.data(PATH_ROLE)
                if not base or (cur.data(KIND_ROLE) not in MOVIES and base != self.shown_path):
                    return False
            return self._round_from(base, delta, fallback=fallback)
        elif step.search is not None:      # a press more while the round reached is looked up:
            step.queue.append(("round", delta))     # made from the round it finds
            step.due = False
            self._start_open_timer()
            return True
        elif step.end == delta:            # past the last (first) round: it stays at the round found
            step.due = False
            self._start_open_timer()
            return True
        else:                              # a press more: on from the round reached
            base = step.found or step.origin
        return self._round_on(step, delta, base)

    def _round_from(self, base, delta, queue=(), fallback=None):
        """step_round from the movie `base` (a new round step); then the presses `queue` made
        meanwhile, in turn, from the round it finds. fallback: (base, the direction of the step
        by name that found it), when that step has not opened it yet: it opens if no round
        further has the FOV (_round_found)."""
        if experiment_dir(base) is None:      # (a movie in a drive or share root)
            self.note_requested.emit(no_rounds_text(base))
            if fallback is not None:
                self._open_fallback(fallback, False, no_rounds_text(base))
            return True
        step = _RoundStep(base, delta)
        step.queue = list(queue)
        step.fallback = fallback
        return self._round_on(step, delta, base)

    def _round_on(self, step, delta, base):
        self._start_open_timer()
        got = self.want_rounds(base)
        if got is None:                    # (the rows of its experiment to come: the press is made then)
            if step.found is None:
                self._round = None
                self._round_wait = (delta, base, time.monotonic() + ROUND_WAIT_S, step.fallback)
                if self.pending_path is None:
                    self._open_timer.stop()
            else:                          # (its movie found before opens after the pause)
                self._round = step
            return True
        self._round = step
        step.due = False
        self._search_round(step, delta, base, got)
        return True

    def _search_round(self, step, delta, base, got):
        step.delta, step.base = delta, base
        step.search = _RoundSearch(self, base, *got, delta,
                                   lambda found, skipped, end: self._round_found(step, found, skipped, end))
        step.search.step()

    def _round_found(self, step, found, skipped, end):
        if step is not self._round:
            return
        step.search = None
        step.skipped += [s for s in skipped if s not in step.skipped]
        if found is None:
            queue = list(step.queue)       # (presses past it: it stays at the round found last)
            while queue and queue[0] == ("round", step.delta):
                queue.pop(0)
            step.queue.clear()
            text = round_end_text(step.base, step.delta, skipped) if end == END else end
            if end == END:
                step.end, step.end_note = step.delta, text
            self.note_requested.emit(text)
            exp = self.experiment_of(step.base) if end == END else None
            if exp is not None:            # (rounds recorded since: found by the next press)
                self.model.relist(exp)
            if queue:                      # the presses made meanwhile the other way, or Next/Previous Movie:
                kind, delta = queue[0]     # from the round found last (else the round it started from)
                base = step.found or step.base
                if kind == "movie":
                    self._round = None
                    self._movie_from(base, delta, queue[1:], step.origin)
                    return
                got = self.rounds_of(base)
                if got is not None:
                    step.queue = queue[1:]
                    self._search_round(step, delta, base, got)
                    return
            if step.found is None:         # nothing to open (a keyboard move pending before still opens; the
                self._round = None         # movie a step by name found, not opened yet, opens)
                if step.fallback is not None:
                    self._open_fallback(step.fallback, step.due, text)
                elif self.pending_path is None:
                    self._open_timer.stop()
                return
        else:
            step.found, step.end, step.end_note = found, 0, ""
            self._set_pending(found)
            self._select_round(step)
            if step.queue:                 # the presses made meanwhile, from the movie found
                kind, delta = step.queue.pop(0)
                if kind == "movie":        # (Next/Previous Movie: the FOV beside it, in its round)
                    rest, step.queue = step.queue, []
                    self._round = None
                    self._movie_from(found, delta, rest, step.origin)
                    return
                got = self.rounds_of(found)
                if got is not None:
                    self._search_round(step, delta, found, got)
                    return
                step.queue.clear()
        if step.due and not self._open_timer.isActive():
            self._open_round(step)

    def _open_fallback(self, fallback, due, note):
        """A round step found no round further: the movie a step by name had found (not opened
        yet; fallback: (path, its direction)), from which the round press was made, opens after
        the pause (at once if it is over: due), as that step's would, and `note` (why no round
        was found) stays once it is open, as a round step's end note does."""
        path, delta = fallback
        name = _NameStep(self.shown_path or path, delta)
        name.base = name.found = path
        name.note = note
        self._name_step = name
        self._move_dir = delta
        self._set_pending(path)
        if due and not self._open_timer.isActive():
            self._open_name(name)
        elif not self._open_timer.isActive():
            self._start_open_timer()

    def _select_round(self, step):
        """The movie a round step found is selected if the dock lists it (the round left collapsed)."""
        idx = self.model.find(step.found)
        if not idx.isValid():
            return
        self._moves += 1
        self._revealing = True
        try:
            p = idx.parent()
            while p.isValid():
                self.tree.expand(p)
                p = p.parent()
            self.tree.setCurrentIndex(idx)
            self._collapse_round(step.left, idx)
            step.left = browse.parent_dir(step.found)
            self.tree.scrollTo(idx)
        finally:
            self._revealing = False

    def _collapse_round(self, folder, index):
        """The round `folder` left by a round step is collapsed (the movie at `index`, in another
        round, is selected now)."""
        if not folder:
            return
        idx = self.model.find(folder)
        if idx.isValid() and idx != index.parent() and idx.parent() == index.parent().parent() \
                and self.tree.isExpanded(idx):
            self.tree.collapse(idx)

    def _open_round(self, step):
        """The pause after round steps is over and their movie found: it opens; the note says
        which rounds were skipped on the way (those between the round of the first press's
        movie and the round found), and that its round is the last (first) when presses went
        past it."""
        self._round = None
        self._open_timer.stop()
        path = step.found
        if path is None:
            self._set_pending(None)
            return
        if self.shown_path is not None and browse.path_key(path) == browse.path_key(self.shown_path):
            self._back_to_shown()         # (back round after round to the movie shown: it stays)
            return
        lo, hi = sorted([browse.natural_key(ntpath.basename(ntpath.dirname(p))) for p in (step.origin, path)])
        skipped = [s for s in step.skipped if lo < browse.natural_key(s) < hi]
        note = f"{ntpath.basename(path)} is not in {join_or(skipped)}: skipped." if skipped else ""
        note = " ".join(n for n in (note, step.end_note) if n)
        self._round_collapse = (browse.path_key(path), step.left)
        self._round_opening = path
        self.round_opened(path, step.delta)
        self._open_pending(path, lambda: self.round_open_requested.emit(path, note))

    def _drop_round(self):
        """A round step (or a step by name) still to open is dropped (another open, a move of the
        user's, another root)."""
        step, self._round = self._round, None
        self._round_wait = None
        if step is not None and step.search is not None:
            step.search.cancel()
        self._drop_name()

    def _rows_changed(self, parent, *args):
        """Rows came or went: in the rounds beside the movie shown (or their folder) the movies
        read ahead there may differ (rounds_changed); a round step waiting for the rounds of its
        experiment is made (after this model signal)."""
        shown = self.shown_path
        exp = browse.parent_dir(browse.parent_dir(shown) or shown) if shown else None
        if exp is not None:
            folder = self.model.node(parent)
            up = browse.parent_dir(folder.path) if folder is not None else None
            if folder is not None and (browse.path_key(folder.path) == browse.path_key(exp)
                                       or (up is not None and browse.path_key(up) == browse.path_key(exp))):
                self.rounds_changed.emit()
        w = self._round_wait
        if w is None:
            return
        if time.monotonic() > w[2]:
            self._round_wait = None
        elif self.rounds_of(w[1]) is not None:
            self._round_wait = None
            QTimer.singleShot(0, self, lambda: self._round_wait is None and self._round is None
                              and self._round_from(w[1], w[0], fallback=w[3]))
        else:
            QTimer.singleShot(0, self, lambda: self.model.list_way(
                browse.parent_dir(browse.parent_dir(w[1]) or w[1]) or w[1]))
