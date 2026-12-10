"""Main window: menus, image canvas, position sliders, B&C panel, Files dock and status bar.

Pixels are never read on the UI thread: a background loader (loader.py) reads the planes of
the position shown first, then prefetches the rest of the movie, nearest z first, into a
frame cache shared by the movies of the session. A position whose planes are not loaded yet
keeps the last image on screen until they arrive; a newer position supersedes it.

A movie opens with its hyperstack layout (layout.py: HAL's settings file, else a guess from
pixel values) at the middle z, each channel's range set by ImageJ's Auto on its middle plane
(Next/Previous Round keeps the ranges of the image shown instead: ROUND_KEEPS_CONTRAST).

Its metadata (reader, settings file) are read on a background thread (metadata.py): the
window never freezes on a slow share. The movies likely opened next (the next and previous
movie in the folder of the movie shown, and of the one selected by keyboard; the same FOV in
the next and previous round of its experiment) are read ahead: their metadata and the planes
they need first (those drawn where they would open, and the open-time Auto planes), so that
Next/Previous (Movie or Round) shows them at once.

A NAS answers nothing else while it lists a folder cold: so a movie's own reads come
first. Its folder is listed in the Files dock, and its neighbours read ahead, once it is
ready (its first image drawn and its open-time Auto planes read: _check_ready); its planes
one z step away then count as the user's (no experiment's listing begins before they are
read; after a step's open they are read as such: _request_near); and a step through the
movie shown, read from memory or not (_stepped), holds an experiment's listings back as an
open, a click or a press does (for jobs.Gate.after_user(): the user's next step, press or
click may come seconds later), so that none of them meets one begun meanwhile.
While the movie shown is not all in memory, the reads ahead give way to its own (_plan_ahead:
a new position moves the planes of AHEAD_MOVED movies only, the others' once it is).

The window is drawn first at launch: what it does not need to be drawn waits for its first
paint (_start: the listing cache, read on a thread, then the Files dock's root remembered;
then, their imports made on a thread meanwhile, the gate's sharing and the remote control;
from the paint on, the imports of opening a movie, on a thread of their own: the XML parser of
HAL's settings first, which every open needs, then numcodecs, so that a movie clicked or sent
by stackctl as the window appears hardly waits for them).
"""
import os
import threading
import time
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QFontMetrics, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QDockWidget, QFileDialog, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QStyle, QVBoxLayout,
                               QWidget)

from . import browse, io_zarr, jobs, layout
from . import hyperstack as hs
from . import presets as ps
from .contrast import auto_adjust, plane_stats
from .document import Document, FrameReadError, PlaneMissing
from .frame_cache import FrameCache, movie_key
from .io_open import open_movie
from .io_zarr import OpenCancelled, find_store_root
from .listing_cache import ListingCache
from .loader import AHEAD, OPEN, FrameLoader
from .metadata import MetaReader, NeedsChoice
from .render import GRAY_LUT
from .ui_beside import Beside
from .ui_browser import FileBrowser
from .ui_canvas import ImageCanvas, to_qimage
from .ui_channels import MAX_BOXES, ChannelsPanel
from .ui_contrast import ContrastPanel
from .ui_dims import DimensionBar
from .ui_merfish import GenesPanel, Merfish, SpotLayer

# the one channel drawn when an image stack opens: the first of these names (a list, or names
# separated by commas, e.g. "750,647,405") that it has a channel of; the environment variable
# if set (empty: every channel), else settings.json "default_channel"
DEFAULT_CHANNEL = os.environ.get("STACKVIEW_DEFAULT_CHANNEL")
PREFETCH_SHARE = 0.75      # prefetch at most this share of the frame cache (the nearest frames)
DRAG_PREVIEW_STEP = 2      # while a slider is dragged, draw every 2nd pixel when zoomed out
RAPID_S = 0.15             # ... and while positions follow each other this fast (a held arrow key)
FILES_WIDTH = 240
GUESSES_KEPT = 512         # channel counts guessed from pixel values, by movie
FAILED_GUESS = 0.5         # share of the sampled frames that must be readable for a guess
REOPEN_GAP = 5.0           # a movie that changed on disk is opened again at most this often (s)
AUTO_RETRY_S = 1.0         # a middle plane the share did not deliver is read again after 1, 2, 4 s
OPEN_WAIT_S = 0.03         # open_path waits this long for a movie's metadata (a local disk: open at once)
MODAL_RETRY_MS = 100       # metadata come while a dialog is open: the movie opens once it is closed
AHEAD_MOVIES = 6           # movies read ahead at most: the next and previous FOV and the same FOV in the
#                            next and previous round (and the movie selected by keyboard, and the one after it)
AHEAD_SHARE = 0.1          # their planes take at most this share of the frame cache
AHEAD_AFTER_MS = 1500      # the planes read ahead follow the position shown once it stayed this long
AHEAD_OTHERS_S = 1.0       # a movie a step opened (Next/Previous Movie or Round, a keyboard move) has the movie a
#                            step more that way read ahead first, the others beside it once it is shown this long:
#                            pressing on (every ~0.7 s), the share reads the next one only (the other key's movie
#                            read too from the step on, the prefetch of the movie shown would get less of the share:
#                            the first steps through it would find fewer planes in memory)
AHEAD_MOVED = 3            # while the movie shown is not all in memory, a new position moves the planes read ahead
#                            of these movies only, in this order: the movie a step more that way, the next FOV, the
#                            previous FOV, the same FOV a round further the way of the last step (the next round
#                            otherwise); the others' once it is (polled every AHEAD_POLL_MS): its prefetch is not
#                            slowed by them (steps through z as quick as before the round neighbours), and
#                            Ctrl+, / Ctrl+. after steps through z find their movie as before them
AHEAD_POLL_MS = 1000
NEAR_AFTER_S = 0.6         # the planes one z step from the position of a movie a step opened are read (as the user's,
#                            before the other reads ahead) once the movie a step more that way is, or this long after
#                            its open with no press since (pressing every ~0.7 s, the next press comes first: the
#                            user may step through z next); after any other open the prefetch reads them first, the
#                            reads ahead beside it (a press then finds its movie as soon as before)
START_QUIET_S = 30.0       # no listing nobody waits for this long after the window opens (jobs.gate):
#                            the first movie (a click, stackctl open) has the share to itself (as after
#                            anything the user does: jobs.USER_QUIET_S); nor an experiment's listing, unless
#                            the user does something first: then jobs.Gate.after_user() after that (a stackctl
#                            open that started StackView: after its open; jobs.Gate.calm_start)
STARTUP_WAIT_MS = 1000     # what waits for the window's first paint (_start) runs this long after the
#                            event loop starts at the latest (a window shown minimized is not painted)
STARTED_DELAY_MS = 30      # ... and what waits for the Files rows of the root remembered, this long after
#                            they are set (Qt paints them first: its paints are posted at low priority)
PRELOAD_WAIT_S = 2.0       # ... and for the imports it needs (preload_started, on a thread), this long at most
STEP_CALM_EVERY_S = 0.2    # the calm of an experiment's listings after a step through z, channels or the display
#                            (jobs.Gate.after_user(), as after a click: _stepped) is said to jobs.gate at most this
#                            often while steps follow each other (a held key)
ROUND_KEEPS_CONTRAST = True    # Next/Previous Round keeps the channels' display ranges (as many channels; a
#                                fixed 16-bit range still wins): the same FOV compared across rounds
ROUND_KEYS = {+1: (Qt.Key_Period, Qt.Key_Greater), -1: (Qt.Key_Comma, Qt.Key_Less)}    # Next/Previous Round's
#                            key in either form Qt may report it (held: it opens once released)


class _Wake(QObject):
    """Emitted from loader threads; Qt queues it to the UI thread."""
    woke = Signal()


class _FirstPaint(QObject):
    """Watches the main window for its first paint, then has it do what it put off (_start)
    in the next turn of the event loop: after the paint is on screen. (A zero timer started
    before would run first: Windows paints once the posted events are handled.)"""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, event):
        if obj is self.win and event.type() == QEvent.Paint:
            self.win.removeEventFilter(self)
            QTimer.singleShot(0, self.win, self.win._start)
        return False


class _Dock(QDockWidget):
    """A dock whose title is shown as written: Qt takes the & of "B&C" for a shortcut mark
    (showing "BC") in the dock's title bar, its tab when docks are tabbed together and the
    menus listing the docks (its toggle action), so its window title is "B&&C" there. A
    floating dock's title bar is Windows', which shows the title as it is: "B&C" then."""

    def __init__(self, title, parent=None):
        super().__init__(title.replace("&", "&&"), parent)
        self.title = title
        self.topLevelChanged.connect(self._show_title)

    def _show_title(self, floating):
        escaped = self.title.replace("&", "&&")
        self.setWindowTitle(self.title if floating else escaped)
        self.toggleViewAction().setText(escaped)    # (Qt sets it to the window title)

    def initStyleOption(self, option):
        super().initStyleOption(option)
        option.title = self.title.replace("&", "&&")


class _OpenDialog(QDialog):
    """File > Open's dialog: the folders and image stacks of a folder (browse.list_folder, as
    the Files dock lists: a zarr store is one row, picked as a whole), listed on a thread of
    its own with a "Listing..." bar meanwhile (a round folder on a share takes seconds, and
    Qt's own file dialog many more). A double-click or Enter goes into a folder or picks a
    stack; the path bar takes a folder or a stack typed or pasted. self.path: the stack picked."""
    listed = Signal(int, str, object)     # (generation, folder, [(name, kind)] or the OSError)

    def __init__(self, parent, title, start):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(640, 520)
        self.path = None
        self.folder = None
        self._gen = 0
        self.path_edit = QLineEdit()
        self.path_edit.returnPressed.connect(lambda: self._go(self.path_edit.text().strip().strip('"')))
        up = QPushButton("Up")
        up.setAutoDefault(False)
        up.clicked.connect(lambda: self.show_folder(os.path.dirname(self.folder.rstrip("\\/"))))
        self.rows = QListWidget()
        self.rows.itemActivated.connect(lambda item: self._go(os.path.join(self.folder, item.text())))
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)           # (busy: a listing has no length known ahead)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.note = QLabel()
        buttons = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        for b in buttons.buttons():
            b.setAutoDefault(False)       # (Enter in the path bar goes there; in the list it opens the row)
        buttons.accepted.connect(self._open_row)
        buttons.rejected.connect(self.reject)
        top = QHBoxLayout()
        top.addWidget(self.path_edit)
        top.addWidget(up)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.bar)
        lay.addWidget(self.rows)
        lay.addWidget(self.note)
        lay.addWidget(buttons)
        self.listed.connect(self._listed)
        self.show_folder(start)

    def show_folder(self, folder):
        """List this folder (on a thread; the rows come when it is done)."""
        self.folder = folder = os.path.normpath(folder)
        self._gen += 1
        self.path_edit.setText(folder)
        self.rows.clear()
        self.bar.show()
        self.note.setText(f"Listing {os.path.basename(folder) or folder}...")

        def work(gen=self._gen):
            try:
                found = browse.list_folder(folder)
            except OSError as e:
                found = e
            try:
                self.listed.emit(gen, folder, found)
            except RuntimeError:          # the dialog was closed meanwhile
                pass
        threading.Thread(target=work, daemon=True).start()

    def _listed(self, gen, folder, found):
        if gen != self._gen:
            return
        self.bar.hide()
        if isinstance(found, OSError):
            self.note.setText(f"Cannot list {folder}: {found.strerror or found}")
            return
        style = self.style()
        icons = {True: style.standardIcon(QStyle.SP_DirIcon), False: style.standardIcon(QStyle.SP_FileIcon)}
        for name, kind in found:
            item = QListWidgetItem(icons[kind == browse.DIR], name)
            item.setData(Qt.UserRole, kind)
            self.rows.addItem(item)
        stacks = sum(kind != browse.DIR for _, kind in found)
        self.note.setText(f"{stacks} image stack{'s' * (stacks != 1)}, {len(found) - stacks} "
                          f"folder{'s' * (len(found) - stacks != 1)}")
        if found:
            self.rows.setCurrentRow(0)
            self.rows.setFocus()

    def _open_row(self):
        item = self.rows.currentItem()
        if item is not None:
            self._go(os.path.join(self.folder, item.text()))

    def _go(self, path):
        """Into a folder; a stack (or a file of a zarr store) is the pick."""
        if not path:
            return
        store = find_store_root(path)
        if store is not None or (path.lower().endswith(browse.MOVIE_SUFFIXES) and os.path.isfile(path)):
            self.path = store or path
            self.accept()
        elif os.path.isdir(path):
            self.show_folder(path)
        else:
            self.note.setText(f"Not a folder or an image stack: {path}")


def preload_openers():
    """Import what opening a movie needs and the window does not (the XML parser of HAL's
    settings, ~37 ms, first: every open reads them, and a stackctl open sent as the window
    appears must not wait behind numcodecs; then numcodecs for zarr chunks: ~0.5 s on the lab
    PC), on a background thread from the window's first paint on (__main__ does it at launch
    for a movie given), so that the first open does not wait for them (a zarr movie opened
    before they are, ~0.6-0.8 s after the paint beside the window's other imports, still may)."""
    for preload in (layout.preload, io_zarr.preload):
        try:
            preload()
        except Exception:         # (imported again by the open, which reports the error)
            pass


_preloaded = threading.Event()    # preload_started is done (or was never needed)
_preloading = []                  # ... its thread and preload_openers', once started (once per process)


def preload_started():
    """Import what the window does once it is drawn and its Files rows shown (_run_startup)
    and the window itself does not need: hashlib (OpenSSL's DLL, ~30 ms: the gate's sharing)
    and the remote control's modules (QtNetwork, the pipe's: ~0.15 s; QtCore, QtGui and
    QtWidgets are imported already), on a thread started at the first paint, so that the
    main thread never stops answering for them."""
    try:
        import hashlib  # noqa: F401
        from . import ui_remote  # noqa: F401
    except Exception:             # (imported again where they are used, which reports the error)
        pass
    finally:
        _preloaded.set()


def _read_metadata(path, array_path, choose):
    """A movie's reader and HAL settings, on a metadata thread (metadata.MetaReader). The
    settings file next to `path` is read while the movie is opened (both wait on the share)."""
    early = {}

    def read():
        try:
            early["s"] = layout.read_settings(path)
        except Exception:             # e.g. a NUL in the path: open_movie reports it
            pass
    reader = threading.Thread(target=read, daemon=True, name="stackview-settings")
    reader.start()
    movie = open_movie(path, array_path, choose=choose)
    movie_path = getattr(movie, "path", None)
    if not movie_path:
        return movie, None
    if layout.settings_path(movie_path) != layout.settings_path(path):   # e.g. a file inside a store
        return movie, layout.read_settings(movie_path)
    reader.join()
    return movie, early.get("s")


def _several_arrays(path, choice):
    """Why a store with several movie arrays was not opened, and how to open one."""
    store = path.rstrip("\\/")
    if store.lower().endswith(".inf"):
        store = store[:-4] + ".zarr"
    elif not store.lower().endswith(".zarr"):   # a file inside the store (e.g. its .zgroup)
        store = os.path.dirname(store)
    names = ", ".join(p or "(root)" for p, _ in choice.candidates)
    return (f"{os.path.basename(store)} holds several image arrays ({names}): open one by its folder, "
            f"e.g. {os.path.join(store, *choice.default.split('/'))}")


class MainWindow(QMainWindow):
    layout_ready = Signal()        # a pixel guess of the layout has been applied (or dropped)

    def __init__(self, settings=None, cache=None, loader_workers=4):
        super().__init__()
        self.settings = settings if settings is not None else ps.Settings()
        self.cache = cache if cache is not None else FrameCache()
        self._wake = _Wake(self)
        self.loader = FrameLoader(self.cache, loader_workers, notify=self._wake.woke.emit, analyse=plane_stats)
        self.loader.on_changed = self._movie_changed
        # queued even when emitted on the UI thread: callbacks never run inside request()
        self._wake.woke.connect(self.loader.deliver, Qt.QueuedConnection)
        self._meta_wake = _Wake(self)
        self.meta = MetaReader(_read_metadata, self._meta_wake.woke.emit)
        self._meta_wake.woke.connect(self.meta.deliver, Qt.QueuedConnection)
        self._open_gen = 0            # counts opens: a newer one supersedes an open still waiting
        self._keep_gen = -1           # the open (generation) that keeps the movie shown if it names it
        self._ranges_gen = -1         # ... that keeps the display ranges of the image shown (Next/Previous Round)
        self._opening = None          # (generation, movie name, done) of an open waiting for its metadata
        self._ahead = {}              # movie key -> (frames, loader request) read ahead
        self._eager = []              # the movies read ahead eagerly (_plan_ahead: the user moves through them)
        self._step_open_at = 0.0      # when the movie of the last step (Next/Previous, a keyboard move) began to open
        self._z_since_open = False    # a step through z (channels, the display) was made since the movie shown opened
        self._lone_req = None         # the reads ahead of the movie a step more that way (_plan_ahead)
        self._near_req = None         # ... and the request of the planes beside z (_request_near): dropped by a press
        self._near_doc = None         # the Document whose planes one z step away were asked for (_request_near)
        self._near_at = None          # ... and its position then (z, t)
        self._near_timer = QTimer(self)     # ... asks for them NEAR_AFTER_S after a step's open
        self._near_timer.setSingleShot(True)
        self._near_timer.timeout.connect(self._request_near)
        self._ahead_hold = False      # an open is being completed: plan the reads ahead after it
        self._ready_doc = None        # the Document that has its first image and open-time Auto planes
        self._ready_at = 0.0          # ... since then (time.monotonic)
        self._ahead_timer = QTimer(self)     # plans the reads ahead again (started with its delay)
        self._ahead_timer.setSingleShot(True)
        self._ahead_timer.timeout.connect(self._plan_ahead)
        self._view_req = None         # the loader request for the planes of the current position
        self._stats_req = None        # ... for the B&C statistics of the plane shown
        self._auto_req = None         # ... for the open-time Auto planes of the channels not drawn
        self._prefetch_centre = None  # what the prefetch plan was made for (movie, layout, z, t)
        self._reopened = None         # (path key, time) of the last open after a change on disk
        self._guess = None            # the loader request for a pixel guess of the layout
        self._requests = set()        # other live loader requests (cancelled with the movie)
        self._guesses = OrderedDict() # movie key -> channels guessed from pixel values
        self.shown = None             # (movie key, c, z, t, frames) last drawn (tests)
        self.doc = None
        self.session_order = 0        # ImageJ keeps the last Order choice for the session
        self.unsigned16 = 0           # B&C 'Unsigned 16-bit range': for the session, as in ImageJ
        self.planes = {}              # channel -> plane drawn now ({} if it could not be read)
        self.cursor = None
        self.frame_error = None       # why the current position could not be drawn
        self._notes = []              # reader warnings and failed saves; kept until the next open
        self._open_failure = ""       # a movie that could not be opened from the Files dock
        self._guess_keep = None       # the view to keep if a pending pixel guess gives the same layout
        self._display_keep = None     # ... and the display (mode, channels drawn) if it gives as many channels
        self._startup_notes = list(self.settings.problems)   # settings unreadable, presets skipped
        self._pending = False         # a position change is waiting to be drawn
        self._last_move = 0.0         # when the position last changed (time.monotonic)
        self._step_calm = 0.0         # until when a step holds an experiment's listings back (_stepped)
        self._rapid = False           # positions are changing rapidly: draw the preview step

        self.canvas = ImageCanvas()
        self.canvas.cursor_pixel.connect(self._cursor_moved)
        self.canvas.activated.connect(self._image_activated)
        self.canvas.redraw.connect(self.render)
        self.dims = DimensionBar()
        self.dims.focus_fallback = self.canvas
        self.dims.position_changed.connect(self._position_changed)
        self.dims.released.connect(self._slider_released)
        self.canvas2 = ImageCanvas()  # a movie beside the one shown (Open Beside), hidden without one
        self.canvas2.cursor_pixel.connect(self._cursor_moved)
        self.canvas2.activated.connect(self._image_activated)
        self.canvas2.hide()
        for c in (self.canvas, self.canvas2):
            c.boxed.connect(self.box_contrast)
            c.menu.connect(self._image_menu)
        self.canvas.measured.connect(self.canvas2.set_measure)    # one measurement on both images
        self.canvas2.measured.connect(self.canvas.set_measure)
        main_label, beside_label = QLabel(), QLabel()
        for label in (main_label, beside_label):
            label.setAlignment(Qt.AlignCenter)
            label.setContentsMargins(0, 2, 0, 2)
            label.hide()
        self.images = QWidget()       # the image(s): what a snapshot shows
        grid = QGridLayout(self.images)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)
        grid.addWidget(main_label, 0, 0)
        grid.addWidget(beside_label, 0, 1)
        grid.addWidget(self.canvas, 1, 0)
        grid.addWidget(self.canvas2, 1, 1)
        grid.setColumnStretch(0, 1)       # (column 1: stretch 1 while a movie is beside, see ui_beside)
        grid.setRowStretch(1, 1)
        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.images, 1)
        lay.addWidget(self.dims)
        self.setCentralWidget(central)
        self.beside = Beside(self, self.canvas2, beside_label, main_label)

        self.channels = ChannelsPanel()
        self.channels.changed.connect(self._display_changed)
        self.channels_dock = QDockWidget("Channels", self)
        self.channels_dock.setObjectName("channels")
        self.channels_dock.setWidget(self.channels)
        self.channels_dock.setAttribute(Qt.WA_ShowWithoutActivating)    # floated: the image keeps the keys
        self.channels_dock.installEventFilter(self)
        self.channels_dock.visibilityChanged.connect(lambda shown: self.dims.update_hidden())
        self.addDockWidget(Qt.RightDockWidgetArea, self.channels_dock)     # above B&C
        self.dims.channels_elsewhere = self._channels_offered

        self.contrast = ContrastPanel()
        self.contrast.range_changed.connect(self.render)
        self.contrast.unsigned16_changed.connect(self._unsigned16_changed)
        self.contrast_dock = _Dock("B&C", self)
        self.contrast_dock.setObjectName("contrast")
        self.contrast_dock.setWidget(self.contrast)
        self.contrast_dock.visibilityChanged.connect(lambda shown: shown and self._request_panel_stats())
        self.addDockWidget(Qt.RightDockWidgetArea, self.contrast_dock)

        self.spot_layer = SpotLayer()  # a MERFISH experiment's transcripts over the image (ui_merfish)
        self.genes = GenesPanel(self.spot_layer)
        self.genes_dock = QDockWidget("Genes", self)
        self.genes_dock.setObjectName("genes")
        self.genes_dock.setWidget(self.genes)
        self.genes_dock.setAttribute(Qt.WA_ShowWithoutActivating)
        self.genes_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)   # (closed in View)
        self.addDockWidget(Qt.RightDockWidgetArea, self.genes_dock)
        self.splitDockWidget(self.channels_dock, self.genes_dock, Qt.Horizontal)   # a column of its own, right of
        self.splitDockWidget(self.channels_dock, self.contrast_dock, Qt.Vertical)  # Channels over B&C
        self.genes_dock.hide()         # shown with a MERFISH experiment once View > MERFISH Genes is on
        self.merfish = Merfish(self, self.canvas, self.genes_dock, self.genes, self.spot_layer)

        self.browser = FileBrowser(cache=ListingCache(load=False))     # (read once the window is drawn)
        self.browser.open_requested.connect(self._open_from_browser)
        self.browser.beside_requested.connect(self.open_beside)
        self.browser.round_open_requested.connect(self._open_round)
        self.browser.note_requested.connect(lambda text: text in self._notes or self.add_note([text]))   # (once)
        self.browser.movie_known = self.meta.known     # (a round step to a movie read ahead: no request)
        self.browser.shown_requested.connect(self._shown_from_browser)
        self.browser.root_changed.connect(self._browser_root_changed)
        self.browser.pending_changed.connect(self._plan_ahead)
        self.browser.tree_changed.connect(self._plan_ahead)
        self.browser.rounds_changed.connect(self._rounds_changed)
        self.browser.dropped.connect(self.show_dropped)
        self._drop_gen = 0            # counts drops on the Files dock: a newer one wins
        self.files_dock = QDockWidget("Files", self)
        self.files_dock.setObjectName("files")
        self.files_dock.setWidget(self.browser)
        self.files_dock.installEventFilter(self)   # (Ctrl+> there, floating too: see eventFilter)
        self.contrast_dock.installEventFilter(self)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.files_dock)
        self.resizeDocks([self.files_dock], [FILES_WIDTH], Qt.Horizontal)
        self._gate_shared = False     # shared with the user's other windows (one NAS connection): see _start
        jobs.gate.calm(START_QUIET_S)
        jobs.gate.calm_start(START_QUIET_S)
        self._started = False        # the work after the first paint is done (see _start)
        self._started_at = 0.0        # ... begun then (time.monotonic)
        self._closed = False
        self._startup = []            # callbacks run after it (when_started)
        self._first_paint = _FirstPaint(self)
        self.installEventFilter(self._first_paint)
        self._cache_wake = _Wake(self)          # the listing cache has been read (on its thread)
        self._cache_wake.woke.connect(self._cache_read, Qt.QueuedConnection)
        self._root_shown = False      # the root remembered from the last session is shown (or none)
        root = browse.norm_path(self.settings.browser_root)
        if root:                      # (its rows once the listing cache is read: _cache_read)
            self.browser.path_edit.setText(root)

        self.pixel_label = QLabel()
        self.layout_label = QLabel()  # how the layout was found (HAL settings, pixel values)
        self.note_label = QLabel()
        self.note_label.setStyleSheet("color: #b00000;")
        self.position_label = QLabel()
        self.statusBar().addWidget(self.pixel_label, 1)
        self.statusBar().addPermanentWidget(self.layout_label)
        self.statusBar().addPermanentWidget(self.note_label)
        self.statusBar().addPermanentWidget(self.position_label)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.flush)
        self._exact_timer = QTimer(self)     # rapid position changes stopped: draw exactly
        self._exact_timer.setSingleShot(True)
        self._exact_timer.setInterval(int(RAPID_S * 1000))
        self._exact_timer.timeout.connect(self._slider_released)
        self._retry_timer = QTimer(self)     # an open-time Auto plane is read again after a pause
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._retry_auto_planes)

        self._build_menus()
        self.setAcceptDrops(True)
        self.resize(1200, 850)
        self._update_title()
        self._show_notes()
        QTimer.singleShot(0, self, self._start_unless_shown)

    # ---- after the first paint -----------------------------------------------------------------
    def _start_unless_shown(self):
        """The event loop runs: a window not shown (tests, a window made hidden) starts now;
        one shown waits for its first paint (_FirstPaint), STARTUP_WAIT_MS at most (e.g. a
        window shown minimized is not painted)."""
        if self.isVisible():
            QTimer.singleShot(STARTUP_WAIT_MS, self, self._start)
        else:
            self._start()

    def _start(self):
        """What the window does not need to be drawn, done once it is (see __main__): read the
        listing cache on a thread (it grows with the folders listed), import on another what
        comes after the Files rows (preload_started), and on a third what opening a movie
        needs (preload_openers: numcodecs, ~0.5 s); once the cache is read, the Files dock shows
        the root remembered, then the rest follows (_cache_read)."""
        if self._started or self._closed:
            return
        self._started = True
        self._started_at = time.monotonic()
        self.removeEventFilter(self._first_paint)
        cache = self.browser.model.cache
        if cache is not None:         # (first: the Files rows wait for it)
            cache.load_soon(self._cache_wake.woke.emit)
        if not _preloading:
            _preloading.append(threading.Thread(target=preload_started, daemon=True, name="stackview-preload"))
            _preloading.append(threading.Thread(target=preload_openers, daemon=True, name="stackview-preload"))
            for t in _preloading:
                t.start()
        if cache is None:
            self._cache_read()

    def _cache_read(self):
        """The listing cache is read: the root remembered is shown, and once its rows are
        painted (STARTED_DELAY_MS) and preload_started is done, the gate is shared with the
        user's other StackView windows (a file in gate\\, a thread) and the callbacks of
        when_started run (the remote control)."""
        if self._closed:
            return
        self._show_root()
        QTimer.singleShot(STARTED_DELAY_MS, self, self._run_startup)

    def _show_root(self):
        """The Files dock shows the root remembered from the last session (its cached rows,
        the cache read now if it is not yet; listed in the background; one that cannot be
        listed: empty), unless it shows another folder already (the path bar). Once: when the
        cache is read, or before a movie opened meanwhile is shown in it (as at a start that
        showed the root at once: a movie below it is shown in it)."""
        if self._root_shown:
            return
        self._root_shown = True
        root = browse.norm_path(self.settings.browser_root)
        if root and self.browser.root is None:
            self.browser.restore_root(root)

    def _run_startup(self):
        if self._closed or self._startup is None:
            return
        if not _preloaded.is_set() and time.monotonic() - self._started_at < PRELOAD_WAIT_S:
            QTimer.singleShot(STARTED_DELAY_MS, self, self._run_startup)     # (its imports: not on this thread)
            return
        self._gate_shared = jobs.gate.share(os.path.dirname(self.settings.path))
        startup, self._startup = self._startup, None
        for fn in startup:
            fn()

    def started(self):
        """Whether the window has done what it does after its first paint (see _start)."""
        return self._startup is None

    def when_started(self, fn):
        """Run fn() once the window has done what it does after its first paint (see _start):
        now if it has."""
        if self._startup is None:
            fn()
        else:
            self._startup.append(fn)

    # ---- menus ---------------------------------------------------------------------------------
    def _action(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._action(m, "&Open...", self.open_dialog, "Ctrl+O")
        self._action(m, "Open &Folder (Zarr, MERFISH)...", self.open_folder_dialog, "Ctrl+Shift+O")
        # Ctrl+. and Ctrl+, (ImageJ's > and < keys): a focused slider moves on arrows and
        # PgUp/PgDn with any modifier, so those cannot step through the folder
        self._action(m, "&Next Stack in Folder", lambda: self._step_movie(+1, Qt.Key_Period), "Ctrl+.")
        self._action(m, "&Previous Stack in Folder", lambda: self._step_movie(-1, Qt.Key_Comma), "Ctrl+,")
        # the same FOV in the next / previous round: Ctrl+Shift+. and Ctrl+Shift+,, one sequence
        # each: Windows offers a press of them to the shortcuts both as Ctrl+Shift+. and as Ctrl+>
        # (the shifted key, US keyboard), and a press matching two sequences is ambiguous to Qt,
        # which then triggers neither; a press reported only as Ctrl+> or Ctrl+< (Shift or not)
        # goes to the widgets and is taken by keyPressEvent / eventFilter (_round_key)
        self._action(m, "Next Roun&d", lambda: self._step_round(+1, ROUND_KEYS[+1]), "Ctrl+Shift+.")
        self._action(m, "Previous Ro&und", lambda: self._step_round(-1, ROUND_KEYS[-1]), "Ctrl+Shift+,")
        self._action(m, "&Refresh Files", self.browser.refresh, "F5")
        m.addSeparator()
        self._action(m, "Open &Beside...", self.open_beside_dialog)
        self.close_beside_action = self._action(m, "Close B&eside", self.beside.close)
        m.addSeparator()
        self.close_action = self._action(m, "&Close", self.close_document, "Ctrl+W")
        m.addSeparator()
        self._action(m, "E&xit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Image")
        h = m.addMenu("&Hyperstacks")
        self.to_hs_action = self._action(h, "Stack to Hyperstack...", self.stack_to_hyperstack, "Ctrl+Shift+H")
        self.to_stack_action = self._action(h, "Hyperstack to Stack", self.hyperstack_to_stack)
        self.preset_menu = h.addMenu("Apply Preset")
        self.preset_menu.aboutToShow.connect(self._fill_preset_menu)
        a = m.addMenu("&Adjust")
        self._action(a, "&Brightness/Contrast...", self.show_contrast, "Ctrl+Shift+C")
        a = m.addMenu("&Color")
        self.channels_action = self._action(a, "&Channels Tool...", self.show_channels, "Ctrl+Shift+Z")
        a = m.addMenu("&Transform")       # (ImageJ's names; only the display turns, never the data)
        turns = [self._action(a, "Rotate 90 Degrees &Right", lambda: self.rotate_view(+1), "Ctrl+R"),
                 self._action(a, "Rotate 90 Degrees &Left", lambda: self.rotate_view(-1), "Ctrl+L")]
        self.browser.path_edit.installEventFilter(self)     # (its Redo key: see eventFilter)

        m = mb.addMenu("&View")
        fit = self._action(m, "&Fit to Window", self.fit_to_window, "Ctrl+0")
        m.addSeparator()
        self.measure_action = self._action(m, "&Measure Tool (or Right Drag)", self.set_measure_mode, "Ctrl+M")
        self.measure_action.setCheckable(True)
        clear = self._action(m, "C&lear Measurement (Esc)", self.clear_measure)
        self.image_actions = [self.measure_action, clear, None, fit, *turns]    # the image's right-click menu
        m.addSeparator()
        m.addAction(self.files_dock.toggleViewAction())
        m.addAction(self.channels_dock.toggleViewAction())
        self.genes_action = self._action(m, "MERFISH &Genes (transcripts)", self.merfish.set_enabled, "Ctrl+G")
        self.genes_action.setCheckable(True)
        self.genes_action.setToolTip("Read and draw the decoded transcripts of a MERlin output, with the Genes dock")
        self.merfish.action = self.genes_action
        self._update_actions()

    def _step_movie(self, delta, key):
        """Next/Previous Movie in Folder. From the shortcut (Ctrl is down) the movie opens once
        its key is released: holding it steps on without opening the movies passed."""
        self.browser.step_movie(delta, key if QApplication.keyboardModifiers() & Qt.ControlModifier else None)

    def _step_round(self, delta, keys):
        """Next/Previous Round: the same FOV (file name) in the next / previous round of the
        experiment (FileBrowser.step_round), the display kept as by Next Movie (the contrast
        too: ROUND_KEEPS_CONTRAST); from the shortcut, it opens once its key is released."""
        self.browser.step_round(delta, keys if QApplication.keyboardModifiers() & Qt.ControlModifier else None)

    @staticmethod
    def _round_key(event):
        """+1 / -1 for a press of Ctrl+> / Ctrl+< (with Shift or not; no Alt) that no shortcut
        took (Next/Previous Round as some keyboards report it: see _build_menus), else 0."""
        if event.type() != QEvent.KeyPress:
            return 0
        mods = event.modifiers()
        if not mods & Qt.ControlModifier or mods & (Qt.AltModifier | Qt.MetaModifier):
            return 0
        return {int(Qt.Key_Greater): +1, int(Qt.Key_Less): -1}.get(int(event.key()), 0)

    def keyPressEvent(self, event):
        """A key no widget of the window took comes here (the image, the sliders, the Files
        dock, its path bar ignore Ctrl+> and Ctrl+<)."""
        delta = self._round_key(event)
        if delta:
            event.accept()
            self.browser.step_round(delta, ROUND_KEYS[delta])
            return
        super().keyPressEvent(event)

    def _fill_preset_menu(self):
        self.settings.reload()        # pick up presets saved by another StackView window
        self.preset_menu.clear()
        names = ([ps.LAST_USED] if self.settings.last_used else []) + sorted(self.settings.presets)
        for name in names:
            act = self.preset_menu.addAction(name)
            act.setEnabled(self.doc is not None)
            act.triggered.connect(lambda checked=False, n=name: self.apply_preset(n))
        if not names:
            self.preset_menu.addAction("(no presets saved)").setEnabled(False)

    def _update_actions(self):
        have = self.doc is not None
        for a in (self.close_action, self.to_hs_action):
            a.setEnabled(have)
        self.to_stack_action.setEnabled(have and (self.doc.hyperstack or self.doc.composite))
        self.close_beside_action.setEnabled(self.beside.shown)

    def set_measure_mode(self, on):
        """View > Measure Tool: a plain drag in the image measures instead of drawing a box
        (a right drag or Shift+drag always measures)."""
        self.measure_action.setChecked(bool(on))
        for c in (self.canvas, self.canvas2):
            c.set_measure_mode(on)

    def clear_measure(self):
        self.canvas.clear_measure()

    def _image_menu(self, at):
        """A right click in an image: the measure tool, fit and rotate (a right drag measures)."""
        self._menu = menu = QMenu(self)
        for a in self.image_actions:
            menu.addAction(a) if a is not None else menu.addSeparator()
        menu.popup(at)

    def box_contrast(self, box):
        """A box was drawn in an image (a drag; the canvas zoomed to it): each channel
        drawn gets the display range of ImageJ's first Auto click on its pixels in the box."""
        d = self.doc
        if d is None:
            return
        x0, y0, x1, y1 = box
        for i in d.shown_channels():
            try:
                part = d.plane(c=i)[y0:y1, x0:x1]
            except FrameReadError:
                continue
            if part.size:
                st = plane_stats(part)
                lo, hi = auto_adjust(st, 0)[1] or (st.min, st.max)
                if hi > lo:           # (a flat box says nothing; and (0, 0) would mean Reset)
                    d.set_display_range(lo, hi, c=i)
        self.contrast.setup(same_plane=True)
        self.render()

    def rotate_view(self, quarters):
        """Turn the images shown (and the image beside) clockwise by quarter turns, for the
        rest of the session; the cursor, measurements and status keep the image's pixels."""
        turn = self.canvas.rotation + quarters
        self.canvas2.set_rotation(turn)
        self.canvas.set_rotation(turn)
        self._update_status()

    def fit_to_window(self):
        self.canvas.fit()
        self._image_activated()

    def _image_activated(self):
        """The user worked in the image (click, pan, wheel zoom, fit). ImageJ's B&C runs
        setupNewImage when it is activated again from the image window, so the next Auto
        starts its sequence over (also on the planes of the open-time Auto); the plane is
        the same, so nothing is read (nor does it count as the user's activity for jobs.gate:
        nothing in it needs the share)."""
        if self.doc is not None and not self._pending and self._view_req is None:
            self.doc.auto_seeds.clear()
            self.contrast.setup(same_plane=True)

    def show_contrast(self):
        self.contrast_dock.show()
        self.contrast_dock.raise_()

    def show_channels(self):
        self.channels_dock.show()
        self.channels_dock.raise_()
        self.dims.update_hidden()     # (no visibility signal before the window is shown)

    def _channels_offered(self, doc):
        """The Channels tool offers doc's channels (several, each with its box: at most 8)
        while it is open, docked or floating: then the c slider is hidden."""
        return doc.composite and doc.nc <= MAX_BOXES and not self.channels_dock.isHidden()

    # ---- opening -------------------------------------------------------------------------------
    def show_error(self, title, message):
        QMessageBox.critical(self, title, message)

    def open_dialog(self):
        path = self._pick_movie("Open image stack")
        if path:
            self.open_path(path)

    def open_folder_dialog(self):
        path = QFileDialog.getExistingDirectory(self, "Open a .zarr folder or a MERlin output folder",
                                                self._start_dir())
        if path:
            self.open_path(path)

    def open_beside_dialog(self):
        path = self._pick_movie("Open image stack beside")
        if path:
            self.open_beside(path)

    def _pick_movie(self, title):
        """The path picked in an _OpenDialog, None if cancelled."""
        dlg = _OpenDialog(self, title, self._start_dir())
        return dlg.path if dlg.exec() == QDialog.Accepted else None

    def open_beside(self, path, done=None, ask_array=True):
        """Show the movie at `path` beside the movie shown, at its position and with its
        display (ui_beside); done(result) as for Beside.open."""
        self.beside.open(path, done, ask_array)
        self._update_actions()

    def beside_changed(self):
        """A movie beside was opened or closed: the prefetch of the movie shown gets half the
        frame cache's share while one is (prefetch_share); the actions and status follow."""
        self._prefetch_centre = None
        if self.doc is not None:
            self._plan_prefetch()
        self._update_actions()
        self._update_status()

    def beside_drawn(self):
        self._update_status()

    def prefetch_share(self):
        """The share of the frame cache each movie on screen prefetches at most."""
        return PREFETCH_SHARE / (2 if self.beside.doc is not None else 1)

    def _start_dir(self):
        """The open movie's folder, else the last folder used (also from earlier sessions);
        never a folder inside a zarr store: the folder holding the store instead."""
        if self.doc is not None and getattr(self.doc.movie, "path", None):
            folder = os.path.dirname(self.doc.movie.path)
        else:
            folder = self.settings.last_dir or os.path.expanduser("~")
        root = find_store_root(folder)
        return os.path.dirname(root) if root is not None else folder

    def choose_array(self, candidates, default):
        labels = [f"{p or '(root)'}   {tuple(a.shape)} {a.dtype}" for p, a in candidates]
        paths = [p for p, _ in candidates]
        item, ok = QInputDialog.getItem(self, "Choose array", "This store has several image arrays:",
                                        labels, paths.index(default), False)
        return paths[labels.index(item)] if ok else None

    def open_path(self, path, array_path=None, from_browser=False, done=None, ask_array=True, keep_shown=False,
                  keep_ranges=False):
        """Open a movie. Its metadata (reader, HAL settings file) are read on a background
        thread, or were read ahead. When they come within OPEN_WAIT_S (a local disk, a movie
        read ahead), the movie is open when this returns True; False: it could not be opened
        (reported as before: a dialog, or from_browser a note in the status bar, as the user
        is clicking through a folder) or the choice of array was cancelled. None: they are
        still coming (a slow share): the movie shown stays (the status bar says "opening...")
        and the movie opens when they come, unless a newer open came first. done(result) runs
        when the open is over: True, False, or None when a newer open (or Close) came first.
        ask_array False: a store with several movie arrays fails (saying which) instead of
        asking which one (the remote control: nobody may be at the window). keep_shown: a
        path that names the movie shown (unchanged on disk), e.g. its .inf or a file inside its
        store, does not open it again: it stays as it is (B&C ranges included), done(True).
        keep_ranges: the movie opens with the display ranges of the image shown when it opens
        (Next/Previous Round), if it has as many channels (see _prepare)."""
        jobs.gate.user_active()
        if not from_browser:          # the user's pick wins over a move in the Files still to open
            self.browser.cancel_pending_open()
        self._supersede()
        gen = self._open_gen
        self._keep_gen = gen if keep_shown else -1
        self._ranges_gen = gen if keep_ranges else -1
        self.loader.prefetch(None)    # the old movie's reads must not delay this one's metadata,
        self._step_opens(path)        # nor those read ahead (planned again once this one is ready),
        self._cancel_ahead(keep_eager=True)     # except the movie after it when a step opens it
        self.meta.ahead(self._eager)
        return self._open_meta(gen, path, array_path, from_browser, done, ask_array)

    def _supersede(self):
        """A newer open (or Close) drops the open still waiting for its metadata."""
        self._open_gen += 1
        opening, self._opening = self._opening, None
        if opening is not None:
            self._update_status()
            if opening[2] is not None:
                opening[2](None)

    def _open_meta(self, gen, path, array_path, from_browser, done, ask_array):
        meta = self.meta.get(path, array_path)
        if (not meta.done and not meta.event.wait(OPEN_WAIT_S)
                and self.meta.when_done(meta, lambda m: self._meta_arrived(gen, m, from_browser, done, ask_array))):
            self._opening = (gen, os.path.basename(path.rstrip("\\/")), done)
            self._update_status()
            return None
        return self._open_with(gen, meta, from_browser, done, ask_array)

    def _meta_arrived(self, gen, meta, from_browser, done, ask_array):
        if gen != self._open_gen:     # a newer open came (and told done)
            return
        if QApplication.activeModalWidget() is not None:  # a dialog acts on the movie shown: once it is closed
            QTimer.singleShot(MODAL_RETRY_MS, self,
                              lambda: self._meta_arrived(gen, meta, from_browser, done, ask_array))
            return
        self._opening = None
        self._update_status()
        self._open_with(gen, meta, from_browser, done, ask_array)

    def _ranges_shown(self):
        """(channel count, {channel: (lo, hi)}) of the image on screen, the ranges set (not
        those still waiting for their open-time Auto), which a movie opened by Next/Previous
        Round keeps; None without a movie, or with a fixed 16-bit range (it applies anyway)."""
        d = self.doc
        if d is None or d.uses_fixed_range:
            return None
        return len(d.channels), {i: (ch.lo, ch.hi) for i, ch in enumerate(d.channels) if i not in d.pending_ranges}

    def _prepare(self, movie, settings, ranges=None):
        """The Document `movie` opens with now, nothing read: its layout (HAL settings, a
        guess made before, or a pixel guess still to make), the view and display kept from
        the image shown, the open-time Auto pending (ranges, _ranges_shown(): those kept
        instead, for as many channels; a layout still to guess has its Auto). Returns (doc,
        lay, why, guess, keep, shown, display); raises when the movie cannot be shown (no
        frames)."""
        doc = Document(movie, self.unsigned16, reader=None)       # the loader reads its planes
        lay, why = layout.layout_from_settings(settings, movie.n_frames)
        guess = False
        own = getattr(movie, "layout", None)      # (a MERlin mosaic, an ImageJ hyperstack: the file tells)
        if lay is None and own is not None:
            lay = own
        if lay is None and not hasattr(movie, "merfish") and layout.can_guess(movie.n_frames):
            c = self._guesses.get(movie_key(movie))
            if c is None:
                guess = True
            else:                     # guessed before: the same file
                lay = layout.layout_from_pixels(c, movie.n_frames, settings)
        if lay is not None:
            doc.apply_layout(lay)
        else:                         # plain stack (until a guess says otherwise)
            doc.set_position(0, doc.nz // 2, 0)
        shown, display = self._view_shown(), self._display_shown()
        if display is not None and not guess:     # as many channels: the same mode and channels drawn
            doc.set_display(display)
        keep = shown is not None and not guess and self._layout_key(doc) == shown[0]
        if keep:                      # same frame size and layout: same c, z, t, zoom and pan
            doc.set_position(*shown[1])
        names = doc.channel_names() if doc.composite else None
        only = DEFAULT_CHANNEL if DEFAULT_CHANNEL is not None else self.settings.other.get("default_channel") or ""
        only = [str(n).strip() for n in (only.split(",") if isinstance(only, str) else only)]
        only = next((n for n in only if n in (names or ())), None)
        if only is not None:          # every image stack opens with only that channel drawn
            doc.set_active_channels([names.index(only)])
        doc.start_auto_ranges()
        if ranges is not None and not guess and not doc.uses_fixed_range and ranges[0] == len(doc.channels):
            for i, (lo, hi) in ranges[1].items():     # (Next/Previous Round: the contrast kept)
                doc.channels[i].lo, doc.channels[i].hi = lo, hi
                doc.pending_ranges.pop(i, None)
        return doc, lay, why, guess, keep, shown, display

    def _open_with(self, gen, meta, from_browser, done, ask_array):
        """The metadata of an open are at hand: open the movie (or report why not)."""
        path = meta.path

        def finish(result):
            if done is not None:
                done(result)
            return result

        def fail(message):
            self._resume_prefetch()
            if from_browser:          # the movie shown (if any) keeps its notes
                self._open_failure = message.replace("\n", " ")
                self._show_notes()
            else:
                self.show_error("Open", message)
            return finish(False)
        if isinstance(meta.error, NeedsChoice) and not ask_array:
            return fail(_several_arrays(path, meta.error))
        if isinstance(meta.error, NeedsChoice):   # several movie arrays: the user picks one
            array_path = self.choose_array(meta.error.candidates, meta.error.default)
            if gen != self._open_gen:             # another open came while the dialog was open
                return finish(None)
            if array_path is None:
                self._resume_prefetch()
                return finish(False)
            return self._open_meta(gen, path, array_path, from_browser, done, ask_array)
        if isinstance(meta.error, OpenCancelled):
            self._resume_prefetch()
            return finish(False)
        if meta.error is not None:    # any reader failure must leave the app usable
            return fail(f"Could not open {os.path.basename(path)}:\n{meta.error}")
        movie, settings = self.meta.take(meta)
        movie_path = getattr(movie, "path", None)
        if movie_path:                # (its share answers: the Files dock lists ahead there again)
            self.browser.share_answers(movie_path)
        if gen == self._keep_gen and self.doc is not None and movie_key(movie) == movie_key(self.doc.movie):
            movie.close()             # the movie shown, by another of its names: it stays
            self._resume_prefetch()
            return finish(True)
        try:
            ranges = self._ranges_shown() if gen == self._ranges_gen else None
            doc, lay, why, guess, keep, shown, display = self._prepare(movie, settings, ranges)
        except Exception as e:
            movie.close()
            return fail(str(e))
        same_size = shown is not None and shown[0][0] == (movie.width, movie.height)
        self._guess_keep = shown if guess and same_size else None   # kept if the guess gives its layout
        self._display_keep = display if guess else None

        self._close_movie()
        self._cancel_ahead(keep_eager=True)     # the planes read ahead give way to this movie's (but those
        #                                         of the movie a step further, see _step_opens) ...
        self.loader.hold_ahead()      # ... and to the first step through it (its planes may all be in memory)
        self.doc = doc
        self.merfish.movie_opened(movie)
        self._z_since_open = False
        self._near_timer.stop()
        if not keep and self._guess_keep is None:     # the new image is fitted to the window
            self.canvas.clear(f"Loading {movie.name}...")
        else:                         # same frame size and view: the same pixel is under the mouse
            self.canvas.report_cursor()
        self._notes = list(movie.warnings)
        self._open_failure = ""
        if settings is not None and settings.error:
            self._notes.append(f"HAL settings {os.path.basename(settings.path)} could not be read: "
                               f"{settings.error}.")
        if lay is not None and lay.note:
            self._notes.append(lay.note)
        if guess:
            self._set_layout_label("Detecting channels...")
        elif lay is not None:
            self._show_layout(lay, settings, why)
        else:
            self._set_layout_label("")
        self._ahead_hold = True       # ... read ahead again once they are asked for
        try:
            experiment = getattr(movie, "merfish", None)
            if experiment is not None:            # a MERlin output: the Files dock shows the folder it is in
                self._show_root()
                self.browser.show_folder(experiment.root)
            elif movie_path:          # (its folder listed once it is ready)
                self._show_root()     # (a movie opened before the listing cache was read: in the root)
                self.browser.show_movie(movie_path, hold=True)
            self._remember_folders(os.path.dirname((experiment.root if experiment is not None else movie_path) or ""))
            self._layout_changed()
            if guess:
                self._start_guess(settings, why)
        finally:
            self._ahead_hold = False
        self._plan_ahead()
        return finish(True)

    # ---- reading ahead -------------------------------------------------------------------------
    def _plan_ahead(self):
        """Read ahead the movies most likely opened next: the one selected by keyboard (it
        opens after the pause) and the one after it that way (for a Next/Previous Round: the
        same FOV a round further), the next FOV of the movie shown, the same FOV in the next
        round (as the Files dock lists the rounds of its experiment:
        FileBrowser.round_neighbours), the previous FOV, the same FOV in the previous round,
        then the one before the selected one; their metadata, then the planes they need first
        (see _ahead_frames), at the loader's lowest priority (AHEAD), in this order, one movie
        after the other. For a movie shown that a step opened (Next/Previous Round or Movie, a
        key in the Files dock), the movie a step more that way would open comes first (the user
        goes on as they went), and the others only once it has been shown AHEAD_OTHERS_S
        (pressed on sooner, they would hold up the next one; the other key's movie, read from
        the step on, would slow the prefetch of the movie shown, and so the first steps through
        it). The movie selected and the one after it are read eagerly (see loader: not held
        back by the quiet time after the user's reads), and the second goes on being read while
        the first opens (_step_opens), so that pressing on (every ~0.7 s) the next one is read
        between two presses; after a single step too, the movie a step more that way is read
        eagerly, until a step through z (the press after it may come ~0.7 s later, as quick as
        before the round neighbours), and the planes one z step away once it is
        (_request_near). While the movie shown is not all in memory, a new position moves the
        planes of AHEAD_MOVED movies only (the movie a step more that way, the next and previous
        FOV, the same FOV a round further the way of the last step), first, the others' once it
        is (its prefetch first). The FOVs beside a movie whose round the Files dock does not
        list yet go by name (FileBrowser.neighbours). Movies no longer among them (another
        movie shown, another root) are no longer read.
        Nothing else is read ahead while a movie opens (until it is ready, see _check_ready)."""
        self._ahead_timer.stop()
        near = self._near_req
        if near is not None and not near.done and self.browser.pending_path is not None:
            self.loader.cancel(near)      # (a press is to open another movie: the planes beside z give way to it)
            self._requests.discard(near)
            self._near_req = None
        if self._ahead_hold or self._opening is not None or (self.doc is not None and self._ready_doc is not self.doc):
            return
        b = self.browser
        shown = b.shown_path if self.doc is not None else None
        sel = b.pending_path
        before, after = b.neighbours(sel)
        if sel and b.pending_step < 0:    # (Previous: the next press selects the one before)
            before, after = after, before
        rounds = []                       # (opened by Next/Previous Round: with the contrast kept)
        if sel and b.pending_round:       # (round after round: the next press goes a round further)
            after = b.round_neighbours(sel)[b.pending_round > 0]
            rounds += [sel, after]
        order = [sel, after] if sel else []
        eager = {browse.path_key(p) for p in order if p}     # (the user moves through them: see loader)
        moved = set(eager)                # (the movie shown not all in memory: only these follow a new position)
        later = 0.0                       # the others beside the movie shown are read ahead in this long
        lone = None                       # the movie a step more that way: read eagerly from the open on
        if shown:
            prev_fov, next_fov = b.neighbours(shown)
            prev_round, next_round = b.round_neighbours(shown)
            beside = [next_fov, next_round, prev_fov, prev_round]
            way, step, first = b.round_step(shown), b.movie_step(shown), None
            if way:                       # (opened by Next/Previous Round: a round further that way first)
                first = next_round if way > 0 else prev_round
            elif step:                    # (... by Next/Previous Movie: the FOV further that way)
                first = next_fov if step > 0 else prev_fov
            moving = list(dict.fromkeys(p for p in (first, next_fov, prev_fov, prev_round if way < 0 else next_round)
                                        if p))
            moved |= {browse.path_key(p) for p in moving[:AHEAD_MOVED]}
            if self._z_since_open and self.doc is not None and self.loader.prefetching(self.doc.movie):
                beside = moving + beside  # (a new position: those first, and the next and previous FOV before a round)
            if first:
                beside = [first] + beside
                later = self._ready_at + AHEAD_OTHERS_S - time.monotonic()
                if later > 0:             # (pressing on: that one only, for now)
                    beside = [first]
                if not self._z_since_open:
                    lone = browse.path_key(first)
            order += beside
            rounds += [next_round, prev_round]
        if later <= 0:
            order.append(before)
        rounds = {browse.path_key(p) for p in rounds if p} if ROUND_KEEPS_CONTRAST else set()
        keys, paths = {browse.path_key(shown)} if shown else set(), []
        for p in order:
            if p and browse.path_key(p) not in keys:
                keys.add(browse.path_key(p))
                paths.append(p)
        paths = paths[:AHEAD_MOVIES]
        metas = self.meta.ahead(paths)    # (their metadata read in this order)
        budget = AHEAD_SHARE * self.cache.budget
        if self.doc is None or not self.loader.prefetching(self.doc.movie):
            moved = None                  # (the movie shown in memory: every one follows the position)
        keep, ranks, eager_kept, stayed, lone_req = {}, {}, [], False, None
        for rank, m in enumerate(metas):
            if self.meta.when_done(m, self._ahead_arrived) or m.movie is None or getattr(m.movie, "stale", False):
                continue
            plan = self._ahead_frames(m.movie, m.settings, browse.path_key(m.path) in rounds)
            key = movie_key(m.movie)
            size = len(plan[0]) * m.movie.width * m.movie.height * m.movie.dtype.itemsize if plan else 0
            if plan is None or key in keep or size > budget:
                continue
            budget -= size
            fast = browse.path_key(m.path) in eager or browse.path_key(m.path) == lone
            old = self._ahead.pop(key, None)
            if old is not None and old[1].movie is m.movie and (old[0] == plan[0] or (
                    moved is not None and browse.path_key(m.path) not in moved)):
                stayed |= old[0] != plan[0]       # (its planes at the position before, for now)
                keep[key] = old
                ranks[old[1]] = rank
                if fast:
                    eager_kept.append(old[1])
            else:
                self.loader.cancel(old and old[1])
                keep[key] = (plan[0], self.loader.request(m.movie, plan[0], self._ahead_done, AHEAD, stats=plan[1],
                                                          rank=rank, eager=fast))
            if browse.path_key(m.path) == lone:
                lone_req = keep[key][1]
        self.loader.rank_ahead(ranks, eager_kept)     # (those kept go in this plan's order: the next FOV first,
        for _, req in self._ahead.values():           # not those planned before it; one movie after the other)
            self.loader.cancel(req)
        self._ahead = keep
        self._eager = [p for p in paths if browse.path_key(p) in eager]
        if later > 0:                     # (the others beside it then)
            self._ahead_timer.start(int(later * 1000) + 1)
        elif stayed:                      # (theirs follow the position once the movie shown is in memory)
            self._ahead_timer.start(AHEAD_POLL_MS)
        self._lone_req = lone_req
        if lone_req is not None and not lone_req.done:     # (the planes beside z once it is read: _ahead_done;
            if self._near_doc is not self.doc and not self._near_timer.isActive():     # or NEAR_AFTER_S after the open)
                self._near_timer.start(max(0, int((self._step_open_at + NEAR_AFTER_S - time.monotonic()) * 1000)))
        elif lone_req is not None:
            self._request_near()

    def _near_frames(self, d):
        """The planes one z step from the position of `d` (z + 1, z - 1; the channels drawn)."""
        return list(dict.fromkeys(d.file_frame(c=k, z=z) for z in (d.z + 1, d.z - 1) if 0 <= z < d.nz
                                  for k in d.shown_channels()))

    def _request_near(self):
        """After a step's open (Next/Previous, a key in the Files dock), once the movie a step
        more that way is read ahead (or NEAR_AFTER_S after the open, no press since): the planes
        one z step from the position of the movie shown not in memory yet are read, once per
        movie, as planes the user waits for, before the other reads ahead, so that the first
        steps through z find them. Not while a press is to open another movie, nor once the
        user stepped through z (channels, the display) since the open: those planes are no
        longer beside the position (a jump of +3 would wait for them); a press made meanwhile
        drops the reads not begun (the other key's movie, not read ahead yet, comes first), and
        so does a step further than one z from that position (_stepped). (After any open,
        jobs.gate counts them as the user's until they are read: _check_ready.)"""
        d = self.doc
        if (d is None or self._near_doc is d or self._ready_doc is not d or self._opening is not None
                or self.browser.pending_path is not None or self._z_since_open):
            return
        self._near_timer.stop()
        self._near_doc, self._near_at = d, (d.z, d.t)
        key = movie_key(d.movie)
        frames = [f for f in self._near_frames(d) if (key, f) not in self.cache]
        if frames:
            self._near_req = self.loader.request(d.movie, frames, self._near_arrived, OPEN, stats=())
            self._requests.add(self._near_req)

    def _near_arrived(self, req):
        self._requests.discard(req)
        req.results = {}              # (the frame cache keeps them)

    def _ahead_arrived(self, meta):
        if meta.error is None and meta.movie is not None:
            self.browser.share_answers(meta.path)   # (the share answers: the Files dock lists ahead there again)
        self._ahead_timer.start(0)    # several may come at once: plan once

    def _rounds_changed(self):
        """The rows of the rounds beside the movie shown changed (listed, e.g. by the load of its
        experiment): the same FOV a round further may be the one to read ahead (planned once,
        unless the plan waits for the position to stay: _plan_prefetch)."""
        if self.doc is not None and not self._ahead_timer.isActive():
            self._ahead_timer.start(0)

    def _check_ready(self):
        """The movie shown is ready once its first image is drawn and its open-time Auto
        planes (and a pixel guess's frames) are read: then the Files dock lists its folder
        (the cached listing shows meanwhile) and the movies likely opened next are read
        ahead, and its planes one z step away count as the user's for jobs.gate until they
        are read (loader.near: the first steps through z then meet no experiment's listing).
        Before, a cold listing or those reads would hold up its own on the share."""
        d = self.doc
        if (d is None or self._ready_doc is d or self._view_req is not None or self._auto_req is not None
                or self._guess is not None or self.shown is None or self.shown[0] != movie_key(d.movie)):
            return
        self._ready_doc = d
        self._ready_at = time.monotonic()
        self.loader.near(d.movie, self._near_frames(d))     # (no experiment's listing before they are read)
        self.browser.release_held()
        self._plan_ahead()

    def _cancel_ahead(self, keep_eager=False):
        """The reads ahead stop; keep_eager: those of the eager movies left (_eager, see
        _step_opens) go on."""
        go_on = {browse.path_key(p) for p in self._eager} if keep_eager else set()
        if not keep_eager:
            self._eager = []
        kept = {}
        for key, (frames, req) in self._ahead.items():
            if req.eager and browse.path_key(getattr(req.movie, "path", None) or "") in go_on:
                kept[key] = (frames, req)
            else:
                self.loader.cancel(req)
        self._ahead = kept

    def _step_opens(self, path):
        """An open begins: when it is that of the movie a step selected (Next/Previous, a
        keyboard move: its pause over), the movie after it stays among the reads ahead (_eager:
        read on during the open and kept by the next plan, see _plan_ahead), eagerly: as soon
        as this one's planes are read, not after the quiet time after them (the next press may
        come ~0.7 s later, pressing on or after a single step, as with the StackView before; a
        step through z takes that back: loader.calm_ahead), else none is."""
        b, key, now = self.browser, browse.path_key(path or ""), time.monotonic()
        step = bool(path) and bool(b.movie_step(path) or b.round_step(path))
        self._step_open_at = now if step else 0.0
        if any(browse.path_key(p) == key for p in self._eager):
            self._eager = [p for p in self._eager if browse.path_key(p) != key]
        else:
            self._eager = []

    def _ahead_frames(self, movie, settings, keep_ranges=False):
        """(frames, frames wanting statistics) that `movie` needs first if it opens now: the
        planes drawn where it would open (_prepare: the view and display kept) and those of
        its open-time Auto (the middle z of every channel; keep_ranges: none for the channels
        whose range a Next/Previous Round keeps); for a layout still to guess from pixel
        values, the frames the guess samples (they hold those planes). None if it cannot be
        shown."""
        try:
            doc, _, _, guess = self._prepare(movie, settings, self._ranges_shown() if keep_ranges else None)[:4]
        except Exception:
            return None
        frames = doc.needed_frames()
        if guess:
            return list(layout.sample_frames(movie.n_frames)), frames
        return frames, frames

    def _ahead_done(self, req):
        """Planes read ahead (now in the frame cache). A layout still to guess from pixel
        values is guessed from them, as the open would: the movie then opens with it. The movie
        a step more that way read (first): the planes beside z of the movie shown next."""
        if req is self._lone_req:
            self._request_near()
        key = req.mkey
        if (key not in self._guesses and self._ahead.get(key, (None, None))[1] is req and not req.errors
                and list(req.frames) == list(layout.sample_frames(req.movie.n_frames))):
            rows = self._guess_rows(req)
            c, _ = layout.infer_channels(rows)
            if c is not None and all(r is not None for r in rows):   # as the open would keep it
                self._remember_guess(key, c)
                self._ahead_timer.start(0)          # its first planes are those of that layout now
        req.results = {}              # the frame cache keeps them

    def _resume_prefetch(self):
        """The movie shown stays (another one could not be opened): prefetch it again, and
        read ahead again."""
        self._prefetch_centre = None
        if self.doc is not None:
            self._plan_prefetch()
        self._plan_ahead()

    @staticmethod
    def _layout_key(d):
        """What two movies must share for the second to open at the first's c, z, t, zoom and pan."""
        m = d.movie
        return (m.width, m.height), d.hyperstack, d.nc, d.nz, d.nt, d.frame_map.tobytes()

    def _view_shown(self):
        """(layout key, (c, z, t), zoom, pan offset) of the view on screen, which the next
        movie keeps if it has the same frame size and layout; None without a movie. While the
        movie shown waits for a pixel guess of its layout, the view it holds for that guess
        (the previous movie's) is the one that counts, not its plain-stack placeholder."""
        if self._guess is not None and self._guess_keep is not None:
            return self._guess_keep
        d, cv = self.doc, self.canvas
        if d is None:
            return None
        return self._layout_key(d), (d.c, d.z, d.t), cv.zoom, QPointF(cv.offset)

    def _display_shown(self):
        """Document.display_state() of the image on screen (several channels), which the next
        movie with as many channels keeps (for this session only); like _view_shown, the one
        held for a pending pixel guess counts."""
        if self._guess is not None and self._display_keep is not None:
            return self._display_keep
        d = self.doc
        return d.display_state() if d is not None and d.composite else None

    def _remember_folders(self, folder):
        """The last folder a movie was opened from and the folder the Files dock shows."""
        s = self.settings
        last = folder or s.last_dir
        root = self.browser.root or s.browser_root
        if (last, root) != (s.last_dir, s.browser_root) and not s.set_folders(last, root):
            self._notes += s.problems[-1:]

    def _open_from_browser(self, path):
        self.open_path(path, from_browser=True)

    def _open_round(self, path, note):
        """Next/Previous Round from the Files dock: opened as from the dock, keeping the
        contrast (ROUND_KEEPS_CONTRAST); the rounds skipped on the way are noted once it is open
        (an open clears the notes of the movie before)."""
        def done(ok):
            # (no longer the current movie of the next step; unless it failed: the next goes past it)
            self.browser.round_open_over(path, failed=ok is False)
            if note and ok is not None:
                self.add_note([note])
        self.open_path(path, from_browser=True, done=done, keep_ranges=ROUND_KEEPS_CONTRAST)

    def _shown_from_browser(self):
        """The user picked the movie shown again (e.g. clicked back on it while another one
        was opening): it stays, and the open still waiting for its metadata is dropped."""
        if self._opening is not None:
            self._supersede()
            self._resume_prefetch()

    def _movie_changed(self, movie):
        """The movie's file changed on disk (HAL recorded to the same name again; the loader
        has dropped its cached frames): open it again, keeping the view, so that no frame of
        the old recording is shown with the new ones. A file that keeps changing (still being
        written) is instead read anew at every step."""
        d = self.doc
        if d is None or movie is not d.movie:
            return
        path, now = getattr(movie, "path", None), time.monotonic()
        last = self._reopened
        if path and (last is None or last[0] != browse.path_key(path) or now - last[1] >= REOPEN_GAP):
            self._reopened = (browse.path_key(path), now)

            def reopened(ok):
                if ok:
                    self.add_note([f"{movie.name} changed on disk: opened again."])
                elif ok is False and self.doc is d:
                    self._keeps_changing(d)
            self.meta.forget(path)    # its metadata are new too
            self.open_path(path, getattr(movie, "array_path", None), from_browser=True, done=reopened)
            return
        self._keeps_changing(d)

    def _keeps_changing(self, d):
        d.forget()
        self._prefetch_centre = None
        self.add_note([f"{d.movie.name} keeps changing on disk: its frames are read again at every step."])
        self.show_current()

    def _browser_root_changed(self, folder):
        if folder != self.settings.browser_root and not self.settings.set_browser_root(folder):
            self.add_note(self.settings.problems[-1:])

    def _close_movie(self):
        for req in [self._view_req, self._stats_req, self._auto_req, *self._requests]:
            self.loader.cancel(req)
        self._view_req = self._stats_req = self._auto_req = self._guess = None
        self._retry_timer.stop()
        self._requests.clear()
        self.loader.prefetch(None)    # stop reading the old movie at once
        self._prefetch_centre = None
        if self.doc is not None:
            self.doc.movie.close()
        self.doc = None
        self.planes = {}
        self.frame_error = None

    def close_document(self):
        self._supersede()             # an open still waiting for its metadata too
        self._close_movie()
        self.merfish.close()
        self._cancel_ahead()
        self._ready_doc = None
        self.browser.release_held()
        self.browser.shown_path = None
        self.cursor = None
        self._notes = []
        self._open_failure = ""
        self._guess_keep = self._display_keep = None
        self.canvas.clear()
        self.beside.refresh()
        self.dims.set_document(None)
        self.contrast.set_document(None)
        self.channels.set_document(None)
        self._set_layout_label("")
        self._update_title()
        self._update_actions()
        self._update_status()
        self._show_notes()

    # ---- layout detected at open ----------------------------------------------------------------
    def _set_layout_label(self, text, tip=""):
        self.layout_label.setText(text)
        self.layout_label.setToolTip(tip)

    def _show_layout(self, lay, settings, why, scores=None):
        if lay.source == "hal":
            tip = settings.path
        elif lay.source in ("merlin", "tiff"):
            tip = getattr(self.doc.movie, "path", "") if self.doc is not None else ""
        else:
            tip = f"HAL settings not used: {why}"
            if scores and lay.detail.get("guess", 1) in scores:
                tip += f"; F={scores[lay.detail['guess']][0]:.3g}"
        self._set_layout_label(lay.describe(), tip)

    def _start_guess(self, settings, why):
        """Guess the channels from the pixel values of SAMPLE_FRAMES middle frames, read in
        the background (they are the frames shown first anyway). Meanwhile the plain stack
        shows its middle plane."""
        doc = self.doc
        gen = doc.layout_generation

        def arrived(req):
            self._requests.discard(req)
            if req is not self._guess or self.doc is not doc:
                return
            self._guess = None
            rows = self._guess_rows(req)
            c, scores = layout.infer_channels(rows)
            usable = sum(r is not None for r in rows)
            self._apply_guess(doc, gen, c, scores, settings, why, len(req.errors) / max(1, len(req.frames)),
                              usable, usable == len(rows))
            self._check_ready()

        frames = list(layout.sample_frames(doc.movie.n_frames))
        self._guess = self.loader.request(doc.movie, frames, arrived, OPEN, stats=())
        self._requests.add(self._guess)

    @staticmethod
    def _guess_rows(req):
        """layout.infer_channels' rows for the frames a request read (None: unreadable)."""
        rows = []
        for f in req.frames:
            if f in req.errors:
                rows.append(None)
            elif req.stats.get(f) is not None:
                rows.append(layout.stats_features(req.stats[f]))
            else:
                rows.append(layout.frame_features(req.results[f]))
        return rows

    def _remember_guess(self, key, c):
        self._guesses[key] = c
        while len(self._guesses) > GUESSES_KEPT:
            self._guesses.popitem(last=False)

    def _apply_guess(self, doc, gen, c, scores, settings, why, failed, usable, complete):
        """c: the channels guessed (None: undetermined); failed: the share of the sampled
        frames that could not be read; usable: sampled frames with data (complete: all).
        Only a guess from complete data is remembered for the movie: a store still being
        copied is guessed again when it is opened again."""
        kept, self._guess_keep = self._guess_keep, None
        display, self._display_keep = self._display_keep, None
        if doc.layout_generation != gen:     # the user chose a layout meanwhile: it stays
            self._set_layout_label("")
            self.layout_ready.emit()
            return
        n = doc.movie.n_frames
        moved = doc.plane_index() != n // 2      # the user stepped through the plain stack
        if failed >= FAILED_GUESS or c is None:  # the plain stack stays, claiming nothing
            self._set_layout_label("")
            if failed >= FAILED_GUESS:
                self.add_note(["Could not guess the channels: frames could not be read."])
            elif usable < layout.MIN_ROWS:
                self.add_note(["Could not guess the channels: the sampled frames hold no data."])
            if self._keep_view(doc, kept, moved, False):
                self._layout_changed()
            self.layout_ready.emit()
            return
        lay = layout.layout_from_pixels(c, n, settings)
        if complete:
            self._remember_guess(movie_key(doc.movie), c)
        self._show_layout(lay, settings, why, scores)
        if lay.note:
            self.add_note([lay.note])
        if lay.is_hyperstack:
            doc.apply_layout(lay, keep_plane=doc.plane_index() if moved else None)
            if display is not None:          # as many channels as the previous movie: its display
                doc.set_display(display, c=doc.c if moved else None)
            if not doc.user_range:           # a range the user set meanwhile stays (every channel)
                doc.start_auto_ranges()
        if self._keep_view(doc, kept, moved, lay.is_hyperstack):
            self._layout_changed()
        self.layout_ready.emit()

    def _keep_view(self, doc, kept, moved, changed):
        """After a pixel guess: a movie that turned out to have the previous movie's frame
        size and layout shows its c, z, t (zoom and pan were left as they were); any other
        is fitted to the window, unless the user stepped or zoomed meanwhile. Returns
        whether the position or layout changed."""
        if kept is None or moved:
            return changed
        key, position, zoom, offset = kept
        if self._layout_key(doc) == key:
            doc.set_position(*position)
            return True
        cv = self.canvas
        if (cv.zoom, cv.offset) == (zoom, offset):   # still the previous movie's view: fit
            cv.fit()
        return changed

    # ---- hyperstacks ---------------------------------------------------------------------------
    def current_limits(self, c):
        """The image's per-channel limits for a c-channel preset, or None."""
        if self.doc is None or self.doc.pending_ranges:   # not real limits yet (open-time Auto)
            return None
        if self.doc.composite:
            return [[ch.lo, ch.hi] for ch in self.doc.channels] if self.doc.nc == c else None
        return [list(self.doc.display_range())] * c

    def make_hyperstack_dialog(self):
        from .ui_hyperstack import HyperstackDialog     # (not needed to draw the window)
        d = self.doc
        self.settings.reload()        # presets saved by another StackView window
        proposal = d.auto_layout_preset() if d.auto_layout is not None else None
        return HyperstackDialog(self.settings, d.n_planes, d.proposed_dims(), self.session_order,
                                limits_for=self.current_limits, on_error=self.show_error, parent=self,
                                proposal=proposal)

    def stack_to_hyperstack(self):
        if self.doc is None:
            return
        if self.doc.n_planes <= 1:
            self.show_error(*hs.STACK_REQUIRED)
            return
        dlg = self.make_hyperstack_dialog()
        if dlg.exec() == QDialog.Accepted:
            if not dlg.saved:
                self.add_note(self.settings.problems[-1:])
            self.convert(*dlg.result_dims, limits=dlg.result_limits, from_file=dlg.result_from_preset)

    def convert(self, c, z, t, order=0, mode=hs.COLOR, limits=None, from_file=False):
        """Stack to Hyperstack. from_file: the layout is a saved preset, which describes the
        file's frame order, so it is not composed with the current one."""
        doc = self.doc
        auto_pending = any(kind == "auto" for kind, _ in doc.pending_ranges.values())
        try:
            doc.to_hyperstack(c, z, t, order, mode, from_file=from_file)
        except hs.HyperstackError as e:
            self.show_error(e.title, e.message)
            return False
        self.session_order = doc.order
        if auto_pending:              # converted before the open-time Auto was done: do it now
            doc.start_auto_ranges()
        for i, (lo, hi) in enumerate((limits or [])[:doc.nc]):
            try:
                doc.set_display_range(lo, hi, i)
            except FrameReadError:    # (0, 0) = that plane's min/max, which cannot be read
                pass
        self._set_layout_label("")
        self._layout_changed()
        return True

    def apply_preset(self, name):
        p = self.settings.get(name)
        if self.doc is None or p is None:
            return False
        try:
            c, z, t, order, mode = ps.resolve(p, self.doc.n_planes)
        except hs.HyperstackError as e:
            self.show_error(e.title, e.message)
            return False
        return self.convert(c, z, t, order, mode, p.get("limits"), from_file=True)

    def hyperstack_to_stack(self):
        doc = self.doc
        if doc is None:
            return
        auto_pending = any(kind == "auto" for kind, _ in doc.pending_ranges.values())
        if doc.to_stack():
            if auto_pending:
                doc.start_auto_ranges()
            self._set_layout_label("")
            self._layout_changed()

    # ---- display -------------------------------------------------------------------------------
    def _layout_changed(self):
        self.dims.set_document(self.doc)
        self.contrast.set_document(self.doc)
        self.channels.set_document(self.doc)
        self.show_current()
        self._update_title()
        self._update_actions()

    def set_display(self, mode=None, channels=None):
        """Change the display mode (1/2/3 or a Display Mode name) and/or the channels drawn
        (0-based; see Document.set_active_channels), as the Channels tool does. Returns
        whether anything changed."""
        d = self.doc
        if d is None:
            return False
        old_c = d.c
        changed = mode is not None and d.set_mode(mode)
        if channels is not None:
            changed |= any(d.set_active_channels(channels))
        if changed:
            self.channels.sync()
            self._display_changed(d.c != old_c)
        return changed

    def set_position(self, c=None, z=None, t=None):
        """Move to channel c, z, t (0-based; None: unchanged), as the sliders do (in Composite
        the channel made current is ticked, see Document.set_position)."""
        if self.doc is not None:
            changed = self.doc.set_position(c, z, t)
            self.dims.sync()
            self._position_changed(*changed)

    @property
    def opening_name(self):
        """The name of the movie whose open waits for its metadata, or None."""
        return self._opening[1] if self._opening is not None else None

    @property
    def open_failure(self):
        """Why the last open from the Files dock (or the remote control) failed, else ''."""
        return self._open_failure

    def layout_pending(self):
        """The layout of the movie shown is still being guessed from its pixel values."""
        return self._guess is not None

    def loading(self):
        """The image does not show the current position yet: an open waits for its metadata,
        a pixel guess for its frames, or the position for its planes."""
        return (self._opening is not None or self._guess is not None or self._pending or self._view_req is not None
                or self.beside.loading())

    def _display_changed(self, channel_changed):
        """The display mode or the channels drawn changed: draw them (only the planes not
        read yet are read). A new current channel is a new channel for B&C, as from a step of
        c; otherwise B&C goes on with the same plane."""
        self.dims.sync()
        if channel_changed:
            self._position_changed(True, False)
        else:
            self._stepped()
            self.show_current()

    def _stepped(self):
        """A step through z or channels, or a change of the display: an experiment's listings
        wait as after a click (jobs.Gate.calm_load for jobs.Gate.after_user(): 6 s, or three
        median cold listings of the slowest server), whether the step read planes or not: what
        comes next (a step more, Next FOV or Round, a click a few seconds later) may need the
        share, and a listing that began cannot be stopped. Not the user's activity for the
        other listings nobody waits for (their 30 s calm: jobs.Gate.user_active), nor the end of
        the calm of a window just opened: a step that needs planes not in memory reads them,
        which holds those back; one in memory needs nothing of the share. The planes one z step
        from the position of a step's open are no longer asked for (_request_near), and those
        asked for and not read yet are dropped once the step goes further than one z from it."""
        self.loader.calm_ahead()         # (the reads ahead wait for the next step, eager ones too)
        self._z_since_open = True
        self._near_timer.stop()
        near, d = self._near_req, self.doc
        if near is not None and not near.done and (d is None or d is not self._near_doc
                                                    or abs(d.z - self._near_at[0]) > 1 or d.t != self._near_at[1]):
            self.loader.cancel(near)     # (a jump: the user waits for other planes)
            self._requests.discard(near)
            self._near_req = None
        calm = jobs.gate.after_user()
        until = time.monotonic() + calm
        if until > self._step_calm:      # (a held key: the gate told now and then, with the margin of
            self._step_calm = until + STEP_CALM_EVERY_S      # the steps not told: none ends the calm early)
            jobs.gate.calm_load(calm + STEP_CALM_EVERY_S)

    def _position_changed(self, channel_changed, plane_changed):
        if channel_changed:
            self.channels.sync()             # Color: the channel drawn; Composite: now drawn too
        if channel_changed or plane_changed:
            self._stepped()
            now = time.monotonic()
            self._rapid = now - self._last_move < RAPID_S
            self._last_move = now
            if self._rapid:
                self._exact_timer.start()
            self.contrast.described = None   # B&C set up anew, even back on the same plane
            self._pending = True
            self._refresh_timer.start()  # coalesces bursts of slider moves into one redraw

    def _slider_released(self):
        """A drag or rapid steps drawn at the preview step: draw the final position exactly."""
        self._exact_timer.stop()
        self._rapid = False
        m = self.doc.movie if self.doc is not None else None
        if m is not None and self.canvas.image is not None and self.canvas.step != self.canvas.step_for(m.width, m.height):
            self.render()

    def flush(self):
        """Draw a pending position change now. New channel or plane: B&C set up again
        (so Auto starts over), as ImageJ does when the B&C window is reactivated."""
        self._refresh_timer.stop()
        pending, self._pending = self._pending, False
        if pending and self.doc is not None:
            self.show_current()

    def show_current(self):
        """Draw the document's position if its planes are at hand (held or cached). If not,
        ask the loader for them and keep the image on screen until they arrive; a newer
        position cancels the request (latest wins). Then prefetch around the position."""
        for req in (self._view_req, self._stats_req):
            self.loader.cancel(req)
        self._view_req = self._stats_req = None
        doc = self.doc
        if doc is None:
            self.render()
            return
        key = movie_key(doc.movie)
        cached, stats = {}, {}
        for f in doc.missing_frames():
            e = self.cache.get((key, f))
            if e is not None:
                cached[f], stats[f] = e
        doc.hold(cached, stats=stats)
        missing = doc.missing_frames(view=True)   # only the channels drawn
        unknown = doc.pending_stats(view=True)    # a range to set from a plane: its statistics first
        if missing or unknown:
            held = {f: a for f, (a, _) in doc.held().items() if f in unknown}
            self._view_req = self.loader.request(doc.movie, missing + [f for f in unknown if f not in missing],
                                                 self._view_arrived, stats=unknown, planes=held)
            if self.contrast.doc is doc and self.contrast.channel != doc.channel_index():
                # B&C on the channel made current at once, disabled while its plane loads: no
                # slider or button acts on the previous channel meanwhile
                self.contrast.setup()
            self._update_status()
        else:
            self._draw()
        self._request_auto_planes()
        self.loader.check(doc.movie)  # in the background: did the file change on disk?
        self._plan_prefetch()

    def _request_auto_planes(self):
        """The planes of the ranges still to set of the channels not drawn (the open-time
        Auto covers every channel): read after the view's, before the prefetch. A request
        that covers them is left running."""
        doc = self.doc
        view = set(doc.needed_frames(view=True))
        unknown = [f for f in doc.pending_stats() if f not in view]
        want = list(dict.fromkeys([f for f in doc.missing_frames() if f not in view] + unknown))
        req = self._auto_req
        if req is not None and want and set(want) <= set(req.frames):
            return
        self.loader.cancel(req)
        self._auto_req = None
        if want:
            held = {f: a for f, (a, _) in doc.held().items() if f in unknown}
            self._auto_req = self.loader.request(doc.movie, want, self._auto_arrived, OPEN, stats=unknown,
                                                 planes=held)

    def _auto_arrived(self, req):
        if req is not self._auto_req or self.doc is None or req.movie is not self.doc.movie:
            return
        self._auto_req = None
        self.doc.hold(req.results, req.errors, req.stats)
        if self._view_req is None:    # else set when the view's planes arrive
            self._draw()
        self._check_ready()

    def _plan_prefetch(self):
        """Prefetch around the position, the channels drawn first."""
        doc = self.doc
        m = doc.movie
        centre = (movie_key(m), doc.layout_generation, doc.z, doc.t, tuple(doc.shown_channels()))
        if centre != self._prefetch_centre:
            self._prefetch_centre = centre
            frame_bytes = max(1, m.width * m.height * m.dtype.itemsize)   # prefetched frames have no statistics
            limit = max(1, int(self.prefetch_share() * self.cache.budget // frame_bytes))
            self.loader.prefetch(m, doc.prefetch_plan(limit))    # made on a loader thread
            if self._ahead:           # a movie read ahead with this layout would open here: once the
                self._ahead_timer.start(AHEAD_AFTER_MS)     # user stays (not at every step through z)

    def _view_arrived(self, req):
        if req is not self._view_req or self.doc is None or req.movie is not self.doc.movie:
            return                    # a newer position or movie is wanted: never drawn
        self._view_req = None
        self.doc.hold(req.results, req.errors, req.stats)
        if self.doc.missing_frames(view=True):  # needs changed meanwhile (e.g. a (0, 0) limit)
            self.show_current()
        else:
            self._draw()

    def _draw(self):
        """The planes of the current position are held: pending ranges set, the image drawn,
        then B&C set up for its plane (whose statistics, if not known yet, are made on a
        loader thread: they never delay the image)."""
        doc = self.doc
        notes = doc.resolve_pending_ranges()
        if notes:
            self._notes += notes
        if doc.missing_frames(view=True) or doc.pending_stats(view=True):   # an open-time Auto moved on
            self.show_current()
            return
        self._request_auto_planes()       # e.g. another channel's open-time Auto moved on
        if doc.retry_due and not self._retry_timer.isActive():
            tries = max(doc.retries.get(f, 0) for f in doc.retry_due)
            self._retry_timer.start(int(AUTO_RETRY_S * 1000 * 2 ** tries))
        self.render()
        if self.contrast.describes(doc):   # the same plane drawn again (e.g. after a retry filled
            self.contrast.sync()           # another channel's range): Auto's sequence goes on
        else:
            self.contrast.setup()
        self._request_panel_stats()
        self._check_ready()

    def _request_panel_stats(self):
        """Have the statistics of the plane the B&C panel describes made on a loader thread
        (a newer plane cancels them), unless they are known or the panel is closed."""
        d = self.doc
        if (d is None or self._stats_req is not None or self._view_req is not None or self.contrast.stats is not None
                or not self.contrast_dock.isVisibleTo(self)):
            return
        f = d.file_frame()
        try:
            plane = d.plane()
        except FrameReadError:        # unreadable, or still loading (asked again once drawn)
            return
        self._stats_req = self.loader.request(d.movie, [f], self._panel_stats_arrived, stats=[f], planes={f: plane})

    def _panel_stats_arrived(self, req):
        if req is not self._stats_req:
            return
        self._stats_req = None
        f, d = req.frames[0], self.doc
        if d is None or req.movie is not d.movie or req.stats.get(f) is None:
            return
        d.add_stats(f, req.stats[f])
        if d.file_frame() == f and self.contrast.stats is None:
            self.contrast.setup()

    def _retry_auto_planes(self):
        """Read again the open-time Auto's middle planes the share did not deliver."""
        if self.doc is not None and self.doc.retry_due:
            self.doc.retry_reads()
            self.show_current()

    def render(self):
        """Draw the current position. A frame that cannot be read is shown as a blank
        image with a message, so the canvas, status bar and sliders always agree. While the
        position's planes are loading, the image on screen stays."""
        if self.doc is None:
            self.canvas.clear()
            self.beside.refresh()
            return
        if self._view_req is not None and self.doc.drawn_pending():
            return                    # its ranges wait for planes still loading
        m = self.doc.movie
        step = self.canvas.step_for(m.width, m.height)
        if step == 1 and (self.dims.dragging() or self._rapid) and self.canvas.zoom < 1:
            step = DRAG_PREVIEW_STEP  # exact again when the slider is released or steps pause
        area = self.canvas.render_area(m.width, m.height, step)    # only what the window shows
        try:
            self.planes, image = self.doc.render(step, area)
            self.frame_error = None
        except PlaneMissing:
            if self._view_req is None:
                self.show_current()
            return
        except FrameReadError as e:
            self.planes = {}
            self.frame_error = str(e)
            x0, y0, x1, y1 = area
            image = ("indexed", np.zeros(((y1 - y0 + step - 1) // step, (x1 - x0 + step - 1) // step),
                                         np.uint8), GRAY_LUT)
        d = self.doc
        self.shown = (movie_key(m), d.c, d.z, d.t, tuple(sorted(d.needed_frames())))
        self.canvas.set_image(to_qimage(image), self.frame_error, step, (m.width, m.height), area)
        self.beside.refresh()         # the movie beside: the same position, display and view
        self._update_status()
        self._show_notes()

    def _update_title(self):
        if self.doc is None:
            self.setWindowTitle("StackView")
            return
        m = self.doc.movie
        self.setWindowTitle(f"{m.name} ({m.describe()}) - {m.width}x{m.height}, "
                            f"{m.n_frames} frames, {m.dtype} - StackView")

    def _cursor_moved(self, pos):
        self.cursor = pos
        self._update_status()

    def _update_status(self):
        d = self.doc
        opening = f"opening {self._opening[1]}..." if self._opening is not None else ""
        if d is None:
            self.pixel_label.setText("")
            self.position_label.setText(opening)
            return
        if d.hyperstack or d.composite:
            parts = [f"{k}:{v + 1}/{n}" for k, v, n in (("c", d.c, d.nc), ("z", d.z, d.nz), ("t", d.t, d.nt))]
            pos = " ".join(parts) + f"  (file frame {d.file_frame() + 1})"
        else:
            pos = f"{d.plane_index() + 1}/{d.n_planes}"
            if d.remapped:
                pos += f"  (file frame {d.file_frame() + 1})"
        if self.frame_error:
            pos += "  unreadable"
        if self._view_req is not None:
            pos += "  loading..."
        if opening:
            pos += "  " + opening
        self.position_label.setText(pos)
        if self.cursor is None or not self.planes:
            self.pixel_label.setText("")
            return
        x, y = self.cursor
        try:
            vals = {c: int(p[y, x]) for c, p in self.planes.items()}
        except IndexError:
            self.pixel_label.setText("")
            return
        names = d.channel_names()
        if d.composite:               # the channels drawn, each value saying which channel it is
            text = "value=" + ", ".join(f"{names[c] if names else f'c{c + 1}'}:{v}" for c, v in vals.items())
        else:
            (v,) = vals.values()
            text = f"value={v}"
        beside = self.beside.values(x, y)
        if beside:
            text += f" | beside: {beside}"
        self.pixel_label.setText(f"x={x}, y={y}, {text}")

    def add_note(self, messages):
        """Warnings shown in the status bar until the next open. Problems found when the
        settings were loaded stay for the whole session."""
        self._notes += list(messages)
        self._show_notes()

    def add_session_note(self, message):
        """A note shown in the status bar for the whole session (e.g. the remote control is off)."""
        self._startup_notes.append(message)
        self._show_notes()

    def notes(self):
        """The notes the status bar shows."""
        return [m for m in self._notes + [self._open_failure, self.frame_error] + self._startup_notes if m]

    def _show_notes(self):
        text = " ".join(self.notes())
        self.note_label.setToolTip(text)
        self.note_label.setText(QFontMetrics(self.note_label.font()).elidedText(text, Qt.ElideRight, 420))

    def _unsigned16_changed(self, bits):
        self.unsigned16 = bits        # later movies of this session open with it, not saved

    # ---- Qt events -----------------------------------------------------------------------------
    def eventFilter(self, obj, event):
        """Keys pressed while the floating Channels window is active (Windows activates it
        when it is clicked) go to the image's sliders (or the image), which get the keyboard
        back, as ImageJ's Channels window hands its keys to ImageJ: never to the Files path
        bar. In the path bar, Ctrl+Shift+Z (its Redo) is the Channels Tool's, as in ImageJ. A
        Ctrl+> or Ctrl+< no widget of the Files or B&C dock took is Next/Previous Round (also
        floating: a window of its own, whose keys do not reach keyPressEvent)."""
        if obj is self.files_dock or obj is self.contrast_dock:
            delta = self._round_key(event)
            if delta:
                event.accept()
                self.browser.step_round(delta, ROUND_KEYS[delta])
                return True
            return super().eventFilter(obj, event)
        if (obj is self.channels_dock and event.type() in (QEvent.KeyPress, QEvent.KeyRelease)
                and self.channels_dock.isFloating()):
            target = self.focusWidget()
            image = [*self.dims.sliders.values(), self.canvas]
            if target is None or not target.isVisible() or not any(target is w for w in image):
                target = self.dims.focus_target() or self.canvas
            self.activateWindow()
            target.setFocus()
            QApplication.sendEvent(target, QKeyEvent(event.type(), event.key(), event.modifiers(), event.text(),
                                                     event.isAutoRepeat(), event.count()))
            return True
        if (event.type() == QEvent.ShortcutOverride and obj is self.browser.path_edit
                and QKeySequence(event.keyCombination()) == self.channels_action.shortcut()):
            event.ignore()            # (not taken by the line edit: the window's shortcut runs)
            return True
        return super().eventFilter(obj, event)

    @staticmethod
    def _local_paths(event):
        return [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._local_paths(event):  # files and folders only, not web links
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if self._local_paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Accept the drop and open the file once the drop is over: on Windows the drag
        source (Explorer) waits until this handler returns, so the array chooser, error
        boxes and slow network reads must not run inside it."""
        paths = self._local_paths(event)
        if paths:
            event.acceptProposedAction()
            at = event.position().toPoint()
            if self.canvas2.isVisible() and self.canvas2.rect().contains(self.canvas2.mapFrom(self, at)):
                QTimer.singleShot(0, self, lambda: self.open_beside(paths[0]))   # dropped on the image beside
                return
            mouse = QPointF(self.canvas.mapFrom(self, at))
            QTimer.singleShot(0, self, lambda: self._open_dropped(paths[0], mouse))

    def _open_dropped(self, path, mouse):
        self.canvas.set_mouse(mouse)
        if os.path.isdir(path) and io_zarr.find_store_root(path) is None:
            self.show_dropped(path)   # a folder that is no movie: shown in the Files dock (a round: its first movie)
        else:
            self.open_path(path)

    def show_dropped(self, path, done=None):
        """A file or folder dropped on the Files dock: the dock shows the level from which it
        is best moved through (browse.place: the experiment of a movie or round, the folder of
        rounds of a project, the folder above a MERlin output), and the movie it names (a
        round: its first) opens. What it is, is found on a background thread (a listing on a
        share); done(place | None) once it is shown (None: it could not be, with a note)."""
        from . import merfish
        jobs.gate.user_active()
        self._drop_gen += 1
        gen = self._drop_gen
        name = os.path.basename(path.rstrip("\\/")) or path

        def placed(job):
            if gen != self._drop_gen or self._closed:
                return
            if job.error is not None:
                why = getattr(job.error, "strerror", None) or str(job.error)
                self.add_note([f"{name} could not be shown: {why}"])
                if done is not None:
                    done(None)
                return
            where = job.result
            b = self.browser
            if where["root"] and (b.root is None or browse.path_key(where["root"]) != browse.path_key(b.root)):
                b.set_root(where["root"], by_user=True)
            if where["open"]:
                self.open_path(where["open"])
            elif where["kind"] == "file":
                self.add_note([f"{name} is not an image stack StackView opens (.dax, .zarr, .tif, a MERlin output folder)."])
            if where["select"] and not where["open"]:
                b.select_folder(where["select"], expand=True)
            if done is not None:
                done(where)
        self.browser.model.call(lambda: browse.place(path, io_zarr.find_store_root, merfish.is_experiment), path, placed)

    def closeEvent(self, event):
        self._closed = True           # (nothing put off until after the first paint starts now)
        self._supersede()
        self.beside.close()
        self._close_movie()
        self._ahead_hold = True       # for good: nothing is read ahead any more
        self._cancel_ahead()
        self.loader.shutdown()
        self.meta.close()
        self.browser.shutdown()
        self.browser.save_listings()
        if self._gate_shared:         # (the last window of the process: its file in gate\ goes)
            self._gate_shared = False
            jobs.gate.unshare()
        super().closeEvent(event)
