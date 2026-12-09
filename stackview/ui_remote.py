"""The window's side of the remote control (remote.py: python -m stackview.remote, stackctl):
a QLocalServer (on Windows a named pipe) that only this user can open, one JSON request and
one JSON reply (a line each) per connection; the client closes the connection.

Commands run on the UI thread. Those that wait (an open on a slow share, a pixel guess of
the layout, the image of a snapshot) wait in the event loop, never blocking it, and fail
with a clear error after their timeout. While a dialog is open in the window (Stack to
Hyperstack, the array chooser, a message box), commands that would change the image are
refused; status and snapshot still work. Bad input changes nothing.
"""
import itertools
import json
import os
import sys
import threading
import time
import traceback

from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtNetwork import QLocalServer
from PySide6.QtWidgets import QApplication

from . import browse, jobs
from . import hyperstack as hs
from . import remote, ui_browser
from .document import FrameReadError
from .frame_cache import movie_key
from .ui_browser import LISTING

POLL_MS = 25                   # how often a waiting command looks again
LINGER_MS = 10_000             # a client that does not close the connection after the reply
IDLE_MS = 10_000               # ... or sends no request
MAX_REQUEST = 1 << 20
SNAPSHOT_MARGIN_S = 2.0        # a snapshot waits for the image this much less than its timeout
STOP_WAIT_MS = 500             # the window closes: a command waiting gets its error reply within this
_serial = itertools.count(1)


class BadArgs(Exception):
    pass


def modal_dialog():
    """The title of the dialog open in the application (it blocks the window), or None."""
    w = QApplication.activeModalWidget()
    if w is not None:
        return w.windowTitle() or type(w).__name__
    win = QGuiApplication.modalWindow()
    return (win.title() or "a dialog") if win is not None else None


def _num(v):
    v = float(v)
    return int(v) if v.is_integer() else v


def _to_front(hwnd):
    """Windows: restore and bring the window to the front, as far as Windows lets this
    process (see remote.allow_foreground); else its taskbar button flashes. Whether it is
    in front now."""
    import ctypes
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)              # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    return user32.GetForegroundWindow() == hwnd


class _Request(QObject):
    """One connection: reads the request line, replies once (or fails at the deadline)."""

    def __init__(self, server, sock):
        super().__init__(server)
        self.server, self.sock = server, sock
        self.buf = bytearray()
        self.started = self.replied = False
        self.timeout = 0.0
        self.what = ""                          # what a command waits for (for a timeout's error)
        self._cond = self._then = self._until = None
        self._poll = QTimer(self)
        self._poll.setInterval(POLL_MS)
        self._poll.timeout.connect(self._check)
        self._deadline = QTimer(self)
        self._deadline.setSingleShot(True)
        self._deadline.timeout.connect(self._timed_out)
        self._deadline.start(IDLE_MS)
        sock.setParent(self)
        sock.readyRead.connect(self._read)
        sock.disconnected.connect(self._gone)
        server.requests.add(self)
        self._read()

    def _read(self):
        if self.started:
            return
        self.buf += bytes(self.sock.readAll())
        if b"\n" not in self.buf:
            if len(self.buf) > MAX_REQUEST:
                self.started = True
                self.fail("request too long")
            return
        self.started = True
        try:
            msg = json.loads(self.buf.split(b"\n", 1)[0])
            cmd, args = msg["cmd"], msg.get("args") or {}
            timeout = float(msg.get("timeout", 30.0))
            if not isinstance(cmd, str) or not isinstance(args, dict) or not timeout > 0:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.fail("not a StackView request")
            return
        if msg.get("protocol") != remote.PROTOCOL:
            self.fail(f"this StackView speaks protocol {remote.PROTOCOL}, not {msg.get('protocol')!r}")
            return
        self.timeout = min(timeout, 24 * 3600.0)
        self._deadline.start(int(self.timeout * 1000))
        self.guard(self.server.dispatch, self, cmd, args)

    def guard(self, fn, *a):
        """Run a step of the command; bad input or an unexpected error is the reply."""
        if self.replied:
            return
        try:
            fn(*a)
        except BadArgs as e:
            self.fail(str(e))
        except Exception as e:                 # never into the app's error dialog
            traceback.print_exc()
            self.fail(f"internal error: {type(e).__name__}: {e}")

    def wait(self, cond, then, what, limit=None):
        """Run then() once cond() holds (looked at every POLL_MS), or after `limit` seconds
        anyway; the request fails at its deadline first."""
        if self.replied:
            return
        self.what = what
        if cond():
            self.guard(then)
            return
        self._cond, self._then = cond, then
        self._until = None if limit is None else time.monotonic() + limit
        self._poll.start()

    def _check(self):
        if self.replied or self._cond is None:
            self._poll.stop()
            return
        if self._cond() or (self._until is not None and time.monotonic() >= self._until):
            self._poll.stop()
            then, self._cond, self._then = self._then, None, None
            self.guard(then)

    def reply(self, obj):
        if self.replied:
            return
        self.replied = True
        self._poll.stop()
        self._deadline.stop()
        try:
            self.sock.write((json.dumps(obj, default=str) + "\n").encode("utf-8"))
            self.sock.flush()
        except RuntimeError:                   # the socket is gone
            pass
        QTimer.singleShot(LINGER_MS, self, self._close)   # the client closes it once read

    def fail(self, error):
        self.reply({"ok": False, "error": error})

    def _timed_out(self):
        if not self.started:
            self._close()
        else:
            self.fail(f"timed out after {self.timeout:g} s" + (f" waiting {self.what}" if self.what else ""))

    def _gone(self):
        """The client closed the connection (after the reply, or it gave up)."""
        self.replied = True
        self._poll.stop()
        self._deadline.stop()
        QTimer.singleShot(0, self, self._close)

    def _close(self):
        self.server.requests.discard(self)
        try:
            self.sock.abort()
        except RuntimeError:
            pass
        self.deleteLater()


class RemoteServer(QObject):
    """Serves remote commands for `win` (a MainWindow) and keeps its registry entry."""
    _saved = Signal(object, object)            # a snapshot written on a thread: (request, result)

    def __init__(self, win, directory=None):
        super().__init__(win)
        self.win = win
        self.directory = directory or remote.config_dir()
        self.id = f"{os.getpid()}-{next(_serial)}"
        self.name = f"{remote.name_prefix(self.directory)}-{self.id}"
        self.requests = set()
        self.serving = False
        self.error = None
        self.started = self.activated = time.time()
        self._step_failed = None               # ((document, path key) shown, the movie next/prev failed to open)
        self._saved.connect(self._snapshot_saved, Qt.QueuedConnection)
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.UserAccessOption)
        self.server.newConnection.connect(self._connected)
        QLocalServer.removeServer(self.name)
        if not self.server.listen(self.name):
            self.error = self.server.errorString() or "the server could not start"
            win.add_session_note(f"Remote control is off: {self.error}.")
            return
        self.serving = True
        err = self._register()
        if err:
            self.error = err
            win.add_session_note(f"Remote control: cannot register this window ({err}).")
        win.installEventFilter(self)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)

    # ---- registry ------------------------------------------------------------------------------
    def _register(self):
        return remote.write_entry({"app": "stackview", "protocol": remote.PROTOCOL, "id": self.id,
                                   "pid": os.getpid(), "server": self.server.fullServerName(),
                                   "started": self.started, "activated": self.activated,
                                   "launch": os.environ.get(remote.LAUNCH_ENV)}, self.directory)

    def touch(self):
        """The window was activated: commands go to it by default."""
        if self.serving:
            self.activated = time.time()
            self._register()

    def eventFilter(self, obj, event):
        if obj is self.win:
            if event.type() == QEvent.WindowActivate:
                self.touch()
            elif event.type() == QEvent.Close:
                self.stop()
        return False

    def stop(self):
        """Stop serving (the window closes). A command still waiting is told why; its reply
        must be read before the connection is closed (closing drops what is unread)."""
        if not self.serving:
            return
        self.serving = False
        remote.remove_entry(self.id, self.directory)
        for req in list(self.requests):
            if req.started and not req.replied:
                req.fail("the StackView window was closed while the command was waiting")
                try:
                    req.sock.waitForDisconnected(STOP_WAIT_MS)
                except RuntimeError:            # the socket is gone
                    pass
            req._close()
        self.server.close()

    # ---- requests ------------------------------------------------------------------------------
    def _connected(self):
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            if sock is not None:
                _Request(self, sock)

    def dispatch(self, req, cmd, args):
        handler = getattr(self, f"_cmd_{cmd}", None)
        if handler is None:
            raise BadArgs(f"unknown command {cmd!r}")
        jobs.gate.user_active(remote=True)  # (another command may follow: no listing nobody waits for now)
        if cmd in remote.CHANGES:
            dialog = modal_dialog()
            if dialog:
                raise BadArgs(f"StackView is showing a dialog ({dialog}): close it first "
                              f"(status and snapshot still work)")
        handler(req, args)

    # ---- status --------------------------------------------------------------------------------
    def status(self):
        w, d = self.win, self.win.doc
        out = {"ok": True,
               "window": {"pid": os.getpid(), "id": self.id, "title": w.windowTitle(), "active": w.isActiveWindow(),
                          "minimized": w.isMinimized(), "platform": QGuiApplication.platformName()},
               "files_root": w.browser.root, "opening": w.opening_name, "dialog": modal_dialog(),
               "loading": w.loading(), "notes": w.notes(), "movie": None, "beside": w.beside.status(),
               "merfish": w.merfish.status()}
        if d is None:
            return out
        m = d.movie
        names = d.channel_names()
        lay = d.auto_layout
        source = ("detecting" if w.layout_pending() else lay.source if lay is not None
                  else "user" if d.hyperstack else "none")
        shown = d.shown_channels()
        out["movie"] = {"path": getattr(m, "path", None), "array": getattr(m, "array_path", None),
                        "name": m.name, "format": m.describe(), "width": m.width, "height": m.height,
                        "frames": m.n_frames, "dtype": str(m.dtype)}
        out["layout"] = {"c": d.nc, "z": d.nz, "t": d.nt, "hyperstack": d.hyperstack, "order": hs.ORDERS[d.order],
                         "mode": hs.MODES[d.mode - 1], "source": source, "found": w.layout_label.text()}
        out["channel_names"] = names
        out["channels"] = [{"channel": i + 1, "name": names[i] if names else None,
                            "label": d.channel_label(i) if d.composite else None, "color": list(ch.color),
                            "drawn": i in shown, "min": _num(ch.lo), "max": _num(ch.hi),
                            "pending": i in d.pending_ranges} for i, ch in enumerate(d.channels)]
        out["position"] = {"c": d.c + 1, "z": d.z + 1, "t": d.t + 1, "plane": d.plane_index() + 1,
                           "file_frame": d.file_frame() + 1}
        out["active_channels"] = [i + 1 for i in shown]
        out["zoom"] = round(w.canvas.zoom, 4)
        out["fit"] = w.canvas.fitting
        line = w.canvas.measure
        out["measure"] = None if line is None else {"start": list(line[0]), "end": list(line[1]),
                                                    "length": round(w.canvas.measure_length(line), 3)}
        out["frames_cached"] = int(w.cache.present(movie_key(m), m.n_frames).sum())
        out["frames_total"] = m.n_frames
        return out

    def _cmd_status(self, req, args):
        req.reply(self.status())

    # ---- position and display ------------------------------------------------------------------
    @staticmethod
    def _channel(d, spec):
        """0-based channel of a number from 1 or a name (750, C2)."""
        s = str(spec).strip()
        labels = [d.channel_label(i) for i in range(d.nc)]
        for i, lab in enumerate(labels):
            if lab.casefold() == s.casefold():
                return i
        n = s[1:] if s[:1] in "cC" else s
        if n.isdigit() and 1 <= int(n) <= d.nc:
            return int(n) - 1
        raise BadArgs(f"no channel {s!r}: the channels are {', '.join(labels)} (or 1-{d.nc})")

    def _view_changes(self, args):
        """The display and position asked for, checked against the image shown: (mode,
        channels, c, z, t), 0-based (None: unchanged). Raises BadArgs, changing nothing."""
        d = self.win.doc
        if d is None:
            raise BadArgs("no image stack is open")
        mode, chans, c, z, t = args.get("mode"), args.get("channels"), args.get("channel"), args.get("z"), args.get("t")
        if (mode is not None or chans is not None or c is not None) and not d.composite:
            raise BadArgs("this image has one channel (no channel, mode or channels to set)")
        if mode is not None:
            try:
                mode = hs.mode_index(str(mode))
            except ValueError as e:
                raise BadArgs(str(e)) from None
        if chans is not None:
            if not isinstance(chans, list) or not chans:
                raise BadArgs("channels: give a list of channels")
            chans = list(dict.fromkeys(self._channel(d, x) for x in chans))
            if len(chans) > 1:                # only Composite draws several channels
                if mode is None and d.mode != hs.COMPOSITE:
                    mode = hs.COMPOSITE       # (Color or Grayscale kept from the movie before)
                if hs.effective_mode(d.mode if mode is None else mode, d.nc) != hs.COMPOSITE:
                    drawn = " and ".join(d.channel_label(i) for i in chans)
                    if d.nc > hs.MAX_CHANNELS:
                        raise BadArgs(f"an image of more than {hs.MAX_CHANNELS} channels draws one channel at a "
                                      f"time (as in ImageJ): give one channel")
                    raise BadArgs(f"{hs.MODES[mode - 1]} mode draws one channel: give one channel, "
                                  f"or --mode composite to draw {drawn}")
        elif mode is not None and hs.effective_mode(mode, d.nc) == hs.COMPOSITE:
            # --mode composite ("all colours") draws every channel: unlike ImageJ's Composite ->
            # Composite, which keeps the ticks (the channels unticked in the Channels tool stay hidden)
            chans = list(range(d.nc))
        if c is not None:
            c = self._channel(d, c)

        def index(v, n, what):
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= n:
                raise BadArgs(f"{what} must be from 1 to {n}, not {v!r}")
            return v - 1
        plain = not (d.hyperstack or d.composite)
        z = index(z, d.nz, "frame" if plain else "z")
        t = index(t, d.nt, "t")
        return mode, chans, c, z, t

    def _apply_view(self, changes):
        mode, chans, c, z, t = changes
        w = self.win
        if mode is not None or chans is not None:
            w.set_display(mode=mode, channels=chans)
        if (c, z, t) != (None, None, None):
            w.set_position(c, z, t)

    def _raise(self):
        """Raise, un-minimise and activate the window (on Windows, bring it to the front as far
        as Windows allows: see _to_front). Returns whether it is in front, None if unknown."""
        w = self.win
        if w.isMinimized():
            w.setWindowState((w.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        w.show()
        w.raise_()
        w.activateWindow()
        front = None
        if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
            try:
                front = _to_front(int(w.winId()))
            except (AttributeError, OSError):
                pass
        self.touch()
        return front

    def _done(self, req, args, error=None):
        """Reply with the status after a command that changes the image."""
        front = self._raise() if args.get("raise") else None
        out = self.status()
        if front is not None:
            out["window"]["foreground"] = front
        if error:
            out.update(ok=False, error=error)
        req.reply(out)

    def _when_layout_known(self, req, then):
        """then() once the layout of the movie shown is known: at once, or when the guess of
        its channels from pixel values ends (until then it is a plain stack of one channel).
        Fails if another movie is shown (or none) meanwhile."""
        w, d = self.win, self.win.doc
        if d is None or not w.layout_pending():
            req.guard(then)
            return
        name = d.movie.name

        def go():
            if w.doc is not d:
                req.fail(f"{name} was replaced or closed while its channels were being guessed; nothing was set")
            else:
                then()
        req.wait(lambda: w.doc is not d or not w.layout_pending(), go, f"for the channels of {name} to be guessed")

    def _cmd_goto(self, req, args):
        self._when_layout_known(req, lambda: self._goto(req, args))

    def _goto(self, req, args):
        changes = self._view_changes(args)
        if changes == (None,) * 5:
            raise BadArgs("nothing to change: give z, t, channel, mode or channels")
        self._apply_view(changes)
        self._done(req, args)

    # ---- opening -------------------------------------------------------------------------------
    def _cmd_open(self, req, args):
        path = args.get("path")
        if not isinstance(path, str) or not path:
            raise BadArgs("open: give the path of an image stack")
        for k in ("z", "t"):                  # (the rest is checked against the movie once it is open)
            v = args.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
                raise BadArgs(f"{k} must be a whole number from 1")
        if args.get("mode") is not None and str(args["mode"]).lower() not in ("composite", "color", "grayscale"):
            raise BadArgs("mode must be composite, color or grayscale")
        w = self.win
        d = w.doc
        experiment = w.merfish.ds.root if w.merfish.ds is not None else None
        if d is not None and w.opening_name is None and getattr(d.movie, "path", None) \
                and browse.path_key(path) in [browse.path_key(p) for p in (d.movie.path, experiment) if p]:
            w.browser.cancel_pending_open()   # shown already: not opened again, but it stays shown
            self._when_layout_known(req, lambda: self._opened(req, args))
            return
        self._open(req, path, args)

    def _open(self, req, path, args, failed=None, note="", keep_ranges=False):
        """failed(): the movie could not be opened, before the reply (whose error it may return).
        note: for the status bar once it is open, or could not be (it clears the notes before).
        keep_ranges: the display ranges of the image shown are kept (Next/Previous Round)."""
        w = self.win
        name = os.path.basename(path.rstrip("\\/"))

        def done(result):
            if note and result is not None:
                w.add_note([note])
            if req.replied:
                return
            if result is None:
                req.fail(f"{name} was not opened: another image stack was opened (or the image stack closed) meanwhile")
            elif result is False:
                req.fail((w.open_failure or f"{name} could not be opened") + (failed() if failed else ""))
            else:
                self._when_layout_known(req, lambda: self._opened(req, args))
        w.browser.cancel_pending_open()
        req.what = f"for {name} to open"
        # failures: a status-bar note, not a dialog; nor is a store's choice of array asked;
        # the movie shown given by another of its names (.inf, a file in its store) stays
        w.open_path(path, from_browser=True, done=done, ask_array=False, keep_shown=True, keep_ranges=keep_ranges)

    def _opened(self, req, args):
        """The movie is open with its layout known: the position and display asked for."""
        try:
            changes = self._view_changes(args)
        except BadArgs as e:
            self._done(req, args, f"{self.win.doc.movie.name} is open, but {e}; nothing else was changed")
            return
        self._apply_view(changes)
        self._done(req, args)

    def _cmd_beside(self, req, args):
        """Show a movie beside the movie shown (at its position, with its display), or close it."""
        w = self.win
        if args.get("close"):
            w.beside.close()
            self._done(req, args)
            return
        path = args.get("path")
        if not isinstance(path, str) or not path:
            raise BadArgs("beside: give the path of an image stack, or close")
        if w.doc is None:
            raise BadArgs("beside: open an image stack first (the image stack beside is shown at its position)")
        name = os.path.basename(path.rstrip("\\/"))

        def done(result):
            if req.replied:
                return
            if result is None:
                req.fail(f"{name} was not shown beside: another image stack was opened beside (or it was closed) meanwhile")
            elif result is False:
                notes = [n for n in w.notes() if name in n]
                req.fail(notes[-1] if notes else f"{name} could not be opened")
            else:
                req.wait(lambda: not w.beside.loading(), lambda: self._done(req, args), f"for {name} to be drawn")
        req.what = f"for {name} to open"
        w.open_beside(path, done, ask_array=False)

    # ---- MERFISH: genes and the view -----------------------------------------------------------
    def _cmd_genes(self, req, args):
        """Which genes' transcripts are drawn over a MERFISH experiment, and how; with no
        change asked, the reply lists every gene and its count."""
        w = self.win
        mf = w.merfish
        if mf.ds is None:
            raise BadArgs("genes: the image shown is not a MERFISH experiment (open a MERlin output folder)")
        for key in ("show", "hide", "only"):
            v = args.get(key)
            if v is not None and (not isinstance(v, list) or not all(isinstance(n, str) for n in v)):
                raise BadArgs(f"genes: {key} takes gene names")
        size, opacity = args.get("size"), args.get("opacity")
        if size is not None and (isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 30):
            raise BadArgs("genes: size is a whole number of pixels from 1 to 30")
        if opacity is not None and (isinstance(opacity, bool) or not isinstance(opacity, (int, float))
                                    or not 0.05 <= opacity <= 1):
            raise BadArgs("genes: opacity is a number from 0.05 to 1")
        if args.get("off"):
            mf.set_enabled(False)
            return self._done(req, args)
        mf.set_enabled(True)               # (as View > MERFISH Genes: the transcripts are read now)

        def go():
            if mf.ds is None or mf.layer.spots is None:
                req.fail(mf.error or "the experiment was closed while its transcripts were being read")
                return
            missing = mf.set_genes(show=args.get("show"), hide=args.get("hide"), only=args.get("only"),
                                   everything=True if args.get("all") else False if args.get("none") else None,
                                   blanks=args.get("blanks"))
            mf.set_options(show_spots=args.get("transcripts"), show_fovs=args.get("fovs"),
                           show_cells=args.get("cells"), z_only=args.get("z_only"), size=size,
                           opacity=None if opacity is None else float(opacity))
            w.canvas.repaint()                # (in view counted for the reply)
            out = self.status()
            if args.get("list"):
                sp = mf.layer.spots
                out["genes"] = [{"name": g.name, "transcripts": g.count, "blank": g.blank, "shown": bool(on),
                                 "color": list(g.color)} for g, on in zip(sp.genes, mf.layer.shown)]
            if missing:
                out.update(ok=False, error="no such gene: " + ", ".join(missing) + " (the others were set)")
            req.reply(out)
        req.wait(lambda: not mf.loading, go, "for the transcripts to be read")

    def _cmd_view(self, req, args):
        """Zoom and pan: fit, a zoom centred on an image pixel, or (MERFISH) one FOV."""
        w = self.win
        c = w.canvas
        if w.doc is None or c.image is None:
            raise BadArgs("view: no image is shown")
        if args.get("fit"):
            c.fit()
            self._done(req, args)
            return

        def show(x, y, zoom):
            zoom = min(max(float(zoom), 1 / 64), 64.0)
            c.zoom, c.fitting = zoom, False
            u, v = c.view_xy(x + 0.5, y + 0.5)        # (the view may be turned)
            c.offset = QPointF(c.width() / 2 - u * zoom, c.height() / 2 - v * zoom)
            c.update()
            c.report_cursor()
            c._view_moved()
            c.view_changed.emit()
            req.wait(lambda: not w.loading(), lambda: self._done(req, args), "for the view to be drawn", limit=5.0)
        fov = args.get("fov")
        if fov is not None:
            mf = w.merfish
            if mf.ds is None:
                raise BadArgs("view: --fov needs a MERFISH experiment")

            def go():
                polys = mf.layer.fov_polygons() if mf.layer.spots is not None else None
                if polys is None:
                    req.fail("the transcripts do not tell where the FOVs lie")
                elif isinstance(fov, bool) or not isinstance(fov, int) or not 0 <= fov < len(polys):
                    req.fail(f"FOV numbers go from 0 to {len(polys) - 1}")
                else:
                    lo, hi = polys[fov].min(axis=0), polys[fov].max(axis=0)
                    zoom = 0.9 * min(c.width() / max(hi[0] - lo[0], 1e-6), c.height() / max(hi[1] - lo[1], 1e-6))
                    show((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, args.get("zoom") or zoom)
            req.wait(lambda: not mf.loading, go, "for the transcripts to be read")
            return
        zoom, x, y = args.get("zoom"), args.get("x"), args.get("y")
        for v in (zoom, x, y):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                raise BadArgs("view: zoom, x and y are numbers")
        if zoom is None and x is None and y is None:
            raise BadArgs("view: give fit, fov, or zoom and/or x, y (an image pixel to centre on)")
        if zoom is not None and zoom <= 0:
            raise BadArgs("view: zoom is above 0 (screen pixels per image pixel)")
        m = w.doc.movie
        cx = (c.width() / 2 - c.offset.x()) / c.zoom - 0.5 if x is None else x
        cy = (c.height() / 2 - c.offset.y()) / c.zoom - 0.5 if y is None else y
        if not (0 <= cx <= m.width and 0 <= cy <= m.height):
            raise BadArgs(f"view: x, y must lie in the image ({m.width} x {m.height})")
        show(cx, cy, c.zoom if zoom is None else zoom)

    def _cmd_next(self, req, args):
        (self._step_round if args.get("round") else self._step)(req, args, +1)

    def _cmd_prev(self, req, args):
        (self._step_round if args.get("round") else self._step)(req, args, -1)

    def _step_start(self, kind):
        """(the movie shown, the movie a step of this kind goes on from): the movie shown, or the
        one the last step of that kind failed to open, while the same movie is shown."""
        w = self.win
        shown = w.browser.shown_path if w.doc is not None else None
        if not shown:
            raise BadArgs("no image stack is open")
        failed, self._step_failed = self._step_failed, None
        mine = failed is not None and failed[0] == (id(w.doc), browse.path_key(shown), kind)
        return shown, failed[1] if mine else shown

    def _step(self, req, args, delta):
        """Next/Previous Movie in Folder (as the Files dock lists the folder of the movie shown).
        As with Ctrl+. (the selection stays on a movie that could not be opened), the step
        after a failed one goes on from the movie that failed, while the same movie is shown.
        When the dock does not list that movie (its round not listed yet, or left to its
        experiment's load), the movie beside it by name is looked up (one or two quick requests:
        FileBrowser.look_beside) rather than its folder listed; not there (or no name to go
        by), the folder is listed, as before."""
        w = self.win
        b = w.browser
        shown, start = self._step_start("movie")

        def skipped_by(path):
            def skipped():
                self._step_failed = ((id(w.doc), browse.path_key(shown), "movie"), path)
                beyond = b.neighbours(path)[1 if delta > 0 else 0]
                cmd = "next" if delta > 0 else "prev"
                return f"; {os.path.basename(shown)} is still shown; " + (
                    f"`{cmd}` again goes on to {os.path.basename(beyond)}" if beyond else
                    f"{os.path.basename(path)} is the {'last' if delta > 0 else 'first'} image stack in its folder")
            return skipped

        def go(relisted=False):
            origin = start if b.model.find(start).isValid() else shown
            before, after = b.neighbours(origin)
            path = after if delta > 0 else before
            idx = b.model.find(origin)
            if path is None and not relisted and idx.isValid():
                # at the end of the folder: list it again for movies recorded since (as Ctrl+. does)
                folder = b.model.node(idx.parent())
                b.model.relist(folder)
                req.wait(lambda: folder.state != LISTING or b.model.node(b.model.find(origin).parent()) is not folder,
                         lambda: go(True),
                         f"for the folder of {os.path.basename(origin)} to be listed again")
                return
            if path is None:
                req.fail(f"{os.path.basename(origin)} is the {'last' if delta > 0 else 'first'} image stack in its folder")
                return
            b.movie_opened(path, delta)       # (the reads ahead go on that way first)
            self._open(req, path, args, failed=skipped_by(path))

        def listed():
            if not b.model.find(shown).isValid():
                b.show_movie(shown)           # the Files dock shows another folder (or none by name): list this one
            req.wait(lambda: b.model.find(shown).isValid(), go,
                     f"for the folder of {os.path.basename(shown)} to be listed")

        def looked(path):
            if req.replied:
                return
            if path is None:
                listed()
            else:
                b.movie_opened(path, delta)
                self._open(req, path, args, failed=skipped_by(path))
        if not b.model.find(start).isValid() and not b.model.find(shown).isValid():
            req.what = f"for the image stack {'after' if delta > 0 else 'before'} {os.path.basename(start)} to be looked up"
            b.look_beside(start, delta, looked)
        else:
            listed()

    def _step_round(self, req, args, delta):
        """Next/Previous Round (--round): the same FOV (file name) in the next / previous round
        of the experiment of the movie shown, as the Files dock lists its rounds, past the
        rounds without it (said in the status bar: the reply's notes); FileBrowser.find_round.
        At the last (first) round the experiment's folder is listed again first, as `next` does
        with a folder, so a round recorded since is found. As `next`, the step after one that
        failed to open goes on from it. A movie in a drive or share root has no rounds: said at
        once."""
        w = self.win
        b = w.browser
        shown, start = self._step_start("round")
        cmd = ("next" if delta > 0 else "prev") + " --round"
        if ui_browser.experiment_dir(start) is None:
            req.fail(ui_browser.no_rounds_text(start))
            return

        def go(relisted=False):
            def found(path, skipped, end):
                if req.replied:
                    return
                exp = b.experiment_of(start) if path is None and end == ui_browser.END and not relisted else None
                if exp is not None:           # (rounds recorded since?)
                    b.model.relist(exp)
                    req.wait(lambda: exp.state != LISTING or b.experiment_of(start) is not exp, lambda: go(True),
                             f"for the rounds of {os.path.basename(start)} to be listed again")
                    return
                if path is None:
                    req.fail(ui_browser.round_end_text(start, delta, skipped) if end == ui_browser.END else end)
                    return
                note = (f"{os.path.basename(path)} is not in {ui_browser.join_or(skipped)}: skipped."
                        if skipped else "")

                def failed():
                    self._step_failed = ((id(w.doc), browse.path_key(shown), "round"), path)
                    here, there = (os.path.basename(os.path.dirname(p)) for p in (shown, path))
                    return f"; {os.path.basename(shown)} of {here} is still shown; `{cmd}` again goes on from {there}"
                from .ui_main import ROUND_KEEPS_CONTRAST     # (the window's module: imported already)
                b.round_opened(path, delta)   # (the reads ahead go on that way first)
                self._open(req, path, args, failed=failed, note=note, keep_ranges=ROUND_KEEPS_CONTRAST)
            if b.find_round(start, delta, found) is None:
                req.fail(f"the Files dock has no rounds of the experiment of {os.path.basename(start)}")
        if b.want_rounds(start) is None:
            req.wait(lambda: b.rounds_of(start) is not None, go,
                     f"for the rounds of the experiment of {os.path.basename(start)} to be listed")
        else:
            go()

    # ---- contrast ------------------------------------------------------------------------------
    def _cmd_contrast(self, req, args):
        self._when_layout_known(req, lambda: self._contrast(req, args))

    def _contrast(self, req, args):
        w = self.win
        d = w.doc
        if d is None:
            raise BadArgs("no image stack is open")
        action = args.get("action")
        if action not in ("auto", "reset", "set"):
            raise BadArgs("contrast: give auto, reset, or set with min and max")
        lo = hi = None
        if action == "set":
            try:
                lo, hi = float(args["min"]), float(args["max"])
            except (KeyError, TypeError, ValueError):
                raise BadArgs("contrast set: give min and max") from None
            if not (lo == lo and hi == hi and abs(lo) != float("inf") and abs(hi) != float("inf")) or hi < lo:
                raise BadArgs("contrast set: min and max must be numbers, max not below min")
        c = None
        if args.get("channel") is not None:
            if not d.composite:
                raise BadArgs("this image has one channel")
            c = self._channel(d, args["channel"])
        if w.opening_name is not None:        # it would act on the movie about to be replaced
            raise BadArgs(f"{w.opening_name} is being opened: try again once it is open; nothing was changed")
        if c is not None and c != d.c:
            w.set_position(c=c)               # as goto --channel: the panel acts on that channel
        name, path = d.movie.name, getattr(d.movie, "path", None)

        def act():
            if w.doc is not d:                # another movie opened (or Close) while the plane was read
                m = w.doc.movie if w.doc is not None else None
                other = getattr(m, "path", None)
                if m is None:
                    how = "closed"
                elif other is not None and other == path:
                    how = "opened again"
                elif m.name == name and other:     # the same FOV of another round: say which
                    how = f"replaced by {os.path.join(os.path.basename(os.path.dirname(other)), m.name)}"
                else:
                    how = f"replaced by {m.name}"
                req.fail(f"{name} was {how} before its plane was read; nothing was changed")
                return
            p = w.contrast
            if action == "auto":
                if p.stats is None:           # the B&C dock is closed: no statistics were made
                    try:
                        d.frame_stats(d.file_frame())
                    except FrameReadError as e:
                        req.fail(f"Auto needs the plane, which cannot be read: {e}")
                        return
                    p.setup()
                p.auto()
            elif action == "reset":
                p.reset()
            elif not p.apply_set(lo, hi):
                req.fail("contrast set: the range was not applied")
                return
            self._done(req, args)
        req.wait(lambda: w.doc is not d or (not w.loading() and w.contrast.auto_button.isEnabled()), act,
                 "for the plane to be read")

    # ---- snapshot ------------------------------------------------------------------------------
    def _cmd_snapshot(self, req, args):
        path = args.get("path")
        if not isinstance(path, str) or not path.lower().endswith(".png"):
            raise BadArgs("snapshot: give a .png file")
        w = self.win
        req.wait(lambda: not w.loading(), lambda: self._grab(req, path), "for the image",
                 limit=max(0.0, req.timeout - SNAPSHOT_MARGIN_S))

    def _grab(self, req, path):
        img = self.win.images.grab().toImage()     # (the movie beside too, if any)
        info = {"ok": True, "path": path, "width": img.width(), "height": img.height(),
                "complete": not self.win.loading()}
        if not info["complete"]:
            info["note"] = "the image was still loading"

        def save():
            ok = img.save(path, "PNG")
            self._saved.emit(req, info if ok else {"ok": False, "error": f"could not write {path}"})
        req.what = f"for {path} to be written"
        threading.Thread(target=save, daemon=True, name="stackview-snapshot").start()

    def _snapshot_saved(self, req, result):
        if result.get("ok"):
            result["status"] = self.status()
        req.reply(result)
