"""A second movie shown beside the first, at the same position and with the same display.

The movie on the left is the window's (its sliders, B&C, Channels tool and Files dock act on
it); the movie beside it mirrors its layout, position, display mode, channels drawn and
display ranges (mirror), so one z bar, one B&C panel and one Channels tool serve both. Both
images show the same part of the frame: a zoom or pan in either is made in the other
(movies of the same frame size). A movie with another number of frames cannot be shown at
the same position: the image beside says so.

Its metadata are read on the window's metadata threads and its planes by the window's
loader, as the movie shown: the planes of the position first (as the user's reads), then the
nearest planes around it (as reads ahead, after those of the movies likely opened next), at
most half the frame cache's prefetch share (the movie shown gets the other half).
"""
import os
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QObject

from . import jobs
from .document import Document, FrameReadError, PlaneMissing
from .frame_cache import movie_key
from .io_zarr import OpenCancelled
from .loader import AHEAD, VIEW
from .metadata import NeedsChoice
from .render import GRAY_LUT
from .ui_canvas import to_qimage

AHEAD_RANK = 1 << 40            # its reads around the position go after those of the movies read ahead


def short_name(movie):
    """The movie's folder and name (two rounds hold movies of the same name)."""
    path = getattr(movie, "path", None)
    if not path:
        return movie.name
    parent = os.path.basename(os.path.dirname(path.rstrip("\\/")))
    return os.path.join(parent, os.path.basename(path.rstrip("\\/"))) if parent else movie.name


class Beside(QObject):
    def __init__(self, win, canvas, label, main_label):
        super().__init__(win)
        self.win = win
        self.canvas = canvas          # the image beside (hidden while there is no movie beside)
        self.label = label            # its name above it, and the movie shown's above that one
        self.main_label = main_label
        self.doc = None               # a Document that never reads: the loader reads its planes
        self.planes = {}              # channel -> plane drawn now ({} if none)
        self.message = None           # why it is not drawn (another frame count, a frame unreadable)
        self._mismatch = False        # it cannot be shown at the position of the movie shown
        self.opening = None           # the name of the movie beside whose metadata are being read
        self._gen = 0                 # counts opens beside: a newer one (or close) supersedes one waiting
        self._done = None             # ... and the done() of the one waiting
        self._req = None              # the loader request for the planes of the position
        self._ahead_req = None        # ... for the planes around it
        self._centre = None           # what the reads around the position were asked for
        self._drawn = None            # what was drawn last (nothing new: not drawn again)
        self._syncing = False         # a view taken from the other canvas: not handed back
        win.canvas.view_changed.connect(lambda: self._sync(win.canvas, canvas))
        canvas.view_changed.connect(lambda: self._sync(canvas, win.canvas))
        canvas.redraw.connect(self.draw)

    @property
    def shown(self):
        """A movie is beside (or is opening there)."""
        return self.doc is not None or self.opening is not None

    def loading(self):
        return self.opening is not None or self._req is not None

    # ---- open / close ------------------------------------------------------------------------
    def open(self, path, done=None, ask_array=True):
        """Show the movie at `path` beside the movie shown (in place of the one beside, if
        any). Its metadata are read on a thread; done(result) runs once the open is over:
        True, False (could not be opened: a note in the status bar says why), or None when a
        newer open beside (or Close Beside) came first. ask_array False: a store with several
        movie arrays fails instead of asking which one (the remote control)."""
        jobs.gate.user_active()
        self._supersede()
        gen = self._gen
        name = os.path.basename(path.rstrip("\\/"))
        self.opening = name
        self._done = done
        self._show()
        if self.doc is None:
            self.canvas.clear(f"Loading {name}...")
        self.label.setText(f"Loading {name}...")
        meta = self.win.meta.get(path)
        if not self.win.meta.when_done(meta, lambda m: self._meta_arrived(gen, m, done, ask_array)):
            self._meta_arrived(gen, meta, done, ask_array)

    def _supersede(self):
        """A newer open beside (or Close Beside) drops the open waiting for its metadata."""
        self._gen += 1
        done, self._done = self._done, None
        if done is not None:
            done(None)

    def _meta_arrived(self, gen, meta, done, ask_array):
        if gen != self._gen:          # a newer open beside (or close) came, and told done
            return
        self._done = None             # (told below)
        if isinstance(meta.error, NeedsChoice):
            if not ask_array:
                result = self._failed(f"{os.path.basename(meta.path)} holds several image arrays: "
                                      f"open one by its folder")
            else:
                array_path = self.win.choose_array(meta.error.candidates, meta.error.default)
                if gen != self._gen:          # another open beside came while the dialog was open
                    return
                if array_path is not None:
                    self._done = done
                    meta = self.win.meta.get(meta.path, array_path)
                    if not self.win.meta.when_done(meta, lambda m: self._meta_arrived(gen, m, done, ask_array)):
                        self._meta_arrived(gen, meta, done, ask_array)
                    return
                result = self._failed(None)
        else:
            result = self._open_with(meta)
        if done is not None:
            done(result)

    def _open_with(self, meta):
        if isinstance(meta.error, OpenCancelled):
            return self._failed(None)
        if meta.error is not None:
            return self._failed(f"Could not open {os.path.basename(meta.path)}: {meta.error}")
        movie, _ = self.win.meta.take(meta)
        try:
            doc = Document(movie, reader=None)
        except Exception as e:        # e.g. no frames
            movie.close()
            return self._failed(str(e))
        self._drop_movie()
        self.opening = None
        self.doc = doc
        self.label.setText(short_name(movie))
        self.label.setToolTip(getattr(movie, "path", "") or movie.name)
        self.win.beside_changed()
        self.refresh()
        return True

    def _failed(self, message):
        """The open beside failed: the movie beside before it (if any) stays."""
        self.opening = None
        if message:
            self.win.add_note([message])
        if self.doc is None:
            self.close()
        else:
            self.label.setText(short_name(self.doc.movie))
            self._drawn = None
            self.draw()
        return False

    def close(self):
        """No movie beside: the movie shown has the image area to itself."""
        self._supersede()
        self.opening = None
        self._drop_movie()
        self.canvas.clear()
        self.canvas.hide()
        self.label.hide()
        self.main_label.hide()
        self.win.images.layout().setColumnStretch(1, 0)   # (the movie shown has the whole width again)
        self.win.beside_changed()

    def _drop_movie(self):
        for req in (self._req, self._ahead_req):
            self.win.loader.cancel(req)
        self._req = self._ahead_req = self._centre = self._drawn = None
        if self.doc is not None:
            self.doc.movie.close()
        self.doc = None
        self.planes = {}
        self.message = None
        self._mismatch = False

    def _show(self):
        self.win.images.layout().setColumnStretch(1, 1)   # half the width each
        self.canvas.show()
        self.label.show()
        self.main_label.show()
        self.update_main_label()

    def update_main_label(self):
        d = self.win.doc
        self.main_label.setText(short_name(d.movie) if d is not None else "")
        self.main_label.setToolTip((getattr(d.movie, "path", None) or "") if d is not None else "")

    # ---- the position and display of the movie shown --------------------------------------------
    def mirror(self, main):
        """Take the layout, position and display of `main` (the movie shown); returns why
        it cannot be shown so, else None."""
        d = self.doc
        if d.movie.n_frames != main.movie.n_frames:
            return (f"{d.movie.name} has {d.movie.n_frames} frames, {main.movie.name} {main.movie.n_frames}: "
                    f"they cannot be shown at the same position")
        d.frame_map = main.frame_map
        d.nc, d.nz, d.nt = main.nc, main.nz, main.nt
        d.hyperstack, d.order, d.mode = main.hyperstack, main.order, main.mode
        d.active = list(main.active)
        d.c, d.z, d.t = main.c, main.z, main.t
        d.channels = [replace(ch) for ch in main.channels]
        d.frame_names = main.frame_names
        d._names_map = main._names_map
        d.layout_generation = main.layout_generation
        d.pending_ranges = {}
        return None

    def refresh(self):
        """The movie shown was drawn (a new position, display or range): draw the movie
        beside the same way, once its planes are at hand (the image on screen stays until
        then; a newer position cancels the request)."""
        d, main = self.doc, self.win.doc
        if d is None:
            return
        self.update_main_label()
        if main is None:
            self._mismatch = True
            self._cancel()
            self.planes, self._drawn = {}, None
            self.canvas.clear(f"{d.movie.name}: open an image stack on the left to compare it with")
            return
        why = self.mirror(main)
        self._mismatch = bool(why)
        if why:
            self._cancel()
            self.planes, self._drawn, self.message = {}, None, why
            self.canvas.clear(why)
            return
        key = movie_key(d.movie)
        cached = {}
        for f in d.missing_frames(view=True):
            e = self.win.cache.get((key, f))
            if e is not None:
                cached[f] = e[0]
        d.hold(cached)
        missing = d.missing_frames(view=True)
        if missing:
            if self._req is None or set(self._req.frames) != set(missing):
                self.win.loader.cancel(self._req)
                self._req = self.win.loader.request(d.movie, missing, self._arrived, VIEW, stats=())
        else:
            self.win.loader.cancel(self._req)
            self._req = None
            self.draw()
        self._plan_ahead()

    def _cancel(self):
        for req in (self._req, self._ahead_req):
            self.win.loader.cancel(req)
        self._req = self._ahead_req = self._centre = None

    def _arrived(self, req):
        if req is not self._req or self.doc is None or req.movie is not self.doc.movie:
            return
        self._req = None
        self.doc.hold(req.results, req.errors)
        if self.doc.missing_frames(view=True):      # the position moved on meanwhile
            self.refresh()
        else:
            self.draw()
        self.win.beside_drawn()

    def _plan_ahead(self):
        """Read the planes nearest the position (the channels drawn first), once per position."""
        d = self.doc
        m = d.movie
        centre = (movie_key(m), d.layout_generation, d.z, d.t, tuple(d.shown_channels()))
        if centre == self._centre:
            return
        self._centre = centre
        self.win.loader.cancel(self._ahead_req)
        self._ahead_req = None
        frame_bytes = max(1, m.width * m.height * m.dtype.itemsize)
        limit = max(1, int(self.win.prefetch_share() * self.win.cache.budget // frame_bytes))
        have = self.win.cache.present(movie_key(m), m.n_frames)
        frames = [int(f) for f in d.prefetch_plan(limit)() if not have[f]]
        if frames:
            self._ahead_req = self.win.loader.request(m, frames, lambda req: None, AHEAD, stats=(),
                                                      rank=AHEAD_RANK)

    def draw(self):
        """Draw the position mirrored (its planes held) at the view of the image on the left."""
        d = self.doc
        if d is None or self._mismatch or self.win.doc is None:
            return
        m = d.movie
        main = self.win.canvas
        same = self._same_size()
        step = main.step if same and main.image is not None else self.canvas.step_for(m.width, m.height)
        area = self.canvas.render_area(m.width, m.height, step)
        what = (tuple(d.needed_frames(view=True)), d.mode, tuple((c.lo, c.hi, c.color) for c in d.channels),
                tuple(d.shown_channels()), step, area, self.canvas.image is not None)
        if what == self._drawn:
            return
        try:
            self.planes, image = d.render(step, area)
            self.message = None
        except PlaneMissing:
            if self._req is None:
                self.refresh()
            return
        except FrameReadError as e:
            self.planes = {}
            self.message = str(e)
            x0, y0, x1, y1 = area
            image = ("indexed", np.zeros(((y1 - y0 + step - 1) // step, (x1 - x0 + step - 1) // step), np.uint8),
                     GRAY_LUT)
        self._drawn = what
        self._syncing = True
        try:
            self.canvas.set_image(to_qimage(image), self.message, step, (m.width, m.height), area)
        finally:
            self._syncing = False
        if same and main.image is not None and (self.canvas.zoom, self.canvas.offset) != (main.zoom, main.offset):
            self._sync(main, self.canvas)
        if same and self.canvas.measure != main.measure:
            self.canvas.set_measure(main.measure)

    # ---- one view for both ------------------------------------------------------------------------
    def _same_size(self):
        d, main = self.doc, self.win.doc
        return (d is not None and main is not None
                and (d.movie.width, d.movie.height) == (main.movie.width, main.movie.height))

    def _sync(self, source, target):
        """A zoom or pan of one image is made in the other (movies of the same frame size)."""
        if self._syncing or self.doc is None or not self.canvas.isVisible() or not self._same_size():
            return
        if source.image is None or target.image is None:
            return
        self._syncing = True
        try:
            target.set_view(source.zoom, source.offset, source.fitting)
        finally:
            self._syncing = False

    # ---- status ---------------------------------------------------------------------------------
    def values(self, x, y):
        """The values beside at image pixel (x, y), as the status bar shows them, or ''."""
        d = self.doc
        if d is None or not self.planes:
            return ""
        try:
            vals = {c: int(p[y, x]) for c, p in self.planes.items()}
        except IndexError:
            return ""
        names = d.channel_names()
        if d.composite:
            return ", ".join(f"{names[c] if names else f'c{c + 1}'}:{v}" for c, v in vals.items())
        (v,) = vals.values()
        return str(v)

    def status(self):
        """For the remote control: the movie beside, or None."""
        d = self.doc
        if d is None and self.opening is None:
            return None
        if d is None:
            return {"opening": self.opening}
        m = d.movie
        return {"path": getattr(m, "path", None), "name": m.name, "format": m.describe(), "width": m.width,
                "height": m.height, "frames": m.n_frames, "loading": self.loading(), "message": self.message,
                "frames_cached": int(self.win.cache.present(movie_key(m), m.n_frames).sum())}
