"""The open image: movie + plane layout (plain stack or hyperstack) + display settings.

Planes are never copied or reordered: `frame_map[k]` is the file frame shown at
canonical (czt-ordered, c fastest) plane k. Positions here are 0-based.

The planes of the current position are held, so redrawing it (a contrast change, another
channel of a composite) reads nothing from the file again. A document made with
reader=None (the app's) never reads: the window's loader reads planes in the background and
hands them over with hold(); until then plane() raises PlaneMissing, and display ranges that
need a plane (the open-time Auto, a (0, 0) limit) wait in pending_ranges.
"""
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from . import hyperstack as hs
from .contrast import auto_adjust, fixed_range, plane_stats, store_range
from .render import GRAY_LUT, composite_sum, index8, lut_from_color

AUTO_SEARCH = 8                 # open-time Auto: z tried on either side of a middle plane without data
AUTO_RETRIES = 3                # ... times a middle plane the share did not deliver is read again


def _outward(centre, n, count):
    """centre, centre + 1, centre - 1, centre + 2, ... within 0..n-1: the first `count`."""
    count = max(1, min(int(count), n))
    d = np.arange(1, count + 1)
    seq = np.concatenate(([centre], np.stack((centre + d, centre - d), axis=1).ravel()))
    return seq[(seq >= 0) & (seq < n)][:count]


def prefetch_order(frame_map, nc, nz, nt, z, t, limit=None, first=None):
    """File frames (array) nearest the position (z, t) first: all channels of a z step
    together, z distance 0, +1, -1, +2, ... at t, then the other time points by distance
    (t + 1, t - 1, ...); the first `limit` of them. first: channels drawn (not all of them),
    whose frames come first, in that order; then the other channels'. Costs O(limit)."""
    n = len(frame_map)
    limit = n if not limit else min(int(limit), n)
    groups = [np.arange(nc)]
    if first is not None and 0 < len(first) < nc:
        groups = [np.asarray(first, np.int64), np.setdiff1d(np.arange(nc), first)]
    parts, left = [], limit
    for chans in groups:
        if left <= 0:
            break
        zs = _outward(z, nz, -(-left // len(chans)))
        ts = _outward(t, nt, -(-left // (len(chans) * len(zs))))
        k = (ts[:, None, None] * (nc * nz) + zs[None, :, None] * nc + chans[None, None, :]).ravel()[:left]
        parts.append(k)
        left -= len(k)
    return frame_map[np.concatenate(parts)]


class FrameReadError(Exception):
    """A frame of the movie could not be read (damaged chunk, file or store gone, ...)."""

    def __init__(self, frame, error):
        super().__init__(f"Frame {frame + 1} could not be read: {error}")
        self.frame = frame


class PlaneMissing(FrameReadError):
    """The plane is not loaded yet (a document without a reader reads nothing itself)."""

    def __init__(self, frame):
        Exception.__init__(self, f"Frame {frame + 1} is not loaded yet")
        self.frame = frame


@dataclass
class Channel:
    color: tuple
    lo: float
    hi: float


class Document:
    def __init__(self, movie, unsigned16=0, reader="movie"):
        """reader(i) -> plane reads a missing plane synchronously (default: movie.frame, and
        the range is plane 1's min/max as in v1); reader=None: see the module docstring."""
        if movie.n_frames < 1:
            raise ValueError(f"{movie.name} contains no frames.")
        self.movie = movie
        self.unsigned16 = unsigned16      # 'Unsigned 16-bit range' bits; 0 = Automatic
        self.frame_map = np.arange(movie.n_frames, dtype=np.int64)
        self.nc, self.nz, self.nt = 1, movie.n_frames, 1
        self.hyperstack = False
        self.mode = hs.GRAYSCALE
        self.active = [True]              # channels ticked (ImageJ's active channels), see shown_channels
        self.order = 0                    # Order of the last Stack to Hyperstack
        self.stack_dims = None            # (c, z, t) of the hyperstack this stack came from
        self.c = self.z = self.t = 0
        self.reader = movie.frame if reader == "movie" else reader
        self._held = {}                   # file frame -> plane, for the current position
        self._stats = {}                  # file frame -> B&C statistics of a held plane
        self._errors = {}                 # file frame -> why it could not be read
        self.pending_ranges = {}          # channel -> ("auto" | "minmax" | "first", file frame)
        self.auto_seeds = {}              # channel -> file frame its open-time Auto used
        self._auto_why = {}               # channel -> why its open-time Auto left the middle plane
        self.retry_due = set()            # middle planes to read again after a pause (see retry_reads)
        self.retries = {}                 # file frame -> times read again so far
        self.user_range = False           # the user set a display range (B&C, preset limits)
        self.frame_names = None           # the file's colours: frame f is frame_names[f % k]
        self._names_map = None            # ... or, set: the frame map they name the channels of (apply_layout)
        self.auto_layout = None           # the layout detected at open, until another conversion
        self.layout_generation = 0        # counts Stack to Hyperstack / Hyperstack to Stack
        if self.uses_fixed_range:
            lo, hi = fixed_range(unsigned16)
        elif self.reader is None:         # until the window sets the open-time ranges
            lo, hi = 0, int(np.iinfo(movie.dtype).max)
        else:
            try:
                lo, hi = self.plane_min_max(self.plane())
            except FrameReadError:        # shown when drawn; the full range until Reset
                lo, hi = 0, int(np.iinfo(movie.dtype).max)
        self.channels = [Channel(hs.GRAY, lo, hi)]

    # ---- layout -------------------------------------------------------------------
    @property
    def n_planes(self):
        return len(self.frame_map)

    @property
    def composite(self):
        """Several channels (an ImageJ CompositeImage): per-channel LUTs and ranges."""
        return self.nc > 1

    @property
    def uses_fixed_range(self):
        return self.unsigned16 != 0

    @property
    def remapped(self):
        return not np.array_equal(self.frame_map, np.arange(self.n_planes))

    def plane_index(self, c=None, z=None, t=None):
        c = self.c if c is None else min(max(c, 0), self.nc - 1)
        z = self.z if z is None else min(max(z, 0), self.nz - 1)
        t = self.t if t is None else min(max(t, 0), self.nt - 1)
        return c + z * self.nc + t * self.nc * self.nz

    def file_frame(self, c=None, z=None, t=None):
        return int(self.frame_map[self.plane_index(c, z, t)])

    def plane(self, c=None):
        """The plane of channel c (default: current) at the current z, t.
        Raises FrameReadError when the movie cannot deliver it (PlaneMissing: not yet)."""
        return self._frame(self.file_frame(c=c))

    def _frame(self, i):
        p = self._held.get(i)
        if p is not None:
            return p
        if i in self._errors:
            raise FrameReadError(i, self._errors[i])
        if self.reader is None:
            raise PlaneMissing(i)
        try:
            p = self.reader(i)
        except Exception as e:  # zarr/blosc/OS errors of every kind
            raise FrameReadError(i, e) from e
        self.hold({i: p})
        return p

    def needed_frames(self, view=False):
        """File frames the current position needs: the planes drawn (the current channel's
        first) and those of display ranges waiting for a plane. view: only what drawing the
        position needs, i.e. not the planes of the ranges of channels not drawn (the
        open-time Auto of every channel)."""
        shown = self.shown_channels()
        frames = [self.file_frame()] + [self.file_frame(c=k) for k in shown]
        frames += [f for i, (_, f) in self.pending_ranges.items() if not view or i in shown]
        return list(dict.fromkeys(frames))

    def missing_frames(self, view=False):
        """Needed frames neither held nor known to be unreadable."""
        return [f for f in self.needed_frames(view) if f not in self._held and f not in self._errors]

    def hold(self, planes, errors=None, stats=None):
        """Keep these planes ({file frame: array}), their B&C statistics (optional) and read
        errors ({file frame: error}, added to the known ones, so a frame found unreadable is
        not asked for again while it is needed). Only frames the current position needs are
        kept, so a position shown again later is read again."""
        keep = set(self.needed_frames())
        self._held = {f: a for f, a in self._held.items() if f in keep}
        self._held.update((f, a) for f, a in planes.items() if f in keep)
        self._stats = {f: s for f, s in self._stats.items() if f in self._held}
        self._stats.update((f, s) for f, s in (stats or {}).items() if f in self._held and s is not None)
        errors = {**self._errors, **(errors or {})}
        self._errors = {f: e for f, e in errors.items() if f in keep and f not in self._held}

    def forget(self):
        """Drop the held planes, statistics and read errors (the file changed on disk)."""
        self._held, self._stats, self._errors = {}, {}, {}

    def held(self):
        """{file frame: (plane, statistics or None)} of the planes held now."""
        return {f: (a, self._stats.get(f)) for f, a in self._held.items()}

    def frame_stats(self, i):
        """ImageJ statistics of held file frame i (computed by the loader when it read it
        for a request, else here, once)."""
        st = self._stats.get(i)
        if st is None:
            st = plane_stats(self._frame(i))
            if i in self._held:
                self._stats[i] = st
        return st

    def plane_stats(self):
        """ImageJ statistics of the current plane."""
        return self.frame_stats(self.file_frame())

    def known_stats(self):
        """Statistics of the current plane if known yet, else None: the window has them made
        on a loader thread once the plane is drawn (a document that reads for itself makes
        them here). Raises like plane()."""
        i = self.file_frame()
        self._frame(i)
        return self.frame_stats(i) if self.reader is not None else self._stats.get(i)

    def add_stats(self, i, stats):
        """Statistics of held file frame i, made elsewhere."""
        if i in self._held and stats is not None:
            self._stats[i] = stats

    def pending_stats(self, view=False):
        """Planes of the display ranges still to set (pending_ranges; view: of the channels
        drawn) whose statistics are not known yet (unreadable ones excepted)."""
        shown = self.shown_channels()
        return list(dict.fromkeys(f for i, (_, f) in self.pending_ranges.items()
                                  if (not view or i in shown) and f not in self._stats and f not in self._errors))

    def drawn_pending(self):
        """Whether a channel drawn still waits for its display range."""
        return any(i in self.pending_ranges for i in self.shown_channels())

    def set_position(self, c=None, z=None, t=None):
        """Returns (channel_changed, plane_changed). The current channel is always drawn
        (see _fix_active): in Composite mode, a channel that becomes current is ticked (unlike
        ImageJ, whose c slider may stand on a channel not drawn)."""
        old_c, old_plane = self.c, self.plane_index()
        if c is not None:
            self.c = min(max(int(c), 0), self.nc - 1)
        if z is not None:
            self.z = min(max(int(z), 0), self.nz - 1)
        if t is not None:
            self.t = min(max(int(t), 0), self.nt - 1)
        self._fix_active()
        return self.c != old_c, self.plane_index() != old_plane

    def set_plane(self, k):
        """Position from a canonical plane index (plain stack slider)."""
        k = min(max(int(k), 0), self.n_planes - 1)
        return self.set_position(k % self.nc, (k // self.nc) % self.nz, k // (self.nc * self.nz))

    def to_hyperstack(self, c, z, t, order=0, mode=hs.COLOR, from_file=False):
        """Image > Hyperstacks > Stack to Hyperstack. Raises HyperstackError.
        Like ImageJ, the order applies to the planes as currently shown, so converting a
        reordered image composes the orders; from_file=True (a saved preset, which
        describes the file's layout) applies it to the file's own frame order instead."""
        hs.check_dims(self.n_planes, c, z, t)
        order, mode = hs.order_index(order), hs.mode_index(mode)
        base = np.arange(self.n_planes, dtype=np.int64) if from_file else self.frame_map
        new_map = base[hs.reorder_map(order, c, z, t)]
        if self.composite:  # like ImageJ: existing LUTs kept, new channels copy channel 1
            channels = [replace(self.channels[i if i < self.nc else 0]) for i in range(c)]
        else:  # every channel starts with the source's current display range
            lo, hi = self.display_range()
            colors = [hs.channel_color(i) for i in range(c)] if c > 1 else [hs.GRAY]
            channels = [Channel(col, lo, hi) for col in colors]
        self.frame_map = new_map
        self.nc, self.nz, self.nt = c, z, t
        self.stack_dims = None
        self.channels = channels
        self.hyperstack = True
        self.order = order
        self.mode = hs.effective_mode(mode, c) if c > 1 else hs.GRAYSCALE
        self.active = [True] * c          # a new CompositeImage: every channel active
        self.c = self.z = self.t = 0
        self._fix_active()
        self.auto_layout = None
        self._layout_changed()

    def to_stack(self):
        """Hyperstack to Stack: planes keep their czt order; display becomes gray. Like
        ImageJ, a composite image comes back at slice 1; a one-channel hyperstack keeps
        its plane."""
        if not self.hyperstack and not self.composite:
            return False
        k = 0 if self.composite else self.plane_index()
        lo, hi = self.display_range()
        self.stack_dims = (self.nc, self.nz, self.nt)   # ImageJ keeps them (see proposed_dims)
        self.nc, self.nz, self.nt = 1, self.n_planes, 1
        self.channels = [Channel(hs.GRAY, lo, hi)]
        self.hyperstack = False
        self.mode = hs.GRAYSCALE
        self.active = [True]
        self.c = self.t = 0
        self.z = k
        self._layout_changed()
        return True

    def _layout_changed(self):
        self.layout_generation += 1
        self.auto_seeds, self._auto_why = {}, {}
        self.pending_ranges = {}
        self.retry_due, self.retries = set(), {}

    def proposed_dims(self):
        """The (c, z, t) that Stack to Hyperstack proposes. Like ImageJ, a hyperstack turned
        back into a stack keeps its dimensions, and the dialog offers them again."""
        return self.stack_dims or (self.nc, self.nz, self.nt)

    def apply_layout(self, lay, position=None, keep_plane=None):
        """Show the layout detected at open (layout.Layout): a Composite hyperstack in the
        file's order (ImageJ's default colours), at `position` (c, z, t), else at plane
        `keep_plane`, else at the middle z (plain stack: the middle plane)."""
        if lay.is_hyperstack:
            self.to_hyperstack(lay.c, lay.z, lay.t, lay.order, hs.COMPOSITE, from_file=True)
            self.auto_layout = lay
            if lay.colors and len(lay.colors) == self.nc:
                for ch, colour in zip(self.channels, lay.colors):
                    ch.color = tuple(colour)
            if lay.shown is not None and self.composite:
                self.active = [i in lay.shown for i in range(self.nc)]
                self.c = next((i for i, on in enumerate(self.active) if on), 0)
                self._fix_active()
        self.frame_names = tuple(lay.names) if lay.names else None
        # (a file whose channels are not the fastest dimension: the names hold for this map)
        self._names_map = self.frame_map.copy() if lay.names and lay.order else None
        if position is not None:
            self.set_position(*position)
        elif keep_plane is not None:
            self.set_plane(keep_plane)
        else:
            self.set_position(self.c if lay.shown is not None and lay.is_hyperstack else 0, self.nz // 2, 0)

    def channel_names(self):
        """Names of the channels (e.g. ['750', '647', '488']) while they are the file's
        colours in its own order (any c = k split in xyczt order), else None."""
        names = self.frame_names
        if not names or self.nc != len(names):
            return None
        if getattr(self, "_names_map", None) is not None:
            return list(names) if np.array_equal(self.frame_map, self._names_map) else None
        if not (self.frame_map.reshape(-1, self.nc) % self.nc == np.arange(self.nc)).all():
            return None
        return list(names)

    def channel_label(self, i):
        names = self.channel_names()
        return names[i] if names else f"C{i + 1}"

    def auto_layout_preset(self):
        """The detected layout as a preset (what Stack to Hyperstack proposes)."""
        lay = self.auto_layout
        return {"channels": lay.c, "slices": "auto" if lay.t == 1 else lay.z,
                "frames": 1 if lay.t == 1 else "auto", "order": hs.ORDERS[0], "mode": "Composite"}

    def prefetch_plan(self, limit=None):
        """prefetch_order at the current position, the channels drawn first, as a function
        for the loader to call (it makes the plan on its own thread)."""
        return partial(prefetch_order, self.frame_map, self.nc, self.nz, self.nt, self.z, self.t, limit,
                       self.shown_channels())

    # ---- display ranges -------------------------------------------------------------
    def channel_index(self, c=None):
        return (self.c if c is None else c) if self.composite else 0

    def display_range(self, c=None):
        ch = self.channels[self.channel_index(c)]
        return ch.lo, ch.hi

    def set_display_range(self, lo, hi, c=None):
        """Store a display range (rounded to ints); (0, 0) means the plane's min/max (set
        when the plane arrives if it is not loaded yet)."""
        i = self.channel_index(c)
        self.auto_seeds.pop(i, None)
        self.pending_ranges.pop(i, None)
        self.user_range = True
        if lo == 0 and hi == 0:
            f = self.file_frame(c=i)
            try:
                lo, hi = self.plane_min_max(self._frame(f))
            except PlaneMissing:
                self.pending_ranges[i] = ("minmax", f)
                return self.display_range(i)
        else:
            lo, hi = store_range(lo, hi)
        self.channels[i].lo, self.channels[i].hi = lo, hi
        return lo, hi

    def reset_display_range(self, c=None, shown=None):
        """ImagePlus/CompositeImage.resetDisplayRange; returns the channel's range (default:
        the current one). With a fixed 16-bit range every channel is reset, otherwise only
        that one, to the min/max of its current plane; while that plane is still loading, to
        those of `shown` (the statistics of the plane on screen), if given."""
        self.user_range = True
        if self.uses_fixed_range:
            lo, hi = fixed_range(self.unsigned16)
            for ch in self.channels:
                ch.lo, ch.hi = lo, hi
            self.auto_seeds, self.pending_ranges = {}, {}
            return lo, hi
        i = self.channel_index(c)
        try:
            lo, hi = self.plane_min_max(self.plane(c=i))
        except PlaneMissing:
            if shown is None:
                raise
            lo, hi = int(shown.min), int(shown.max)
        self.auto_seeds.pop(i, None)
        self.pending_ranges.pop(i, None)
        self.channels[i].lo, self.channels[i].hi = lo, hi
        return lo, hi

    def plane_min_max(self, plane):
        return int(plane.min()), int(plane.max())

    def start_auto_ranges(self):
        """At open: each channel's range becomes ImageJ's first Auto click on its plane at
        the middle z (t = 1; plain stack: the middle plane), once that plane is loaded (see
        resolve_pending_ranges). A fixed 'Unsigned 16-bit range' wins: no Auto then."""
        self.auto_seeds, self._auto_why = {}, {}
        self.retry_due, self.retries = set(), {}
        if self.uses_fixed_range:
            self.pending_ranges = {}
            return
        self.pending_ranges = {i: ("auto", self.auto_frames(i)[0]) for i in range(self.nc)}

    def auto_frames(self, i):
        """The planes of channel i tried in turn for its open-time Auto: the one at the middle
        z, then the nearest z below and above, up to AUTO_SEARCH away (a chunk missing from a
        zarr store reads as one constant value: no data to set a contrast from)."""
        return [self.file_frame(c=i, z=z, t=0) for z in self._auto_zs()]

    def _auto_zs(self):
        mz = self.nz // 2
        return [mz] + [z for d in range(1, AUTO_SEARCH + 1) for z in (mz - d, mz + d) if 0 <= z < self.nz]

    def resolve_pending_ranges(self):
        """Set the ranges whose planes are now loaded (or unreadable). Returns notes for the
        status bar. An open-time Auto that set a range leaves a seed: the B&C panel then
        continues ImageJ's Auto sequence on that plane (see auto_seeds). An open-time Auto
        whose plane holds no data or cannot be read moves on to the next plane of
        auto_frames (pending again until that one is loaded), with a note saying so; when
        none is usable, the channel gets v1's range ("first": frame 1's min/max) and a note.
        A middle plane that could not be read for a reason that may pass (the share did not
        answer) is first read again, up to AUTO_RETRIES times, after a pause (retry_due, see
        retry_reads)."""
        notes = []
        full = (0, int(np.iinfo(self.movie.dtype).max))
        for i in list(self.pending_ranges):
            while i in self.pending_ranges:
                kind, f = self.pending_ranges[i]
                try:
                    s = self.frame_stats(f)
                    why = None if s.min < s.max else f"frame {f + 1} holds no data"
                except PlaneMissing:
                    break
                except FrameReadError as e:
                    if kind == "auto" and self._retry_later(i, f):
                        break
                    s, why = None, str(e)
                if kind == "auto" and why is not None:
                    self._auto_failed(i, f, why, notes)
                    continue
                del self.pending_ranges[i]
                ch = self.channels[i]
                if kind == "auto":
                    _, rng = auto_adjust(s, 0)         # threshold 5000: ImageJ's first click
                    if rng is None:                    # nothing qualifies: Auto resets, as in ImageJ
                        ch.lo, ch.hi = int(s.min), int(s.max)
                    else:
                        ch.lo, ch.hi = store_range(*rng)
                        self.auto_seeds[i] = f
                    if i in self._auto_why:            # not from the middle plane
                        notes.append(f"Contrast{self._for(i)} from {self._where(i, f)}: {self._auto_why.pop(i)}.")
                elif kind == "first":                  # v1: frame 1's min/max, else the full range
                    ch.lo, ch.hi = (int(s.min), int(s.max)) if why is None else full
                elif s is not None:                    # "minmax" (a (0, 0) limit); unreadable: unchanged
                    ch.lo, ch.hi = int(s.min), int(s.max)
        return notes

    def _auto_failed(self, i, f, why, notes):
        """Channel i's open-time Auto cannot use frame f (why): the next plane of
        auto_frames, else v1's range for the channel and a note giving the first reason."""
        self._auto_why.setdefault(i, why)
        tried = self.auto_frames(i)
        k = tried.index(f) + 1 if f in tried else len(tried)
        if k < len(tried):
            self.pending_ranges[i] = ("auto", tried[k])
            return
        notes.append(f"No automatic contrast{self._for(i)}: {self._auto_why.pop(i)}.")
        self.pending_ranges[i] = ("first", 0)

    def _retry_later(self, i, f):
        """Whether channel i's open-time Auto waits to read frame f again: only its middle
        plane, after an error that may pass (a share that did not answer), AUTO_RETRIES times."""
        e = self._errors.get(f)
        if (self.reader is not None or self.retries.get(f, 0) >= AUTO_RETRIES or f != self.auto_frames(i)[0]
                or not (isinstance(e, OSError) or getattr(e, "movie_gone", False))):
            return False
        self.retry_due.add(f)
        return True

    def retry_reads(self):
        """Forget the read errors of the planes in retry_due, so that they are read again."""
        for f in self.retry_due:
            self._errors.pop(f, None)
            self.retries[f] = self.retries.get(f, 0) + 1
        self.retry_due = set()

    def _for(self, i):
        return f" for {self.channel_label(i)}" if self.composite else ""

    def _where(self, i, f):
        """'z 20' (1-based) of channel i's auto_frames plane f; 'plane 91' in a plain stack."""
        z = self._auto_zs()[self.auto_frames(i).index(f)]
        return f"z {z + 1}" if self.hyperstack else f"plane {z + 1}"

    # ---- display mode and channels drawn (the Channels tool) ------------------------------
    def set_mode(self, mode):
        """The display mode (CompositeImage.setMode; stackctl --mode, Stack to Hyperstack):
        Composite draws the active (ticked) channels, Color the current channel in its colour,
        Grayscale in gray. As in ImageJ, entering Composite from another mode makes every
        channel active, Composite with more than 8 channels is Color, and in Color/Grayscale
        the current channel is the one active channel. Returns whether the mode changed (only
        images of several channels have modes)."""
        mode = hs.effective_mode(hs.mode_index(mode), self.nc)
        if not self.composite or mode == self.mode:
            return False
        self.mode = mode
        self.active = [True] * self.nc
        self._fix_active()
        return True

    def _to_composite(self):
        """Color/Grayscale become the equivalent Composite: the channel shown, ticked alone (a
        click in the Channels tool does this first). False for an image that has no Composite
        (one channel, or more than 8: always Color, as in ImageJ)."""
        if not self.composite or hs.effective_mode(hs.COMPOSITE, self.nc) != hs.COMPOSITE:
            return False
        if self.mode != hs.COMPOSITE:
            self.mode = hs.COMPOSITE
            self.active = [k == self.c for k in range(self.nc)]
        return True

    def _tool_change(self, i, change):
        """Apply a Channels tool click on channel i (change(), after Color/Grayscale became
        Composite); returns (channel_changed, drawing_changed): the current channel, and the
        mode or channels drawn."""
        if not self.composite or not 0 <= i < self.nc:
            return False, False
        old_c, old = self.c, (self.mode, self.shown_channels())
        if self._to_composite():
            change()
        else:                                 # more than 8 channels (Color): a click picks the channel
            self.c = i
        self._fix_active()
        return self.c != old_c, (self.mode, self.shown_channels()) != old

    def set_channel_active(self, i, on):
        """A channel's checkbox in the Channels tool: channel i ticked (drawn) or not. The
        current channel stays, unless it is unticked: then the nearest ticked channel becomes
        current (the lower on a tie; B&C acts on a channel on screen). Unlike ImageJ, the last
        channel ticked stays (ImageJ draws a black image). Color/Grayscale first become the
        equivalent Composite (_to_composite). Returns (channel_changed, drawing_changed)."""
        def change():
            if on:
                self.active[i] = True
            elif sum(self.active) > 1:
                self.active[i] = False
                if i == self.c:
                    self.c = min((k for k in range(self.nc) if self.active[k]), key=lambda k: (abs(k - i), k))
        return self._tool_change(i, change)

    def select_channel(self, i):
        """A click on a channel's name in the Channels tool: channel i becomes current (B&C acts
        on it), and is ticked if it was not (a channel adjusted is always on screen). Returns
        (channel_changed, drawing_changed)."""
        def change():
            self.c = i
        return self._tool_change(i, change)

    def solo_channel(self, i):
        """A double-click on a channel's name in the Channels tool: channel i alone (current,
        the others unticked); on the name of the channel shown alone, every channel again (i
        stays current). Returns (channel_changed, drawing_changed)."""
        def change():
            alone = [k == i for k in range(self.nc)]
            self.active = [True] * self.nc if self.active == alone else alone
            self.c = i
        return self._tool_change(i, change)

    def set_active_channels(self, channels):
        """Draw exactly these channels (0-based) in Composite mode (the current channel moves
        to the nearest of them if it is not one); in Color/Grayscale the first becomes the
        current channel. Returns (channel_changed, drawing_changed); an empty or invalid list
        changes nothing."""
        chans = [int(i) for i in channels]
        if not self.composite or not chans or not all(0 <= i < self.nc for i in chans):
            return False, False
        old_c, old = self.c, self.shown_channels()
        if self.mode == hs.COMPOSITE:
            self.active = [k in chans for k in range(self.nc)]
            if self.c not in chans:
                self.c = min(chans, key=lambda k: (abs(k - old_c), k))
        else:
            self.c = chans[0]
        self._fix_active()
        return self.c != old_c, self.shown_channels() != old

    def display_state(self):
        """(channels, mode, active channels, current channel): what the next movie with as
        many channels keeps."""
        return self.nc, self.mode, tuple(self.active), self.c

    def set_display(self, state, c=None):
        """Take another image's display_state() if this one has as many channels (several);
        c: keep this current channel instead of the state's. Returns whether it applied."""
        nc, mode, active, current = state
        if not self.composite or nc != self.nc:
            return False
        self.mode = hs.effective_mode(mode, nc)
        self.active = list(active)
        self.c = current if c is None else c
        self._fix_active()
        return True

    def _fix_active(self):
        """In Color/Grayscale mode the active channels are just the current one (ImageJ's
        active channels in those modes); in Composite the current channel is always ticked
        (B&C acts on a channel on screen)."""
        if len(self.active) != self.nc:
            self.active = [True] * self.nc
        if self.composite and self.mode != hs.COMPOSITE:
            self.active = [k == self.c for k in range(self.nc)]
        else:
            self.active[self.channel_index()] = True

    # ---- rendering --------------------------------------------------------------------
    def shown_channels(self):
        """Channels drawn: in Composite mode the ticked (active) ones, the current one among
        them (see _fix_active), else the current one."""
        if self.composite and self.mode == hs.COMPOSITE:
            return [k for k in range(self.nc) if self.active[k]]
        return [self.channel_index()]

    def render(self, step=1, area=None):
        """Returns (planes, image): planes {channel: array} that were drawn (full size), and
        either ('indexed', idx8, lut) or ('rgb', rgb) for the current position: the part
        area = (x0, y0, x1, y1) of the frame (default: all of it; the window shows no more),
        every step-th pixel in x and y (a zoomed-out view shows no more than that)."""
        planes = {i: self.plane(c=i) for i in self.shown_channels()}
        x0, y0, x1, y1 = area if area is not None else (0, 0, self.movie.width, self.movie.height)
        drawn = {i: p[y0:y1:step, x0:x1:step] for i, p in planes.items()}
        if self.composite and self.mode == hs.COMPOSITE:
            chans = [self.channels[i] for i in drawn]
            rgb = composite_sum(list(drawn.values()), [(ch.lo, ch.hi) for ch in chans],
                                [ch.color for ch in chans])
            return planes, ("rgb", rgb)
        (i, plane), = drawn.items()
        ch = self.channels[i]
        lut = GRAY_LUT if self.mode == hs.GRAYSCALE else lut_from_color(ch.color)
        return planes, ("indexed", index8(plane, ch.lo, ch.hi), lut)
