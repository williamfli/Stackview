"""Brightness/Contrast panel (ImageJ's B&C for 16-bit data, without Apply)."""
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPalette, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QGridLayout, QLabel, QLineEdit, QPushButton,
                               QSlider, QVBoxLayout, QWidget)

from . import hyperstack as hs
from .contrast import (UNSIGNED16_BITS, UNSIGNED16_RANGES, BrightnessContrast, clamp_limit,
                       display_histogram, fixed_range_histogram, plot_top, store_range)
from .document import FrameReadError, PlaneMissing
from .render import GRAY_LUT, index8, lut_from_color

SLIDERS = ("Minimum", "Maximum", "Brightness", "Contrast")


def fmt(v):
    return str(int(round(v)))


class HistogramPlot(QWidget):
    """The B&C histogram, labelled. Bars: the number of pixels of each value of the plane
    (ImageJ's plot: its range, below, and bins; y linear, a bar higher than twice the next
    one cut at 1.5 times it, with a break mark), the brightest pixels left out when they would
    squeeze it (contrast.plot_top; a note under it says how many). The display range's min and
    max are marked; a black line (ImageJ's) and a strip under the x axis show how each pixel
    value appears on screen: black up to min, ramping to the channel's full colour at max (the
    image's LUT).
    The marks, the line and the strip use the bars' scale (span); the line is drawn from the
    strip's colours, column by column."""
    BARS_H = 128                # the bars' height (ImageJ's plot)
    BINS_W = 256                # their least width: a pixel per bin
    STRIP_H = 7
    CUT_W = 3                   # the least width of a bar at an end of the plot (clear of the frame)

    def __init__(self, parent=None):
        super().__init__(parent)
        font = self.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        self.setFont(font)
        fh = QFontMetrics(font).height()
        self._left, self._top = fh + 2, fh + 1      # room for the y label, and the min / max labels
        self.setMinimumWidth(self._left + self.BINS_W + 2)
        self.setFixedHeight(self._top + self.BARS_H + 14 + 3 * fh)
        self.hist = None
        self.range = None           # (low, high): the pixel values at the ends of the x axis
        self.span = None            # (a, b): the values at the plot's left and right edges (the bars' scale)
        self.line = None            # (min, max): the display range
        self.note = ""              # the tooltip's first words when the plot is not the plane shown's
        self.beyond = None          # (count, highest value) of the pixels right of the x axis
        self.color = QColor(128, 128, 128)
        self.lut = GRAY_LUT         # the strip's colours (the image's LUT)
        self.cut = None             # (bin, count) of the bar cut off
        self.wide = ()              # the end bins whose bar is drawn CUT_W px wide (see set_data)
        self._top_count = 0         # the count at the top of the plot
        self._strip = None          # (key, QImage) of the strip last drawn

    def set_data(self, hist, hist_range, span, lo, hi, color, note="", beyond=None):
        """hist over hist_range, the pixel values at the ends of the x axis, drawn over span:
        the values at the plot's left and right edges (hist_range for the bins of an 'Unsigned
        16-bit range'; (low, high + 1) for ShortStatistics' bins of the values low..high, value
        v spanning v to v + 1). hist None: no plot (note says why). The display range lo..hi,
        the channel's colour (white: bars drawn gray). beyond: (count, highest value) of the
        pixels left out right of the axis (None: none)."""
        self.hist = hist
        self.range, self.span = (hist_range, span) if hist is not None else (None, None)
        self.line = (lo, hi) if hist is not None else None
        self.note = note
        self.beyond = beyond if hist is not None else None
        self.color = QColor(128, 128, 128) if tuple(color) == (255, 255, 255) else QColor(*color)
        self.lut = lut_from_color(color)
        self.cut, self.wide, self._top_count = None, (), 0
        if hist is not None and hist.max() > 0:
            top = int(hist.max())
            second = int(np.delete(hist, int(hist.argmax())).max())
            if second > 0 and top > 2 * second:     # don't let one spike flatten the rest
                self.cut = (int(hist.argmax()), top)
                top = 1.5 * second
            self._top_count = top
            # a bar in the first or last bin, cut off or with no bar beside it (e.g. a plane of a
            # single value), would be a 1 px line against the frame: it is drawn CUT_W px wide, inward
            n, k = len(hist), self.CUT_W
            cut = self.cut[0] if self.cut is not None else None
            self.wide = tuple(i for i, beside in ((0, hist[1:k]), (n - 1, hist[max(n - k, 0):n - 1]))
                              if hist[i] > 0 and (i == cut or not beside.any()))
        self.setToolTip(self._tip())
        self.update()

    def labels(self):
        """(low end, high end) of the x axis: the pixel values the histogram spans."""
        return ("", "") if self.range is None else (fmt(self.range[0]), fmt(self.range[1]))

    def _tip(self):
        if self.range is None:
            return self.note
        lo, hi = self.labels()
        tip = (f"{self.note or 'Histogram of the plane shown'}: the number of pixels (y) of each pixel value "
               f"(x, {lo} to {hi}).\n"
               f"min, max: the display range ({fmt(self.line[0])} to {fmt(self.line[1])}).\n"
               "Line and strip: brightness on screen, black up to min, full colour from max.")
        if self.cut is not None:
            tip += f"\nThe bar with a break mark is cut off: {self.cut[1]} pixels."
        if self.beyond is not None:
            tip += (f"\n{self.beyond_text()}: the x axis stops at {hi} so that they do not squeeze "
                    "the histogram to the left.")
        if self.range[0] == self.range[1]:
            tip += f"\nEvery pixel is {lo}."
        return tip

    def beyond_text(self):
        """The note under the plot when the brightest pixels are left out ("" when none is)."""
        if self.beyond is None:
            return ""
        n, top = self.beyond
        return f"Not shown: {n} brighter pixel{'' if n == 1 else 's'} (up to {fmt(top)})"

    def bars_rect(self):
        """The plot's area (bars, line, marks) in the widget, inside its frame."""
        return QRectF(self._left + 1, self._top + 1, self.width() - self._left - 2, self.BARS_H)

    def x_of(self, v):
        """The x of pixel value v on the bars' scale (the left edge of its bar)."""
        r = self.bars_rect()
        a, b = self.span
        return r.left() + (v - a) / max(b - a, 1) * r.width()

    def _strip_image(self, width):
        """A row of `width` pixels: each column drawn as on screen in the pixel value of the
        bar above it (the highest value of its bin, on the bars' scale). Returns (QImage, the
        8-bit index of each column: the line's height there)."""
        lo, hi = self.line
        a, b = int(self.span[0]), int(self.span[1])
        nb = len(self.hist)
        key = (width, lo, hi, a, b, nb, self.lut.tobytes())
        if self._strip is None or self._strip[0] != key:
            i = np.minimum(((np.arange(width) + 0.5) * nb / width).astype(np.int64), nb - 1)
            v = a - (-(i + 1) * max(b - a, 1) // nb) - 1     # bin i holds a + (i..i+1) * (b - a) / nb
            idx = index8(np.clip(v, 0, 65535).astype(np.uint16), min(lo, hi), hi)
            rgb = np.ascontiguousarray(self.lut[idx][None, :, :])
            self._strip = (key, QImage(rgb.data, width, 1, 3 * width, QImage.Format_RGB888).copy(), idx)
        return self._strip[1], self._strip[2]

    def _bar_x(self, i, x0, w, n):
        """(left, width) of bin i's bar: its bin, at least 1 px wide; a bar widened at an end of
        the plot (wide) at least CUT_W px, inward (it then stands clear of the frame)."""
        left, right = int(x0 + i * w / n), int(x0 + (i + 1) * w / n)
        width = max(1, right - left)
        if i not in self.wide or width >= self.CUT_W:
            return left, width
        return (left, self.CUT_W) if i == 0 else (right - self.CUT_W, self.CUT_W)

    def mark_labels(self):
        """The labels of the min and max marks: 'min', 'max', or, for a limit beyond an end of
        the values plotted, with an arrow pointing past that end ('< min', 'max >', 'min >',
        '< max'; None: no marks)."""
        if self.line is None:
            return None
        r = self.bars_rect()

        def label(name, x):
            return f"< {name}" if x < r.left() else f"{name} >" if x > r.right() else name
        return tuple(label(name, self.x_of(v)) for name, v in zip(("min", "max"), self.line))

    def paintEvent(self, event):
        p = QPainter(self)
        fm = p.fontMetrics()
        fh = fm.height()
        r = self.bars_rect()
        x0, y0, w, h = r.left(), r.top(), r.width(), r.height()
        p.fillRect(r, QColor(255, 255, 255))
        text = self.palette().color(QPalette.WindowText)
        p.setPen(text)
        p.save()                      # the y axis' title, along it
        p.translate(0, y0 + h / 2)
        p.rotate(-90)
        p.drawText(QRectF(-h / 2, 0, h, self._left - 1), Qt.AlignCenter, "number of pixels")
        p.restore()
        p.setClipRect(r)
        if self.hist is not None and self._top_count > 0:
            p.setPen(Qt.NoPen)
            p.setBrush(self.color)
            n = len(self.hist)
            for i, count in enumerate(self.hist):
                if count > 0:
                    bh = min(count / self._top_count, 1.0) * h
                    left, width = self._bar_x(i, x0, w, n)
                    p.drawRect(left, int(y0 + h - bh), width, int(math.ceil(bh)))
            if self.cut is not None:  # the bar cut off, and a break mark across it (clipped by the plot)
                left, width = self._bar_x(self.cut[0], x0, w, n)
                p.drawRect(left, int(y0), width, int(h))
                cx, cy = left + width / 2, y0 + 9
                band = [QPointF(cx - 5, cy + 1), QPointF(cx + 5, cy - 3), QPointF(cx + 5, cy + 1),
                        QPointF(cx - 5, cy + 5)]
                p.setBrush(QColor(255, 255, 255))
                p.drawPolygon(band)
                p.setPen(QPen(QColor(0, 0, 0), 1))
                p.drawLine(band[0], band[1])
                p.drawLine(band[3], band[2])
        marks = []
        if self.line is not None:
            lo, hi = self.line
            p.setPen(QPen(QColor(110, 110, 110), 1, Qt.DashLine))
            for v in (lo, hi):        # the display range
                x = self.x_of(v)
                if x0 <= x <= x0 + w:
                    p.drawLine(QPointF(x, y0), QPointF(x, y0 + h - 1))
                marks.append(x)
        if self.line is not None and w >= 1:
            # the line: brightness on screen, the strip's 8-bit index of each column (ImageJ's,
            # (v - min) * 256 / (max - min + 1)), black at the bottom: it never disagrees with the strip
            _, idx = self._strip_image(int(w))
            ys = (y0 + h - 1 - idx * ((h - 1) / 255.0)).tolist()
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.drawPolyline([QPointF(x0, ys[0])] + [QPointF(x0 + i + 0.5, y) for i, y in enumerate(ys)]
                           + [QPointF(x0 + w, ys[-1])])
        p.setClipping(False)
        p.setPen(QColor(0, 0, 0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r.adjusted(-1, -1, 0, 0))                # the frame, around the bars
        strip = QRectF(x0, y0 + h + 3, w, self.STRIP_H)     # each pixel value as on screen
        if self.line is not None and w >= 1:
            p.drawImage(strip, self._strip_image(int(w))[0])
        p.setPen(QColor(120, 120, 120))
        p.drawRect(strip.adjusted(-1, -1, 0, 0))
        p.setPen(text)
        if marks:
            self._mark_labels(p, fm, marks, x0, w)
        ya = strip.bottom() + 2       # the x axis: its range and title
        low, high = self.labels()
        p.drawText(QRectF(x0, ya, w, fh), Qt.AlignLeft | Qt.AlignVCenter, low)
        p.drawText(QRectF(x0, ya, w, fh), Qt.AlignRight | Qt.AlignVCenter, high)
        p.drawText(QRectF(x0, ya, w, fh), Qt.AlignCenter, "pixel value")
        if self.line is not None:     # the line's legend: a sample of it on white, as on the plot
            yl = ya + fh              # (it stays visible on a dark palette)
            sample = QRectF(x0, yl + 1, 14, fh - 2)
            p.fillRect(sample, QColor(255, 255, 255))
            p.setPen(QColor(120, 120, 120))
            p.drawRect(sample.adjusted(-1, -1, 0, 0))
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.drawLine(QPointF(x0 + 2, yl + fh - 3), QPointF(x0 + 12, yl + 3))
            p.setPen(text)
            p.drawText(QRectF(x0 + 18, yl, w - 18, fh), Qt.AlignLeft | Qt.AlignVCenter, "brightness on screen")
        if self.beyond is not None:   # the brightest pixels, right of the axis
            p.drawText(QRectF(x0, ya + 2 * fh, w, fh), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(self.beyond_text(), Qt.ElideRight, int(w)))
        p.end()

    def _mark_labels(self, p, fm, marks, x0, w):
        """The labels of the min and max marks, above the plot: 'min' ends at its mark, 'max'
        starts at its own ('< min', 'max >', ... at the edge for a limit beyond the range
        plotted); they never overlap."""
        (xa, xb), right = marks, x0 + w
        ta, tb = self.mark_labels()
        wa, wb = fm.horizontalAdvance(ta), fm.horizontalAdvance(tb)
        la = min(max(xa - wa, 0), right - wa - wb - 4)
        lb = min(max(xb, la + wa + 4), right - wb)
        p.drawText(QRectF(la, 0, wa, self._top), Qt.AlignLeft | Qt.AlignBottom, ta)
        p.drawText(QRectF(lb, 0, wb, self._top), Qt.AlignLeft | Qt.AlignBottom, tb)


class SetRangeDialog(QDialog):
    """ImageJ's "Set Display Range" dialog (the B&C Set button)."""

    def __init__(self, doc, lo, hi, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Set Display Range")
        form = QFormLayout(self)
        self.min_edit = QLineEdit(fmt(lo))
        self.max_edit = QLineEdit(fmt(hi))
        form.addRow("Minimum displayed value:", self.min_edit)
        form.addRow("Maximum displayed value:", self.max_edit)
        self.range_combo = QComboBox()
        self.range_combo.addItems(UNSIGNED16_RANGES)
        self.range_combo.setCurrentIndex(UNSIGNED16_BITS.index(doc.unsigned16))
        form.addRow("Unsigned 16-bit range:", self.range_combo)
        self.propagate = None
        if doc.composite:
            text = ("Propagate to the other channel of this image" if doc.nc == 2 else
                    f"Propagate to the other {doc.nc - 1} channels of this image")
            self.propagate = QCheckBox(text)
            form.addRow(self.propagate)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self):
        def num(edit):
            try:
                v = float(edit.text())
            except ValueError:
                return math.nan  # like ImageJ: an unparsable field makes Set do nothing
            return v if math.isfinite(v) else math.nan
        bits = UNSIGNED16_BITS[self.range_combo.currentIndex()]
        return num(self.min_edit), num(self.max_edit), bits, bool(self.propagate and self.propagate.isChecked())


class ContrastPanel(QWidget):
    range_changed = Signal()            # the image's display range changed: redraw it
    unsigned16_changed = Signal(int)    # the 'Unsigned 16-bit range' (for this session)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bc = BrightnessContrast()
        self.doc = None
        self.stats = None
        self.channel = 0                # the channel whose plane the panel describes
        self.hist = None                # the plotted histogram (set up like ImageJ's plotHistogram)
        self.hist_range = None          # (low, high): the pixel values at the ends of its x axis
        self.span = None                # (a, b): the values at the plot's edges (its bars' scale)
        self.plot_note = ""             # why the plot is not the plane shown's (see _plot_histogram)
        self.beyond = None              # (count, highest value) of the pixels right of its x axis
        self._axis = None               # (statistics, channel, top) of the plane whose axis was made last
        self._plotted = None            # (document, layout, channel) of the plane plotted last
        self._unreadable = False        # the plane described cannot be read
        self.described = None           # (channel, file frame) the enabled panel was set up for
        self._syncing = False
        self._focus_back = None         # the control that had the focus when the panel was disabled

        lay = QVBoxLayout(self)
        self.channel_label = QLabel()   # composite images: which channel the panel acts on
        self.channel_label.setAlignment(Qt.AlignHCenter)
        self.channel_label.setToolTip("To adjust another channel, click its name in the Channels Tool "
                                      "(Ctrl+Shift+Z).")
        self.channel_label.hide()
        lay.addWidget(self.channel_label)
        self.plot = HistogramPlot()
        lay.addWidget(self.plot)
        lay.addSpacing(4)

        self.sliders, self.captions = {}, {}     # captions: "Minimum: 731", "Maximum: 1272", ...
        for name in SLIDERS:
            s = QSlider(Qt.Horizontal)
            s.valueChanged.connect(lambda pos, n=name: self._slider_moved(n, pos))
            self.sliders[name] = s
            lay.addWidget(s)
            lab = QLabel(name)
            lab.setAlignment(Qt.AlignHCenter)
            lay.addWidget(lab)
            self.captions[name] = lab

        grid = QGridLayout()
        self.auto_button = QPushButton("Auto")
        self.reset_button = QPushButton("Reset")
        self.set_button = QPushButton("Set")
        self.auto_button.clicked.connect(self.auto)
        self.reset_button.clicked.connect(self.reset)
        self.set_button.clicked.connect(self.open_set_dialog)
        grid.addWidget(self.auto_button, 0, 0)
        grid.addWidget(self.reset_button, 0, 1)
        grid.addWidget(self.set_button, 1, 0, 1, 2)
        lay.addLayout(grid)
        lay.addStretch(1)
        self.set_document(None)

    def set_document(self, doc):
        self.doc = doc
        self.setup()

    def setup(self, same_plane=False):
        """Like ImageJ's setupNewImage: run for a new image, channel or plane, and when the
        user comes back from working in the image (ImageJ runs it whenever B&C is activated
        from the image window), so Auto starts over. same_plane: the plane is unchanged, so
        its statistics are reused and nothing is read.

        Right after a movie opens, a channel whose range is still the open-time Auto of the
        plane shown (doc.auto_seeds) is in the state ImageJ's B&C has after one Auto click
        on that plane: the next Auto continues the sequence.

        While the plane (or the range) of a new movie or layout, or of a channel just made
        current (the window sets the panel up for it at once), is loading, the panel is
        disabled. The plane's statistics may come later (made off the UI thread): until then
        Auto does nothing, and the plot of the channel's previous plane stays with its
        sliders' scale (see _plot_histogram); the window calls setup() again."""
        self.described = None
        loading = False
        if self.doc is not None and not same_plane:
            self.channel = self.doc.channel_index()
            self._unreadable = False
            try:
                self.stats = self.doc.known_stats()
                loading = self.channel in self.doc.pending_ranges
            except PlaneMissing:
                self.stats, loading = None, True
            except FrameReadError:   # the main window reports it; sliders span the display range
                self.stats, self._unreadable = None, True
        enabled = self.doc is not None and not loading
        self._enable(enabled)
        if not enabled:
            self.stats = self.hist = self.hist_range = self.span = self._plotted = self.beyond = None
            self.plot.set_data(None, None, None, 0, 0, (255, 255, 255))
            self._caption_values(None)
            self._show_channel()      # (the channel whose plane loads)
            return
        self.described = (self.channel, self.doc.file_frame())
        if not same_plane:
            if self._prime():
                self._plot_histogram()
                self.sync()
                return
        lo, hi = self.doc.display_range(self.channel)
        if self.stats is not None:
            self.bc.setup(self.stats.min, self.stats.max, lo, hi)
        elif self._keeps_plot():      # the previous plane's plot stays: the sliders keep its scale
            self.bc.setup(self.bc.default_min, self.bc.default_max, lo, hi)
        else:
            self.bc.setup(lo, hi, lo, hi)
        self._plot_histogram()
        self.sync()

    def describes(self, doc):
        """The panel is set up for doc's channel and plane, with these statistics: drawing that
        plane again (e.g. once another channel's plane arrived) is no new image for ImageJ's
        B&C, whose Auto sequence goes on (see setup)."""
        if doc is not self.doc or self.described is None or self.stats is None:
            return False
        try:
            return self.described == (doc.channel_index(), doc.file_frame()) and doc.known_stats() is self.stats
        except FrameReadError:
            return False

    def _enable(self, enabled):
        """Enable or disable the controls. Qt would pass the focus of a control it disables
        to the next widget in the tab chain (the Files path bar, where keys would then go):
        the panel keeps it meanwhile and hands it back when the controls are enabled again."""
        controls = list(self.sliders.values()) + [self.auto_button, self.reset_button, self.set_button]
        focus = QApplication.focusWidget()
        if not enabled and focus in controls:
            self._focus_back = focus
            self.setFocusPolicy(Qt.StrongFocus)
            self.setFocus(Qt.OtherFocusReason)
        for w in controls:
            w.setEnabled(enabled)
        if enabled and self._focus_back is not None:
            if QApplication.focusWidget() is self:      # the user has not moved it meanwhile
                self._focus_back.setFocus(Qt.OtherFocusReason)
            self._focus_back = None
            self.setFocusPolicy(Qt.NoFocus)

    def _prime(self):
        """Set up as ImageJ is after setupNewImage on the plane shown at its own min/max and
        one Auto click, if that click gives the channel's open-time range on this plane."""
        d, s = self.doc, self.stats
        if s is None or d.auto_seeds.get(self.channel) != d.file_frame():
            return False
        self.bc.setup(s.min, s.max, s.min, s.max)
        rng = self.bc.auto(s)
        return rng is not None and store_range(*rng) == d.display_range(self.channel)

    def _plot_histogram(self):
        """ImageJ's plotHistogram (run by setupNewImage and Reset): with an 'Unsigned 16-bit
        range' shown in full, the histogram over 0..2^bits; otherwise the plane's histogram
        over the slider range (defaultMin..defaultMax, which stays the data range), unlike
        ImageJ only up to plot_top when the brightest pixels would squeeze it (beyond: how
        many are left out). Sets hist, hist_range (the pixel values at the ends of the plot's
        x axis) and span (the bars' scale, on which the plot draws everything). That axis is
        made when the panel moves to a plane or channel, with the display max of the moment:
        it stays while the sliders move, on Auto and Reset, and when the user works in the
        image (setup of the same plane).

        Without the plane's statistics there is no histogram (the display range is no axis):
        while they are being made (after a z step, until they arrive), the plot of the
        previous plane of the same channel stays, so it does not flash empty at each step; an
        unreadable plane, or the first plane after a change of channel, has none."""
        d = self.doc
        self.plot_note = ""
        if self.stats is None:
            if not self._keeps_plot():
                self.hist = self.hist_range = self.span = self._plotted = self.beyond = None
                self.plot_note = ("The plane shown cannot be read: no histogram." if self._unreadable else
                                  "The histogram of the plane shown is being made.")
            else:
                self.plot_note = "Histogram of the previous plane (the plane shown's is being made)"
            return
        self._plotted = (d, d.layout_generation, self.channel)
        self.beyond = None
        bits = d.unsigned16
        if bits and d.display_range(self.channel)[1] == 2 ** bits - 1:
            self.hist_range = self.span = (0, 2 ** bits)
            self.hist = fixed_range_histogram(self.stats, bits)
            return
        lo, hi = self.bc.default_min, self.bc.default_max
        s = self.stats
        if (lo, hi) == (s.min, s.max):
            if self._axis is None or self._axis[0] is not s or self._axis[1] != self.channel:
                self._axis = (s, self.channel, plot_top(s, keep=d.display_range(self.channel)[1]))
            top = self._axis[2]
            if top < hi:
                self.beyond = (int(s.counts[top - int(s.min) + 1:].sum()), int(s.max))
                hi = top
        self.hist_range, self.span = (lo, hi), (lo, hi + 1)     # ShortStatistics' bins: value v spans v..v+1
        self.hist = display_histogram(s, lo, hi)

    def _keeps_plot(self):
        """Without the plane's statistics, the plot of the previous plane of the same channel
        stays (see _plot_histogram): none was made, or the plane is unreadable, or it was
        another channel's (or another image's)."""
        d = self.doc
        return not self._unreadable and self.hist is not None and self._plotted == (d, d.layout_generation, self.channel)

    def _show_channel(self):
        """Composite images: the channel the panel acts on, above the plot."""
        d = self.doc
        self.channel_label.setVisible(d is not None and d.composite)
        if d is not None and d.composite:
            self.channel_label.setText(f"Channel: {d.channel_label(self.channel)}")

    def _caption_values(self, rng):
        """The display range beside the Minimum and Maximum captions (rng None: names only)."""
        for name, v in zip(SLIDERS[:2], rng or (None, None)):
            self.captions[name].setText(name if v is None else f"{name}: {fmt(v)}")

    def sync(self, skip=None):
        """Show the current state: slider positions, their captions and the plot."""
        if self.doc is None:
            return
        self._syncing = True
        try:
            for name, pos in zip(SLIDERS, self.bc.positions()):
                s = self.sliders[name]
                s.setRange(0, self.bc.slider_range - 1)
                if name != skip:
                    s.setValue(pos)
        finally:
            self._syncing = False
        lo, hi = self.doc.display_range(self.channel)
        self._caption_values((lo, hi))
        color = self.doc.channels[self.doc.channel_index(self.channel)].color
        if self.doc.mode == hs.GRAYSCALE:     # ImageJ's B&C plots a Grayscale channel without its colour
            color = hs.GRAY
        self.plot.set_data(self.hist, self.hist_range, self.span, lo, hi, color, self.plot_note, self.beyond)
        self._show_channel()

    def _apply(self, rng, skip=None):
        try:
            self.doc.set_display_range(*rng, c=self.channel)
        except FrameReadError:   # (0, 0) means "reset", which needs the unreadable plane
            pass
        self.sync(skip)
        self.range_changed.emit()

    def _slider_moved(self, name, pos):
        if self._syncing or self.doc is None:
            return
        move = {"Minimum": self.bc.move_min, "Maximum": self.bc.move_max,
                "Brightness": self.bc.move_brightness, "Contrast": self.bc.move_contrast}[name]
        self._apply(move(pos), skip=name)

    def auto(self):
        if self.doc is None or self.stats is None:
            return
        rng = self.bc.auto(self.stats)
        if rng is None:
            self.reset()
        else:
            self._apply(rng)

    def reset(self):
        if self.doc is None:
            return
        try:   # while the plane of a new position loads: the plane the panel describes
            lo, hi = self.doc.reset_display_range(self.channel, shown=self.stats)
        except FrameReadError:   # unreadable (or loading, before the panel described a plane)
            return
        self.bc.reset(lo, hi)
        self._plot_histogram()
        self.sync()
        self.range_changed.emit()

    def apply_set(self, lo, hi, unsigned16=None, propagate=False):
        """Apply the Set dialog's values. Returns False when nothing was applied."""
        if self.doc is None:
            return False
        self._take_display_range()
        if unsigned16 is not None and unsigned16 != self.doc.unsigned16:
            self.doc.unsigned16 = unsigned16
            self.unsigned16_changed.emit(unsigned16)
            self.reset()                           # the typed values are replaced
            lo, hi = self.bc.min, self.bc.max
        if not (math.isfinite(lo) and math.isfinite(hi)):   # treated like NaN: do nothing
            return False
        lo, hi = clamp_limit(lo), clamp_limit(hi)  # stored limits are Java ints anyway
        if not self.bc.set_values(lo, hi):         # max < min (or NaN): do nothing
            return False
        try:
            self.doc.set_display_range(lo, hi, self.channel)
            if propagate and self.doc.composite:
                for c in range(self.doc.nc):
                    self.doc.set_display_range(lo, hi, c)
        except FrameReadError:                     # (0, 0) = reset needs the plane
            return False
        self.sync()
        self.range_changed.emit()
        return True

    def _take_display_range(self):
        """ImageJ's Set (ContrastAdjuster.setMinAndMax) first replaces the working min/max
        with the image's stored, rounded range, whether the dialog is then accepted,
        cancelled or ignored (max < min); the sliders move only when values are applied."""
        self.bc.min, self.bc.max = (float(v) for v in self.doc.display_range(self.channel))

    def open_set_dialog(self):
        if self.doc is None:
            return
        self._take_display_range()
        lo, hi = self.doc.display_range(self.channel)
        dlg = SetRangeDialog(self.doc, lo, hi, self)
        if dlg.exec() == QDialog.Accepted:
            self.apply_set(*dlg.values())
