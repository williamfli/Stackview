"""Channels tool (ImageJ's Image > Color > Channels Tool): one row per channel (at most 8, as
in ImageJ), a checkbox, the channel's colour and its name.

What is ticked is drawn, each channel in its colour, added (Composite). The current channel
(the one B&C acts on, ImageJ's c) is the highlighted row, its name in bold: a click on a
channel's name makes it current, ticking it if it was not (a channel adjusted is always on
screen); a double-click on a name shows that channel alone, and on the name of the channel
shown alone every channel again. A box only ticks and unticks, also clicked twice quickly (on
the current channel's box, two quick clicks leave it current). The Color and Grayscale modes
(Stack to Hyperstack, presets, stackctl) show the one channel drawn ticked (in Grayscale with a
gray swatch); a click in the tool first turns them into the equivalent Composite (that channel
alone), then acts (Document._tool_change). An image of more than 8 channels is always Color: a
click picks the channel shown.

Its controls never take the keyboard focus: after a click the arrow keys still step the
image's sliders (ImageJ passes the tool's keys to the image the same way)."""
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from . import hyperstack as hs

MAX_BOXES = hs.MAX_CHANNELS     # ImageJ shows at most 8 channel checkboxes
GRAY_SWATCH = (128, 128, 128)   # the swatch of a channel drawn in Grayscale (gray as B&C's bars)


def swatch(color):
    pm = QPixmap(12, 12)
    pm.fill(QColor(*color))
    return pm


class ChannelRow(QWidget):
    """A channel's row: its checkbox, colour and name. A click and a double-click on the row
    outside the box (the name) are the panel's (pressed, double_clicked); the box is a plain
    checkbox, which notes whether its click is the second of a double-click (second_click)."""
    pressed = Signal()
    double_clicked = Signal()

    def __init__(self, text, color=None, one_at_a_time=False, parent=None):
        super().__init__(parent)
        self.current = False
        self.second_click = False   # the box's last press was the second of a double-click
        self.swatch_color = None    # (r, g, b) of the swatch
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 3, 4, 3)
        self.box = QCheckBox()
        self.box.setFocusPolicy(Qt.NoFocus)
        self.box.setCursor(Qt.ArrowCursor)         # (the hand is the name's: see ChannelsPanel.sync)
        self.box_tip = f"Draw {text}"
        self.box.setAccessibleName(text)
        self.box.installEventFilter(self)
        lay.addWidget(self.box)
        self.swatch = QLabel()
        if color is not None:
            self.set_swatch(color)
        self.name = QLabel(text)
        for w in (self.swatch, self.name):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)     # clicks there are the row's
        lay.addWidget(self.swatch)
        lay.addWidget(self.name, 1)
        if one_at_a_time:           # more than 8 channels: always Color
            self.tip = f"Click: show {text} (one channel at a time; B&C adjusts it)."
        else:
            self.tip = (f"Click: B&C adjusts {text} (ticked if it was not).\n"
                        f"Double-click: {text} alone; on the channel shown alone: all channels.")

    def set_swatch(self, color):
        if tuple(color) != self.swatch_color:
            self.swatch_color = tuple(color)
            self.swatch.setPixmap(swatch(color))

    def eventFilter(self, obj, event):
        """Note whether the box's click is the second of a double-click (Qt delivers its press,
        then the double-click, then the release: the box still toggles once per click)."""
        if obj is self.box and event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            self.second_click = event.type() == QEvent.MouseButtonDblClick
        return False

    def set_current(self, current):
        if current != self.current:
            self.current = current
            font = self.name.font()
            font.setBold(current)
            self.name.setFont(font)
            self.update()

    def paintEvent(self, event):
        if self.current:
            p = QPainter(self)
            color = QColor(self.palette().color(QPalette.Highlight))
            color.setAlpha(60)
            p.fillRect(self.rect(), color)
            p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.pressed.emit()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit()
        event.accept()


class ChannelsPanel(QWidget):
    changed = Signal(bool)      # the mode, the channels drawn or the current channel changed (True: the latter)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.doc = None
        self.rows = []
        self.boxes = []             # the rows' checkboxes
        self._labels = None         # (labels, colours, more than 8 channels) the rows were made for
        self._unticked = None       # the channel whose box the last click unticked while it was current
        self.box_layout = QVBoxLayout(self)
        self.box_layout.setSpacing(0)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.set_document(None)

    def set_document(self, doc):
        self.doc = doc
        self.sync()

    def sync(self):
        """Show the document's channels drawn and current channel; disabled without several
        channels. In Grayscale the channel drawn has a gray swatch, as on screen."""
        d = self.doc
        n = min(d.nc, MAX_BOXES) if d is not None else 0
        labels = tuple(d.channel_label(i) for i in range(n)) if d is not None else ()
        colors = tuple(tuple(d.channels[i].color) for i in range(n)) if d is not None and d.composite else ()
        many = d is not None and d.nc > MAX_BOXES
        if (labels, colors, many) != self._labels:
            self._make_rows(labels, colors, many)
        enabled = d is not None and d.composite
        for i, row in enumerate(self.rows):
            row.setEnabled(enabled)
            row.box.setChecked(not enabled or d.active[i])
            row.set_current(enabled and i == d.c)
            gray = enabled and d.mode == hs.GRAYSCALE and d.active[i]
            if colors:
                row.set_swatch(GRAY_SWATCH if gray else colors[i])
            if not enabled:         # one channel: no clicks to offer (Qt shows a disabled row's tooltip)
                tip = "One channel: nothing to choose."
            elif gray:              # (more than 8 channels: no Composite, a click stays in Grayscale)
                tip = row.tip + "\nIn gray (Grayscale: set by Stack to Hyperstack, a preset or stackctl)" + (
                    "." if many else f"; a click here shows {row.name.text()} in its colour.")
            else:
                tip = row.tip
            if row.toolTip() != tip:
                row.setToolTip(tip)
                row.box.setToolTip(row.box_tip if enabled else "")
                if enabled:         # the name is what picks B&C's channel
                    row.setCursor(Qt.PointingHandCursor)
                else:
                    row.unsetCursor()

    def _make_rows(self, labels, colors, many):
        self._labels = (labels, colors, many)
        for row in self.rows:
            self.box_layout.removeWidget(row)
            row.deleteLater()
        self.rows, self.boxes = [], []
        for i, text in enumerate(labels):
            row = ChannelRow(text, colors[i] if i < len(colors) else None, many)
            row.box.clicked.connect(lambda on, i=i: self._box_clicked(i, on))
            row.pressed.connect(lambda i=i: self._act(lambda d: d.select_channel(i)))
            row.double_clicked.connect(lambda i=i: self._act(lambda d: d.solo_channel(i)))
            self.box_layout.addWidget(row)
            self.rows.append(row)
            self.boxes.append(row.box)

    def _box_clicked(self, i, on):
        """Channel i's box ticked or unticked. Two quick clicks on the current channel's box
        (off, on) leave it current: its first click made the nearest ticked channel current,
        the second (the double-click's) makes it current again. Two slow ones do not (ticking
        a box never changes the current channel)."""
        d = self.doc
        if d is None:
            return
        back = on and self._unticked == i and self.rows[i].second_click
        current = d.c

        def change(d):
            channel_changed, drawing_changed = d.set_channel_active(i, on)
            if back and d.c != i and d.active[i]:
                channel_changed = d.select_channel(i)[0] or channel_changed
            return channel_changed, drawing_changed
        self._act(change)
        self._unticked = i if not on and current == i != d.c else None

    def _act(self, change):
        """A click in the tool: change(doc) -> (channel_changed, drawing_changed)."""
        if self.doc is None:
            return
        self._unticked = None       # (_box_clicked sets it again)
        channel_changed, drawing_changed = change(self.doc)
        self.sync()                 # e.g. the last channel drawn stays ticked
        if channel_changed or drawing_changed:
            self.changed.emit(channel_changed)
