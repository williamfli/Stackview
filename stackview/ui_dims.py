"""Stack position sliders: one slider for a plain stack; c / z / t sliders (only for
dimensions > 1) for a hyperstack. The c slider is hidden while the Channels tool offers the
image's channels (channels_elsewhere): there a click on a channel's name picks it."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QSlider, QWidget


class DimensionBar(QWidget):
    position_changed = Signal(bool, bool)   # (channel_changed, plane_changed)
    released = Signal()                     # a slider drag ended

    def __init__(self, parent=None):
        super().__init__(parent)
        self.doc = None
        self.sliders = {}
        self.value_labels = {}
        self.focus_fallback = None              # takes the keyboard focus when its slider goes
        self.channels_elsewhere = lambda doc: False   # the c slider is hidden for doc
        self._rows = {}                         # dim -> the widgets of its row
        self._dims = []                         # [(dim, size)] of the sliders made
        self._hidden = set()                    # dims whose slider is hidden (it takes no room)
        self._syncing = False
        self.grid = QGridLayout(self)
        self._show_rows()

    def set_document(self, doc):
        """Sliders for doc's dimensions. The same dimensions and sizes keep their sliders (and
        the keyboard focus: arrows step on after another movie opens); new sliders give the
        focus to the one of the dimension that had it (else z, t, frame, c, else focus_fallback)."""
        dims = []
        if doc is None:
            pass
        elif doc.hyperstack or doc.composite:
            dims = [(d, n) for d, n in (("c", doc.nc), ("z", doc.nz), ("t", doc.nt)) if n > 1]
        elif doc.n_planes > 1:
            dims = [("frame", doc.n_planes)]
        self.doc = doc
        if dims and dims == self._dims:
            self.update_hidden()
            self.sync()
            return
        focused = next((d for d, s in self.sliders.items() if self.window().focusWidget() is s), None)
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.sliders, self.value_labels, self._rows, self._dims = {}, {}, {}, dims
        self._hidden = self._hidden_for(doc)
        if doc is None:
            self._show_rows()
            return
        for row, (dim, n) in enumerate(dims):
            s = QSlider(Qt.Horizontal)
            s.setRange(0, n - 1)
            s.setPageStep(max(1, n // 10))
            s.valueChanged.connect(lambda v, d=dim: self._moved(d, v))
            s.sliderReleased.connect(self.released)
            value = QLabel()
            value.setMinimumWidth(90)
            self._rows[dim] = (QLabel("" if dim == "frame" else dim), s, value)
            for col, w in enumerate(self._rows[dim]):
                self.grid.addWidget(w, row, col)
            self.sliders[dim], self.value_labels[dim] = s, value
        self._show_rows()
        self.sync()
        if focused is not None:
            target = self.focus_target(focused)
            if target is not None:
                # shown first: a hidden widget only gets a pending focus, which the deferred
                # delete of the old slider would clear (no widget would have the keys)
                target.show()
                target.setFocus()

    def focus_target(self, first=None):
        """The slider shown that takes the keyboard (`first`'s, else z, t, frame, c), else
        focus_fallback."""
        return next((self.sliders[d] for d in (first, "z", "t", "frame", "c")
                     if d in self.sliders and d not in self._hidden), self.focus_fallback)

    def _hidden_for(self, doc):
        return {"c"} if doc is not None and doc.composite and self.channels_elsewhere(doc) else set()

    def update_hidden(self):
        """Hide or show the c slider (channels_elsewhere may have changed: the Channels tool
        was closed or shown). Its row then takes no room. A slider hidden with the keyboard
        focus hands it to the next slider shown (else focus_fallback), never to a widget
        elsewhere in the window (the Files path bar)."""
        hidden = self._hidden_for(self.doc)
        if hidden == self._hidden:
            return
        self._hidden = hidden
        focus = self.window().focusWidget()
        target = self.focus_target()
        if focus is not None and target is not None and any(focus is self.sliders.get(d) for d in hidden):
            target.setFocus()
        self._show_rows()

    def _show_rows(self):
        """The rows of the sliders not hidden; without any, the bar takes no room."""
        for dim, widgets in self._rows.items():
            for w in widgets:
                w.setVisible(dim not in self._hidden)
        m = 2 if any(d not in self._hidden for d in self._rows) else 0
        self.grid.setContentsMargins(3 * m, m, 3 * m, m)

    def dragging(self):
        return any(s.isSliderDown() for s in self.sliders.values())

    def sync(self):
        """Show the document's current position."""
        doc = self.doc
        if doc is None:
            return
        self._syncing = True
        try:
            values = {"c": doc.c, "z": doc.z, "t": doc.t, "frame": doc.plane_index()}
            sizes = {"c": doc.nc, "z": doc.nz, "t": doc.nt, "frame": doc.n_planes}
            names = doc.channel_names()
            for dim, s in self.sliders.items():
                s.setValue(values[dim])
                text = f"{values[dim] + 1}/{sizes[dim]}"
                if dim == "c" and names:
                    text += f" {names[doc.c]}"          # e.g. "1/3 750"
                self.value_labels[dim].setText(text)
        finally:
            self._syncing = False

    def _moved(self, dim, v):
        if self._syncing or self.doc is None:
            return
        if dim == "frame":
            changed = self.doc.set_plane(v)
        else:
            changed = self.doc.set_position(**{dim: v})
        self.sync()
        self.position_changed.emit(*changed)
