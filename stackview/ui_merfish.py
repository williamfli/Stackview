"""A MERFISH experiment in the window: its decoded transcripts drawn over the image shown
(the MERlin mosaic), a Genes dock to pick and colour them, FOV outlines and cell boundaries.

The transcripts are read on a background thread (merfish.load_spots: from the csv the first
time, then from the cache on this PC) while the image is already shown.

Drawing (SpotLayer): only the transcripts of the part of the image in view are looked at
(merfish.Spots is sorted by a grid of the image); when far more are in view than can be
told apart (CAP), an even sample of them is drawn, small; a few thousand are drawn as round
dots of the size set. The overlay is kept as an image until the view, the genes or the
settings change.

Cell boundaries are the inner edges of the cells of each FOV's mask (CellPoseSegment), read
for the FOVs in view once few enough are in view (MAX_MASK_FOVS), one z plane a FOV, on a
background thread; placed by the FOV placement fitted to the transcripts."""
import math
import threading
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QColorDialog, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QProgressBar, QPushButton, QSlider, QSpinBox, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import merfish

CAP = 200_000                   # transcripts drawn at most (an even sample of those in view beyond it)
DOTS_MAX = 20_000               # ... as round dots (more: squares of a few pixels)
COVER = 0.5                     # the dots drawn cover at most this share of the view
MAX_MASK_FOVS = 12              # cell masks are read while no more FOVs than this are in view
MASKS_KEPT = 48                 # boundaries kept (FOV, z)
PICK_RADIUS = 8                 # a click picks the transcript within this many screen pixels
CELL_COLOR = (255, 255, 255)
FOV_COLOR = QColor(255, 210, 0)
GENE_ROLE = Qt.UserRole + 1


def _argb(colors, alpha=255):
    c = np.asarray(colors, np.uint32).reshape(-1, 3)
    return (np.uint32(alpha) << 24) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]


class SpotLayer:
    """What is drawn over the image; paint(painter, canvas) is called by the canvas."""

    def __init__(self):
        self.ds = None
        self.spots = None
        self.shown = np.zeros(0, bool)     # per gene
        self.colors = np.zeros(0, np.uint32)
        self.show_spots = True
        self.size = 5                      # dot diameter in screen pixels
        self.opacity = 0.9
        self.z_only = False
        self.z = 0                         # the z index shown, of nz (asked of `position` at each paint)
        self.nz = 1
        self.position = None               # () -> (z, nz) of the image shown
        self.show_fovs = False
        self.show_cells = False
        self.picked = None                 # index of the transcript picked
        self.version = 0                   # counts changes of what is drawn
        self.in_view = None                # transcripts of the shown genes in view (about)
        self.share = 1.0                   # ... the share of them drawn
        self.mask_fovs = []                # FOVs whose masks are wanted (in view)
        self.boundaries = OrderedDict()    # (fov, z) -> (px, py) image pixels | None (being read) | False (failed)
        self.too_many_fovs = False
        self._key = None
        self._image = None
        self._polys = None

    def set_data(self, ds, spots):
        self.ds, self.spots = ds, spots
        self.picked = None
        self.boundaries.clear()
        self._polys = None
        if spots is not None:
            self.shown = np.array([not g.blank for g in spots.genes], bool)
            self.set_colors()
        self.changed()

    def set_colors(self):
        self.colors = _argb([g.color for g in self.spots.genes]) if self.spots.genes else np.zeros(0, np.uint32)

    def changed(self):
        self.version += 1

    def z_filter(self):
        """The z index transcripts are limited to, or None (all z)."""
        sp = self.spots
        if not self.z_only or sp is None or sp.zi is None or sp.z_values is None:
            return None
        return self.z if len(sp.z_values) == self.nz else None

    # ---- geometry ------------------------------------------------------------------------------
    @staticmethod
    def view_rect(canvas):
        """(x0, y0, x1, y1) of the image (pixels, fractional) inside the widget; the image
        may be shown turned (canvas.rotation)."""
        z, o = canvas.zoom, canvas.offset
        vw, vh = canvas._view_size()
        u0, v0 = max(0.0, -o.x() / z), max(0.0, -o.y() / z)
        u1 = min(float(vw), (canvas.width() - o.x()) / z)
        v1 = min(float(vh), (canvas.height() - o.y()) / z)
        if u1 <= u0 or v1 <= v0:
            return 0.0, 0.0, 0.0, 0.0
        return canvas._rect_to_image((u0, v0, u1, v1))

    def fov_polygons(self):
        if self._polys is None and self.spots is not None:
            p = self.spots.fov_polygons(self.ds)
            self._polys = p if p is not None else False
        return None if self._polys is False else self._polys

    def fovs_in(self, rect):
        """Indices of the FOVs whose outline's bounding box meets the image rectangle."""
        polys = self.fov_polygons()
        if polys is None:
            return np.zeros(0, np.int64)
        x0, y0, x1, y1 = rect
        lo, hi = polys.min(axis=1), polys.max(axis=1)
        return np.flatnonzero((hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1))

    # ---- drawing -------------------------------------------------------------------------------
    def paint(self, p, canvas):
        if self.spots is None or canvas.image is None:
            return
        if self.position is not None:
            z, nz = self.position()
            if (z, nz) != (self.z, self.nz):
                self.z, self.nz = z, nz
                if self.show_cells:
                    self.changed()         # (the masks of another z)
        w, h = canvas.width(), canvas.height()
        key = (canvas.zoom, canvas.offset.x(), canvas.offset.y(), w, h, self.version, self.z_filter(),
               canvas.rotation)
        if key != self._key or self._image is None:
            self._image = self._render(canvas, w, h)
            self._key = key
        p.save()
        z, o = canvas.zoom, canvas.offset
        vw, vh = canvas._view_size()
        p.setClipRect(QRectF(o.x(), o.y(), vw * z, vh * z)
                      .intersected(QRectF(0, 0, w, h)))
        p.drawImage(0, 0, self._image)
        p.restore()

    def _render(self, canvas, w, h):
        img = QImage(max(1, w), max(1, h), QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        rect = self.view_rect(canvas)
        self.mask_fovs, self.too_many_fovs = [], False
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            self.in_view = 0
            return img
        zoom, ox, oy = canvas.zoom, canvas.offset.x(), canvas.offset.y()

        def to_widget(x, y):           # image points (numbers or arrays) -> widget points
            u, v = canvas.view_xy(x, y)
            return ox + u * zoom, oy + v * zoom
        self._to_widget = to_widget
        qp = QPainter(img)
        try:
            if self.show_cells:
                self._draw_cells(qp, img, rect, zoom, ox, oy)
            if self.show_spots:
                self._draw_spots(qp, img, rect, zoom, ox, oy)
            else:
                self.in_view = None
            if self.show_fovs:
                self._draw_fovs(qp, rect, zoom, ox, oy)
            if self.picked is not None:
                self._draw_picked(qp, zoom, ox, oy)
        finally:
            qp.end()
        return img

    def _stamp(self, img, sx, sy, argb, side):
        """Write squares of `side` pixels, centred on the points, straight into the image."""
        w, h = img.width(), img.height()
        buf = np.frombuffer(img.bits(), np.uint32).reshape(h, img.bytesPerLine() // 4)
        ix = np.floor(sx).astype(np.int64) - side // 2
        iy = np.floor(sy).astype(np.int64) - side // 2
        for dy in range(side):
            y = iy + dy
            for dx in range(side):
                x = ix + dx
                ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                buf[y[ok], x[ok]] = argb[ok] if isinstance(argb, np.ndarray) else argb

    def _draw_spots(self, qp, img, rect, zoom, ox, oy):
        sp = self.spots
        x0, y0, x1, y1 = rect
        if not self.shown.any():
            self.in_view, self.share = 0, 1.0
            return
        cells = sp.cells_in(x0 - 0.5, y0 - 0.5, x1 - 0.5, y1 - 0.5)     # (a transcript at px is drawn at px + 0.5)
        zf = self.z_filter()
        expected = sp.count_in(cells, self.shown) / (len(sp.z_values) if zf is not None else 1)
        share = min(1.0, CAP / expected) if expected > 0 else 1.0
        idx = sp.sample(cells, share)
        if len(idx):
            ok = self.shown[sp.gene[idx]]
            if zf is not None:
                ok &= sp.zi[idx] == zf
            px, py = sp.px[idx] + 0.5, sp.py[idx] + 0.5
            ok &= (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
            idx, px, py = idx[ok], px[ok], py[ok]
        n = len(idx)
        self.share = share
        self.in_view = n if share >= 1.0 else int(round(expected))      # (a sample: counted by the grid's cells)
        if not n:
            return
        sx, sy = self._to_widget(px, py)
        genes = sp.gene[idx]
        area = max(1.0, (x1 - x0) * zoom * (y1 - y0) * zoom)
        side = int(max(1, min(self.size, math.floor(math.sqrt(COVER * area / n)))))
        alpha = int(round(255 * self.opacity))
        if n <= DOTS_MAX and side >= 3:
            qp.setRenderHint(QPainter.Antialiasing, True)
            order = np.argsort(genes, kind="stable")
            genes, sx, sy = genes[order], sx[order], sy[order]
            cuts = np.flatnonzero(np.diff(genes)) + 1
            for a, b in zip(np.concatenate(([0], cuts)), np.concatenate((cuts, [n]))):
                r, g, bl = sp.genes[int(genes[a])].color
                pen = QPen(QColor(r, g, bl, alpha), side)
                pen.setCapStyle(Qt.RoundCap)
                qp.setPen(pen)
                qp.drawPoints(QPolygonF([QPointF(float(x), float(y)) for x, y in zip(sx[a:b], sy[a:b])]))
            return
        qp.end()                       # (written straight into the image's pixels)
        c = self.colors[genes].astype(np.uint64)       # premultiplied by the opacity
        a = np.uint64(alpha)
        argb = ((a << np.uint64(24)) | ((((c >> np.uint64(16)) & np.uint64(255)) * a // np.uint64(255)) << np.uint64(16))
                | ((((c >> np.uint64(8)) & np.uint64(255)) * a // np.uint64(255)) << np.uint64(8))
                | ((c & np.uint64(255)) * a // np.uint64(255))).astype(np.uint32)
        self._stamp(img, sx, sy, argb, side)
        qp.begin(img)

    def _draw_cells(self, qp, img, rect, zoom, ox, oy):
        if self.ds is None or self.ds.mask_kind is None or self.spots.affine is None:
            return
        fovs = self.fovs_in(rect)
        if len(fovs) > MAX_MASK_FOVS:
            self.too_many_fovs = True
            return
        self.mask_fovs = [int(f) for f in fovs]
        a = self.spots.affine[0]
        mask_px = math.sqrt(abs(merfish.det2(a))) / self.ds.image_microns_per_pixel   # a mask pixel in image pixels
        side = int(max(1, min(6, math.ceil(mask_px * zoom))))
        argb = int(_argb([CELL_COLOR], 255)[0])
        x0, y0, x1, y1 = rect
        qp.end()
        for f in self.mask_fovs:
            b = self.boundaries.get((f, self.z))
            if b is None or b is False:
                continue
            bx, by = b
            ok = (bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1)
            self._stamp(img, *self._to_widget(bx[ok] + 0.5, by[ok] + 0.5), argb, side)
        qp.begin(img)

    def _draw_fovs(self, qp, rect, zoom, ox, oy):
        polys = self.fov_polygons()
        if polys is None:
            return
        qp.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(FOV_COLOR, 1)
        qp.setPen(pen)
        qp.setBrush(Qt.NoBrush)
        for f in self.fovs_in(rect):
            pts = [QPointF(*self._to_widget(float(x) + 0.5, float(y) + 0.5)) for x, y in polys[f]]
            qp.drawPolygon(QPolygonF(pts))
            box = QPolygonF(pts).boundingRect()
            if box.width() >= 34 and box.height() >= 16:
                qp.drawText(box.adjusted(3, 2, 0, 0), Qt.AlignLeft | Qt.AlignTop, str(int(f)))

    def _draw_picked(self, qp, zoom, ox, oy):
        sp, i = self.spots, self.picked
        c = QPointF(*self._to_widget(float(sp.px[i]) + 0.5, float(sp.py[i]) + 0.5))
        qp.setRenderHint(QPainter.Antialiasing, True)
        qp.setBrush(Qt.NoBrush)
        r = max(6.0, self.size / 2 + 4)
        qp.setPen(QPen(QColor(0, 0, 0, 200), 4))
        qp.drawEllipse(c, r, r)
        qp.setPen(QPen(QColor(255, 255, 255), 2))
        qp.drawEllipse(c, r, r)

    def pick(self, x, y, zoom):
        """The transcript drawn nearest the image point (x, y), within a few screen pixels."""
        if self.spots is None or not self.show_spots or not len(self.shown):
            return None
        return self.spots.nearest(x, y, PICK_RADIUS / zoom, self.shown, self.z_filter())


def _swatch(color):
    pm = QPixmap(12, 12)
    pm.fill(QColor(*color))
    return QIcon(pm)


class _GeneItem(QTreeWidgetItem):
    def __lt__(self, other):
        col = self.treeWidget().sortColumn()
        if col == 1:
            return self.data(1, Qt.UserRole) < other.data(1, Qt.UserRole)
        return self.text(0).casefold() < other.text(0).casefold()


class GenesPanel(QWidget):
    """The Genes dock: which genes' transcripts are drawn, and how."""
    changed = Signal()             # the genes shown or a drawing setting changed
    cancel_requested = Signal()

    def __init__(self, layer, parent=None):
        super().__init__(parent)
        self.layer = layer
        self._filling = False
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(10)
        self.progress.hide()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search genes")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Gene", "Transcripts"])
        self.tree.setRootIsDecorated(False)
        self.tree.setMinimumHeight(220)             # (the dock shares its column with Channels and B&C)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSortingEnabled(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.setToolTip("Tick a gene to draw its transcripts. Double-click a gene to change its colour.\n"
                             "All / None / Invert act on the genes listed (those the search finds).")
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemDoubleClicked.connect(self._pick_color)
        self.all_button, self.none_button, self.invert_button = (QPushButton(t) for t in ("All", "None", "Invert"))
        self.all_button.clicked.connect(lambda: self._set_listed(True))
        self.none_button.clicked.connect(lambda: self._set_listed(False))
        self.invert_button.clicked.connect(lambda: self._set_listed(None))
        row = QHBoxLayout()
        for b in (self.all_button, self.none_button, self.invert_button):
            row.addWidget(b)
        self.spots_box = QCheckBox("Transcripts")
        self.spots_box.setChecked(True)
        self.z_box = QCheckBox("This z only")
        self.fov_box = QCheckBox("FOV outlines")
        self.cells_box = QCheckBox("Cell boundaries")
        self.size_spin = QSpinBox()
        self.size_spin.setRange(1, 30)
        self.size_spin.setValue(layer.size)
        self.size_spin.setSuffix(" px")
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(int(layer.opacity * 100))
        grid = QGridLayout()
        grid.addWidget(self.spots_box, 0, 0)
        grid.addWidget(self.z_box, 0, 1)
        grid.addWidget(self.fov_box, 1, 0)
        grid.addWidget(self.cells_box, 1, 1)
        grid.addWidget(QLabel("Dot size"), 2, 0)
        grid.addWidget(self.size_spin, 2, 1)
        grid.addWidget(QLabel("Opacity"), 3, 0)
        grid.addWidget(self.opacity, 3, 1)
        for box in (self.spots_box, self.z_box, self.fov_box, self.cells_box):
            box.toggled.connect(self._settings_changed)
        self.size_spin.valueChanged.connect(self._settings_changed)
        self.opacity.valueChanged.connect(self._settings_changed)
        self.view_label = QLabel()
        self.view_label.setWordWrap(True)
        self.picked_label = QLabel()
        self.picked_label.setWordWrap(True)
        self.picked_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.title)
        lay.addWidget(self.progress)
        lay.addWidget(self.search)
        lay.addWidget(self.tree, 1)
        lay.addLayout(row)
        lay.addLayout(grid)
        lay.addWidget(self.view_label)
        lay.addWidget(self.picked_label)
        self.set_loading(None, None)

    # ---- content -------------------------------------------------------------------------------
    def set_title(self, text):
        self.title.setText(text)

    def set_loading(self, fraction, text):
        loading = fraction is not None
        self.progress.setVisible(loading)
        if loading:
            self.progress.setValue(int(fraction * 1000))
            self.view_label.setText(text or "")
        for w in (self.search, self.tree, self.all_button, self.none_button, self.invert_button):
            w.setEnabled(not loading and self.layer.spots is not None)

    def fill(self):
        """The genes of the layer's transcripts, ticked as the layer shows them."""
        sp, layer = self.layer.spots, self.layer
        self._filling = True
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        items = []
        if sp is not None:
            for i, g in enumerate(sp.genes):
                it = _GeneItem([g.name, f"{g.count:,}"])
                it.setData(0, GENE_ROLE, i)
                it.setData(1, Qt.UserRole, g.count)
                it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                it.setCheckState(0, Qt.Checked if layer.shown[i] else Qt.Unchecked)
                it.setIcon(0, _swatch(g.color))
                if g.blank:
                    it.setForeground(0, QBrush(QColor(130, 130, 130)))
                items.append(it)
        self.tree.addTopLevelItems(items)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(1, Qt.DescendingOrder)
        self._filling = False
        self._filter(self.search.text())
        self.z_box.setEnabled(sp is not None and sp.z_values is not None and len(sp.z_values) == layer.nz)
        self.fov_box.setEnabled(sp is not None and layer.fov_polygons() is not None)
        self.cells_box.setEnabled(sp is not None and layer.ds is not None and layer.ds.mask_kind is not None
                                  and sp.affine is not None)
        for box in (self.z_box, self.fov_box, self.cells_box):
            if not box.isEnabled():
                box.setChecked(False)
        self.set_loading(None, None)
        self.set_picked("")

    def _items(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def _filter(self, text):
        words = text.casefold().split()
        for it in self._items():
            name = it.text(0).casefold()
            it.setHidden(bool(words) and not all(w in name for w in words))

    def sync(self):
        """Tick the rows as the layer shows the genes (after a change made elsewhere)."""
        self._filling = True
        for it in self._items():
            it.setCheckState(0, Qt.Checked if self.layer.shown[it.data(0, GENE_ROLE)] else Qt.Unchecked)
        self._filling = False
        for box, on in ((self.spots_box, self.layer.show_spots), (self.z_box, self.layer.z_only),
                        (self.fov_box, self.layer.show_fovs), (self.cells_box, self.layer.show_cells)):
            box.blockSignals(True)
            box.setChecked(bool(on) and box.isEnabled())
            box.blockSignals(False)

    # ---- the user's changes --------------------------------------------------------------------
    def _item_changed(self, item, column):
        if self._filling or column != 0:
            return
        on = item.checkState(0) == Qt.Checked
        self.layer.shown[item.data(0, GENE_ROLE)] = on
        chosen = [it for it in self.tree.selectedItems() if it is not item]
        if item.isSelected() and chosen:           # a tick on one of several rows selected: all of them
            self._filling = True
            for it in chosen:
                it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
                self.layer.shown[it.data(0, GENE_ROLE)] = on
            self._filling = False
        self._emit()

    def _set_listed(self, on):
        """Tick (True), untick (False) or invert (None) the genes listed."""
        self._filling = True
        for it in self._items():
            if it.isHidden():
                continue
            i = it.data(0, GENE_ROLE)
            new = (not self.layer.shown[i]) if on is None else on
            self.layer.shown[i] = new
            it.setCheckState(0, Qt.Checked if new else Qt.Unchecked)
        self._filling = False
        self._emit()

    def _pick_color(self, item, column):
        i = item.data(0, GENE_ROLE)
        g = self.layer.spots.genes[i]
        c = self.choose_color(QColor(*g.color), g.name)
        if c is None:
            return
        g.color = (c.red(), c.green(), c.blue())
        self._filling = True
        item.setIcon(0, _swatch(g.color))
        self._filling = False
        self.layer.set_colors()
        self._emit()

    def choose_color(self, current, name):
        c = QColorDialog.getColor(current, self, f"Colour of {name}")
        return c if c.isValid() else None

    def _settings_changed(self, *args):
        layer = self.layer
        layer.show_spots = self.spots_box.isChecked()
        layer.z_only = self.z_box.isChecked()
        layer.show_fovs = self.fov_box.isChecked()
        layer.show_cells = self.cells_box.isChecked()
        layer.size = self.size_spin.value()
        layer.opacity = self.opacity.value() / 100.0
        self._emit()

    def _emit(self):
        self.layer.changed()
        self.changed.emit()

    def set_view_text(self, text):
        if not self.progress.isVisible():
            self.view_label.setText(text)

    def set_picked(self, text):
        self.picked_label.setText(text)


class Merfish(QObject):
    """The MERFISH experiment of the movie shown, if it is one: reads its transcripts, keeps
    the layer and the Genes dock in step with the window."""
    _loaded = Signal(int, object, object)      # generation, Spots | None, error text | None
    _progress = Signal(int, float, str)
    _mask_read = Signal(object, object)        # (dataset, fov, z), (px, py) | False

    def __init__(self, win, canvas, dock, panel, layer):
        super().__init__(win)
        self.win, self.canvas, self.dock, self.panel, self.layer = win, canvas, dock, panel, layer
        self.ds = None
        self.error = None
        self.loading = False
        self.enabled = False       # View > MERFISH Genes: off until asked for (the transcripts are not read)
        self.action = None         # that menu entry (the main window's), kept in step
        self._gen = 0
        self._cancel = threading.Event()
        self._mask_busy = set()
        layer.position = lambda: (win.doc.z, win.doc.nz) if win.doc is not None else (0, 1)
        self._loaded.connect(self._on_loaded)
        self._progress.connect(self._on_progress)
        self._mask_read.connect(self._on_mask)
        panel.changed.connect(self._changed)
        canvas.clicked.connect(self._clicked)
        canvas.painted.connect(self._painted)

    # ---- the movie shown -----------------------------------------------------------------------
    def movie_opened(self, movie):
        ds = getattr(movie, "merfish", None)
        if ds is self.ds and ds is not None:
            return
        self.close()
        if ds is None:
            return
        self.ds = ds
        self.error = None
        self.panel.set_title(f"<b>{ds.name}</b><br>{len(ds.positions)} FOVs, "
                             f"{ds.image_microns_per_pixel:.3g} µm per image pixel")
        if self.enabled:
            self._start()

    def set_enabled(self, on):
        """View > MERFISH Genes: the transcripts of the experiment shown are read (once) and
        drawn, and the Genes dock is shown; off: the image alone. It stays as set for the
        experiments opened later in this window."""
        self.enabled = on = bool(on)
        if self.action is not None and self.action.isChecked() != on:
            self.action.setChecked(on)
        if self.ds is None:
            return
        if on:
            self._start()
        else:
            self.canvas.overlay = None
            self.dock.hide()
            self.canvas.update()

    def _start(self):
        self.canvas.overlay = self.layer
        self.dock.show()
        if self.layer.spots is None and not self.loading and self.error is None:
            self.loading = True
            self.panel.set_loading(0.0, "Reading the transcripts...")
            gen, cancel = self._gen, self._cancel
            threading.Thread(target=self._read, args=(gen, self.ds, cancel), daemon=True,
                             name="stackview-merfish").start()
        self.canvas.update()

    def _read(self, gen, ds, cancel):
        last = [-1.0]

        def progress(fraction, text):
            if fraction - last[0] >= 0.01 or fraction >= 1.0:
                last[0] = fraction
                self._progress.emit(gen, fraction, text)
        try:
            spots = merfish.load_spots(ds, progress, cancel.is_set)
        except merfish.Cancelled:
            return
        except Exception as e:           # a csv that cannot be read must leave the app usable
            self._loaded.emit(gen, None, str(e) or type(e).__name__)
            return
        self._loaded.emit(gen, spots, None)

    def _on_progress(self, gen, fraction, text):
        if gen == self._gen and self.loading:
            self.panel.set_loading(fraction, f"{text}: {fraction * 100:.0f}%")

    def _on_loaded(self, gen, spots, error):
        if gen != self._gen:
            return
        self.loading = False
        self.error = error
        if error is not None:
            self.panel.set_loading(None, None)
            self.panel.set_view_text(f"The transcripts could not be read: {error}")
            self.win.add_note([f"MERFISH transcripts could not be read: {error}"])
            return
        self._sync_z()
        self.layer.set_data(self.ds, spots)
        self.panel.fill()
        genes = sum(not g.blank for g in spots.genes)
        blanks = len(spots.genes) - genes
        text = (f"<b>{self.ds.name}</b><br>{len(spots):,} transcripts, {genes} genes"
                + (f" and {blanks} blanks" if blanks else "") + f", {len(self.ds.positions)} FOVs")
        self.panel.set_title(text)
        if self.ds.notes:
            self.win.add_note(self.ds.notes)
        self.canvas.update()

    def close(self):
        """The movie shown is no MERFISH experiment (any more)."""
        self._gen += 1
        self._cancel.set()
        self._cancel = threading.Event()
        had = self.ds is not None
        self.ds = None
        self.loading = False
        self.error = None
        self.layer.set_data(None, None)
        self.canvas.overlay = None
        if had:
            self.panel.fill()
            self.panel.set_title("")
            self.panel.set_view_text("")
            self.dock.hide()
            self.canvas.update()

    # ---- keeping in step -----------------------------------------------------------------------
    def _sync_z(self):
        self.layer.z, self.layer.nz = self.layer.position()

    def _changed(self):
        self.canvas.update()

    def _painted(self):
        layer = self.layer
        if self.ds is None or layer.spots is None:
            return
        if not layer.show_spots:
            text = "Transcripts hidden"
        elif layer.in_view is None:
            text = ""
        else:
            text = f"In view: {'about ' if layer.share < 1 else ''}{layer.in_view:,} transcripts"
            if layer.share < 1:
                text += f" (1 in {round(1 / layer.share):,} drawn)"
        if layer.show_cells and layer.too_many_fovs:
            text += "\nZoom in to see cell boundaries"
        self.panel.set_view_text(text)
        if layer.show_cells:
            self._want_masks()

    def _want_masks(self):
        layer, ds = self.layer, self.ds
        for f in layer.mask_fovs:
            key = (f, layer.z)
            if key in layer.boundaries or (id(ds), f, layer.z) in self._mask_busy:
                continue
            layer.boundaries[key] = None
            self._mask_busy.add((id(ds), f, layer.z))
            threading.Thread(target=self._read_mask, args=(ds, layer.spots, f, layer.z), daemon=True,
                             name="stackview-mask").start()

    def _read_mask(self, ds, spots, fov, z):
        try:
            labels, _ = merfish.read_mask(ds, fov, z)
            x, y = merfish.boundary_pixels(labels)
            px, py = spots.fov_to_image(ds, fov, x.astype(np.float64), y.astype(np.float64))
            out = (px.astype(np.float32), py.astype(np.float32))
        except Exception:                # a mask that is missing or cannot be read: none drawn
            out = False
        self._mask_read.emit((ds, fov, z), out)

    def _on_mask(self, key, out):
        ds, fov, z = key
        self._mask_busy.discard((id(ds), fov, z))
        if ds is not self.ds:
            return
        b = self.layer.boundaries
        b[(fov, z)] = out
        b.move_to_end((fov, z))
        while len(b) > MASKS_KEPT:
            b.popitem(last=False)
        self.layer.changed()
        self.canvas.update()

    def _clicked(self, pos):
        layer = self.layer
        if self.ds is None or layer.spots is None:
            return
        i = layer.pick(pos[0], pos[1], self.canvas.zoom)
        if i == layer.picked:
            return
        layer.picked = i
        layer.changed()
        self.panel.set_picked("" if i is None else layer.spots.describe(i))
        self.canvas.update()

    # ---- remote control ------------------------------------------------------------------------
    def status(self):
        if self.ds is None:
            return None
        layer, sp = self.layer, self.layer.spots
        out = {"folder": self.ds.root, "name": self.ds.name, "genes_on": self.enabled, "loading": self.loading,
               "error": self.error, "fovs": int(len(self.ds.positions)), "transcripts": None}
        if sp is not None:
            out.update(transcripts=len(sp), genes=sum(not g.blank for g in sp.genes),
                       blanks=sum(g.blank for g in sp.genes),
                       genes_shown=[g.name for g, on in zip(sp.genes, layer.shown) if on and not g.blank],
                       blanks_shown=int(sum(on and g.blank for g, on in zip(sp.genes, layer.shown))),
                       in_view=layer.in_view, share_drawn=layer.share, show_transcripts=layer.show_spots,
                       z_only=layer.z_only, fov_outlines=layer.show_fovs, cell_boundaries=layer.show_cells,
                       dot_size=layer.size, opacity=layer.opacity,
                       picked=None if layer.picked is None else sp.describe(layer.picked))
            if len(out["genes_shown"]) == out["genes"]:
                out["genes_shown"] = "all"
        return out

    def set_genes(self, show=None, hide=None, only=None, everything=None, blanks=None):
        """Change the genes shown, by name (case-insensitive); returns the names not found."""
        sp, layer = self.layer.spots, self.layer
        index = {g.name.casefold(): i for i, g in enumerate(sp.genes)}
        missing = []

        def find(names):
            out = []
            for n in names or ():
                i = index.get(n.casefold())
                if i is None:
                    missing.append(n)
                else:
                    out.append(i)
            return out
        is_blank = np.array([g.blank for g in sp.genes], bool)
        if everything is not None:
            layer.shown[~is_blank] = bool(everything)
        if only is not None:
            found = find(only)
            layer.shown[:] = False
            layer.shown[found] = True
        layer.shown[find(show)] = True
        layer.shown[find(hide)] = False
        if blanks is not None:
            layer.shown[is_blank] = bool(blanks)
        layer.changed()
        self.panel.sync()
        self.canvas.update()
        return missing

    def set_options(self, **options):
        layer = self.layer
        for key, value in options.items():
            if value is not None:
                setattr(layer, key, value)
        layer.changed()
        self.panel.sync()
        self.panel.size_spin.blockSignals(True)
        self.panel.size_spin.setValue(layer.size)
        self.panel.size_spin.blockSignals(False)
        self.panel.opacity.blockSignals(True)
        self.panel.opacity.setValue(int(layer.opacity * 100))
        self.panel.opacity.blockSignals(False)
        self.canvas.update()
