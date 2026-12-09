"""Image display widget: fit-to-window, mouse-wheel zoom, middle drag to pan, cursor tracking.

The image is drawn only where the widget shows it (plus a margin for panning), and only
every step-th pixel when zoomed out: render_area() says which part of a frame to draw, and
redraw is sent when the zoom or pan wants another step or leaves the part drawn.

A line drawn with a right drag (or Shift+drag, or a plain drag while measure_mode is on) measures between two
pixels: its start and end pixel and the length between them (in pixels, from pixel centre to
pixel centre) are written over the image until the next measurement, Esc, or a new image of
another size.

A box drawn with a left drag is zoomed to (the box in the middle of the view, the view
BOX_VIEW times its size) and sent as boxed (the window sets the contrast from its pixels); a
right click without a drag sends menu.

The image may be shown turned by quarter turns (rotation; the data never change): zoom, pan,
fit and the view's edges are in the turned view, while every pixel the canvas reports or
takes (the cursor, measurements, render_area) is the image's own."""
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QTransform
from PySide6.QtWidgets import QWidget


def to_qimage(image):
    """('indexed', idx8, lut) or ('rgb', rgb) from Document.render -> QImage (own copy)."""
    if image[0] == "indexed":
        _, idx, lut = image
        idx = np.ascontiguousarray(idx)
        h, w = idx.shape
        q = QImage(idx.data, w, h, idx.strides[0], QImage.Format_Indexed8)
        lut = lut.astype(np.uint32)
        q.setColorTable([int(v) for v in (0xFF000000 | lut[:, 0] << 16 | lut[:, 1] << 8 | lut[:, 2])])
    else:
        rgb = np.ascontiguousarray(image[1])
        h, w = rgb.shape[:2]
        q = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    return q.copy()  # detach from the numpy buffer


class ImageCanvas(QWidget):
    """cursor_pixel is sent whenever the pixel under the mouse may have changed: on mouse
    moves, and when the view or image changes under a still mouse (fit, zoom, new file)."""
    cursor_pixel = Signal(object)   # (x, y) in image pixels, or None when off the image
    activated = Signal()            # the user worked in the image: click, pan, wheel zoom, fit
    redraw = Signal()               # the view wants another step or more of the image drawn
    view_changed = Signal()         # the user (or fit) zoomed or panned: a canvas beside follows (set_view)
    measured = Signal(object)       # the user drew or cleared a measurement: ((x0, y0), (x1, y1)) or None
    clicked = Signal(object)        # a left click on the image (no drag): (x, y) in image pixels, fractional
    painted = Signal()              # the overlay was drawn (what it found in view may have changed)
    boxed = Signal(object)          # a box was drawn (left drag): (x0, y0, x1, y1) in image pixels, x1, y1 past it
    menu = Signal(object)           # a right click (no drag): the global point, for a menu
    MARGIN = 0.125                  # drawn beyond each edge of the view: this share of its size
    BOX_VIEW = 3.0                  # after a box is drawn the view is this many times the box

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 150)
        self.setFocusPolicy(Qt.StrongFocus)
        self.image = None
        self.size_px = QSize()       # the image's full size; self.image may hold every step-th pixel
        self.size_before = QSize()   # ... of the last image set (clear() leaves it)
        self.area = (0, 0, 0, 0)     # (x0, y0, x1, y1): the part of the full image self.image shows
        self.step = 1
        self.zoom = 1.0
        self.offset = QPointF(0, 0)
        self.fitting = True
        self.message = None          # drawn over the image, e.g. "Frame 6 could not be read"
        self._drag_from = None
        self._press_at = None        # where the left button went down (a click if it comes up near there)
        self.overlay = None          # drawn over the image: paint(painter, canvas) (transcripts: ui_merfish)
        self.measure = None          # ((x0, y0), (x1, y1)): the line measured, in image pixels
        self.measure_mode = False    # a plain left drag measures too (else a right or Shift+drag does)
        self._measuring = False      # a measuring drag is under way
        self._box_from = None        # where the left button went down (a drag draws a box)
        self._right_at = None        # where the right button went down (a drag measures, a click: menu)
        self.box = None              # (x0, y0, x1, y1): the box being drawn, in image pixels
        self._mouse = None           # last mouse position in the widget, None when outside
        self.rotation = 0            # quarter turns clockwise the image is shown turned by (0-3)
        self._redraw_timer = QTimer(self)    # coalesces the view changes of one event burst
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(0)
        self._redraw_timer.timeout.connect(self._check_view)

    def set_image(self, qimage, message=None, step=1, size=None, area=None):
        """size: the full image size; area: the part (x0, y0, x1, y1) of it that qimage
        shows, every step-th pixel (default: all of it)."""
        size = QSize(size[0], size[1]) if size is not None else qimage.size()
        size_changed = self.image is None or size != self.size_px
        self.image = qimage
        self.size_px = size
        self.area = tuple(area) if area is not None else (0, 0, size.width(), size.height())
        self.step = step
        self.message = message
        if size_changed:
            if self.measure is not None and size != self.size_before:
                self.measure = None  # (another frame size: the line means nothing there)
            self.fit()
        self.size_before = size
        self.update()

    # ---- measuring ---------------------------------------------------------------------------
    @staticmethod
    def measure_length(m):
        (x0, y0), (x1, y1) = m
        return math.hypot(x1 - x0, y1 - y0)

    def measure_text(self):
        """'start (x0, y0)  end (x1, y1)  length L px', or '' without a measurement."""
        if self.measure is None:
            return ""
        (x0, y0), (x1, y1) = self.measure
        return f"start ({x0}, {y0})  end ({x1}, {y1})  length {self.measure_length(self.measure):.2f} px"

    def set_measure(self, m):
        """Show this measurement (from the image beside), without measured."""
        self.measure = None if m is None else (tuple(m[0]), tuple(m[1]))
        self.update()

    def _pixel_clamped(self, p):
        """The image pixel nearest widget point p (on the image's edge when outside it)."""
        vw, vh = self._view_size()
        u = math.floor((p.x() - self.offset.x()) / self.zoom)
        v = math.floor((p.y() - self.offset.y()) / self.zoom)
        return self._to_image((min(max(u, 0), vw - 1), min(max(v, 0), vh - 1)))

    def _wants_measure(self, event):
        return (event.button() == Qt.LeftButton and self.image is not None
                and (self.measure_mode or event.modifiers() & Qt.ShiftModifier)
                and self.image_pos(event.position()) is not None)

    def _centre(self, px):
        """Widget point of the centre of image pixel px."""
        u, v = self._to_view(px)
        return QPointF(self.offset.x() + (u + 0.5) * self.zoom, self.offset.y() + (v + 0.5) * self.zoom)

    # ---- rotation: the turned view and the image -------------------------------------------
    def set_rotation(self, quarters):
        """Show the image turned clockwise by this many quarter turns (any integer, kept
        0-3); the image is fitted again and redraw sent (another part of it is in view)."""
        quarters %= 4
        if quarters == self.rotation:
            return
        self.rotation = quarters
        if self.measure is not None:
            self.update()
        self.fit()
        self.redraw.emit()

    def _view_size(self):
        """(width, height) of the image as shown (turned)."""
        w, h = self.size_px.width(), self.size_px.height()
        return (h, w) if self.rotation % 2 else (w, h)

    def _to_view(self, px):
        """Image pixel -> the pixel of the turned view it is shown at."""
        x, y = px
        w, h = self.size_px.width(), self.size_px.height()
        return [(x, y), (h - 1 - y, x), (w - 1 - x, h - 1 - y), (y, w - 1 - x)][self.rotation]

    def _to_image(self, vp):
        """Pixel of the turned view -> the image pixel shown there."""
        u, v = vp
        w, h = self.size_px.width(), self.size_px.height()
        return [(u, v), (v, h - 1 - u), (w - 1 - u, h - 1 - v), (w - 1 - v, u)][self.rotation]

    def view_xy(self, x, y):
        """A point of the image (fractional pixels; numbers or arrays) -> the turned view."""
        w, h = self.size_px.width(), self.size_px.height()
        return [(x, y), (h - y, x), (w - x, h - y), (y, w - x)][self.rotation]

    def image_xy(self, u, v):
        """A point of the turned view -> the image (fractional pixels)."""
        w, h = self.size_px.width(), self.size_px.height()
        return [(u, v), (v, h - u), (w - u, h - v), (w - v, u)][self.rotation]

    def _rect_to_image(self, r):
        """A part (u0, v0, u1, v1) of the turned view -> the part (x0, y0, x1, y1) of the image."""
        u0, v0, u1, v1 = r
        w, h = self.size_px.width(), self.size_px.height()
        return [(u0, v0, u1, v1), (v0, h - u1, v1, h - u0), (w - u1, h - v1, w - u0, h - v0),
                (w - v1, u0, w - v0, u1)][self.rotation]

    def _image_transform(self):
        """Image coordinates -> turned-view coordinates (both in image pixels)."""
        w, h = self.size_px.width(), self.size_px.height()
        dx, dy = [(0, 0), (h, 0), (w, h), (0, w)][self.rotation]
        return QTransform().translate(dx, dy).rotate(90 * self.rotation)

    def _paint_measure(self, p):
        a, b = self._centre(self.measure[0]), self._centre(self.measure[1])
        p.setClipping(False)         # (the image's clip: the text goes over the bars beside it too)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor(0, 0, 0, 160), 4))
        p.drawLine(a, b)
        p.setPen(QPen(QColor(255, 230, 0), 2))
        p.drawLine(a, b)
        for c in (a, b):
            p.drawEllipse(c, 3.5, 3.5)
        text = self.measure_text()
        fm = QFontMetrics(p.font())
        box = fm.boundingRect(text).adjusted(-6, -3, 6, 3)
        box.moveTopLeft(self.rect().topLeft() + QPointF(6, 6).toPoint())
        p.fillRect(box, QColor(0, 0, 0, 170))
        p.setPen(QColor(255, 230, 0))
        p.drawText(box, Qt.AlignCenter, text)

    # ---- a box: zoom and contrast --------------------------------------------------------------
    def _box_rect(self, box):
        """The widget rectangle of a box of image pixels."""
        (ua, va), (ub, vb) = self.view_xy(box[0], box[1]), self.view_xy(box[2], box[3])
        return QRectF(QPointF(self.offset.x() + ua * self.zoom, self.offset.y() + va * self.zoom),
                      QPointF(self.offset.x() + ub * self.zoom, self.offset.y() + vb * self.zoom)).normalized()

    def zoom_to_box(self, box):
        """Put the box in the middle of the view, the view BOX_VIEW times its size."""
        r = self._box_rect(box)
        centre = (r.center() - self.offset) / self.zoom         # in the turned view
        bw, bh = r.width() / self.zoom, r.height() / self.zoom
        zoom = min(self.width() / (self.BOX_VIEW * bw), self.height() / (self.BOX_VIEW * bh))
        self.zoom = min(max(zoom, 1 / 64), 64.0)
        self.offset = QPointF(self.width() / 2, self.height() / 2) - centre * self.zoom
        self.fitting = False
        self.update()
        self.report_cursor()
        self._view_moved()
        self.view_changed.emit()

    def _paint_box(self, p):
        r = self._box_rect(self.box)
        p.setPen(QPen(QColor(0, 0, 0, 160), 3))
        p.drawRect(r)
        p.setPen(QPen(QColor(255, 230, 0), 1))
        p.drawRect(r)

    @staticmethod
    def step_for_zoom(zoom):
        """Draw every step-th pixel when zoomed out by at least that much: nearest-neighbour
        drawing shows no more of the image than that."""
        return max(1, int(math.floor(1.0 / zoom + 1e-9))) if zoom > 0 else 1

    def step_for(self, width, height):
        """The step an image of this size will be drawn with (fitted if it is new)."""
        if self.image is None or QSize(width, height) != self.size_px:
            if width == 0 or height == 0:
                return 1
            if self.rotation % 2:
                width, height = height, width
            return self.step_for_zoom(min(self.width() / width, self.height() / height))
        return self.step_for_zoom(self.zoom)

    def _visible(self):
        """The image pixels (x0, y0, x1, y1) inside the widget (empty when panned away)."""
        return self._rect_to_image(self._visible_view())

    def _visible_view(self):
        """The pixels (u0, v0, u1, v1) of the turned view inside the widget."""
        w, h = self._view_size()
        x0 = max(0, math.floor(-self.offset.x() / self.zoom))
        y0 = max(0, math.floor(-self.offset.y() / self.zoom))
        x1 = min(w, math.ceil((self.width() - self.offset.x()) / self.zoom))
        y1 = min(h, math.ceil((self.height() - self.offset.y()) / self.zoom))
        return x0, y0, x1, y1

    def _margin(self):
        """The margin (x, y) drawn beyond the view, in image pixels."""
        mx, my = (math.ceil(self.MARGIN * self.width() / self.zoom),
                  math.ceil(self.MARGIN * self.height() / self.zoom))
        return (my, mx) if self.rotation % 2 else (mx, my)

    def render_area(self, width, height, step=1):
        """The part (x0, y0, x1, y1) of a width x height image to draw at `step`: what the
        widget shows plus a margin, x0 and y0 on the step grid (so every step-th pixel is
        the same pixel wherever the part starts); all of it for a new image (fitted)."""
        if self.image is None or QSize(width, height) != self.size_px:
            return 0, 0, width, height
        x0, y0, x1, y1 = self._visible()
        if x1 <= x0 or y1 <= y0:     # panned away: a token part
            x0, y0 = min(max(x0, 0), width - 1), min(max(y0, 0), height - 1)
            x1, y1 = x0 + 1, y0 + 1
        mx, my = self._margin()
        x0, y0 = max(0, x0 - mx) // step * step, max(0, y0 - my) // step * step
        return x0, y0, min(width, x1 + mx), min(height, y1 + my)

    def _check_view(self):
        """Ask for a redraw when the zoom wants another step, or when the view comes within
        half a margin of an edge of the part drawn (before it shows what is not drawn)."""
        if self.image is None:
            return
        if self.step_for_zoom(self.zoom) != self.step:
            self.redraw.emit()
            return
        vx0, vy0, vx1, vy1 = self._visible()
        if vx1 <= vx0 or vy1 <= vy0:
            return
        x0, y0, x1, y1 = self.area
        w, h = self.size_px.width(), self.size_px.height()
        sx, sy = (m // 2 for m in self._margin())
        if (vx0 < (x0 + sx if x0 > 0 else 0) or vy0 < (y0 + sy if y0 > 0 else 0)
                or vx1 > (x1 - sx if x1 < w else w) or vy1 > (y1 - sy if y1 < h else h)):
            self.redraw.emit()

    def _view_moved(self):
        if self.image is not None:
            self._redraw_timer.start()

    def clear(self, message=None):
        """No image (the next one is fitted to the window); message, e.g. 'Loading X...'."""
        self.image = None
        self.size_px = QSize()
        self.message = message
        self.update()
        self.report_cursor()

    def set_mouse(self, p):
        """Where the mouse is (widget coordinates), when it is known without a mouse move
        (e.g. at a drop); None if unknown or outside."""
        self._mouse = QPointF(p) if p is not None and self.rect().contains(p.toPoint()) else None
        self.report_cursor()

    def report_cursor(self):
        self.cursor_pixel.emit(None if self._mouse is None else self.image_pos(self._mouse))

    def fit(self):
        self.fitting = True
        w, h = self._view_size()
        if self.image is None or w == 0 or h == 0:
            return
        self.zoom = min(self.width() / w, self.height() / h)
        self.offset = QPointF((self.width() - w * self.zoom) / 2, (self.height() - h * self.zoom) / 2)
        self.update()
        self.report_cursor()
        self._view_moved()
        self.view_changed.emit()

    def set_view(self, zoom, offset, fitting):
        """Take another canvas's zoom and pan (the image beside, the same size), without
        view_changed."""
        self.zoom, self.offset, self.fitting = zoom, QPointF(offset), fitting
        self.update()
        self.report_cursor()
        self._view_moved()

    def _zoom_about(self, p, factor):
        new = min(max(self.zoom * factor, 1 / 64), 64.0)
        factor = new / self.zoom
        self.offset = p - (p - self.offset) * factor
        self.zoom = new
        self.fitting = False
        self.update()
        self.report_cursor()
        self._view_moved()
        self.view_changed.emit()

    def image_pos(self, p):
        """Widget point -> integer image pixel (x, y), or None outside the image."""
        if self.image is None:
            return None
        u = math.floor((p.x() - self.offset.x()) / self.zoom)
        v = math.floor((p.y() - self.offset.y()) / self.zoom)
        vw, vh = self._view_size()
        if 0 <= u < vw and 0 <= v < vh:
            return self._to_image((u, v))
        return None

    # ---- Qt events ----------------------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(48, 48, 48))
        if self.image is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            p.translate(self.offset)
            p.scale(self.zoom, self.zoom)
            p.setClipRect(QRectF(0, 0, *self._view_size()))
            p.setTransform(self._image_transform(), combine=True)
            p.translate(self.area[0], self.area[1])
            p.scale(self.step, self.step)
            p.drawImage(0, 0, self.image)
            p.resetTransform()
            p.setClipping(False)
            if self.overlay is not None:
                self.overlay.paint(p, self)
        if self.image is not None and self.measure is not None:
            self._paint_measure(p)
        if self.image is not None and self.box is not None:
            self._paint_box(p)
        if self.message:
            p.setPen(QColor(255, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.message)
        p.end()
        if self.overlay is not None and self.image is not None:
            self.painted.emit()

    def resizeEvent(self, event):
        if self.fitting:
            self.fit()
        else:
            self._view_moved()
        super().resizeEvent(event)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self._zoom_about(event.position(), 1.25 ** steps)
            self.activated.emit()
        event.accept()

    def mousePressEvent(self, event):
        self.activated.emit()
        if self._wants_measure(event):
            px = self.image_pos(event.position())
            self._measuring = True
            self.measure = (px, px)
            self.update()
            self.measured.emit(self.measure)
            return
        if event.button() == Qt.LeftButton:
            self._box_from = self._press_at = QPointF(event.position())
        elif event.button() == Qt.RightButton:
            self._right_at = QPointF(event.position())
        elif event.button() == Qt.MiddleButton:
            self._drag_from = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if (self._right_at is not None and not self._measuring and self.image is not None
                and (event.position() - self._right_at).manhattanLength() > 3
                and self.image_pos(self._right_at) is not None):
            px = self.image_pos(self._right_at)      # a right drag measures from where it began
            self._measuring, self.measure = True, (px, px)
        if self._measuring and self.image is not None:
            m = (self.measure[0], self._pixel_clamped(event.position()))
            if m != self.measure:
                self.measure = m
                self.update()
                self.measured.emit(m)
        elif self._box_from is not None and self.image is not None and (
                self.box is not None or (event.position() - self._box_from).manhattanLength() > 3):
            (ax, ay), (bx, by) = self._pixel_clamped(self._box_from), self._pixel_clamped(event.position())
            self.box = (min(ax, bx), min(ay, by), max(ax, bx) + 1, max(ay, by) + 1)
            self.update()
        elif self._drag_from is not None:
            self.offset += event.position() - self._drag_from
            self._drag_from = event.position()
            self.fitting = False
            self.update()
            self._view_moved()
            self.view_changed.emit()
        self._mouse = QPointF(event.position())
        self.report_cursor()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            at, self._right_at = self._right_at, None
            if self._measuring:
                self._measuring = False
            elif at is not None:
                self.menu.emit(event.globalPosition().toPoint())
        elif event.button() == Qt.MiddleButton:
            self._drag_from = None
            self.set_measure_mode(self.measure_mode)      # (its cursor back)
        elif event.button() == Qt.LeftButton and self._measuring:
            self._measuring = False
        elif event.button() == Qt.LeftButton:
            at, self._press_at, self._box_from = self._press_at, None, None
            box, self.box = self.box, None
            if box is not None:
                self.zoom_to_box(box)
                self.boxed.emit(box)
            elif (at is not None and self.image is not None
                    and (event.position() - at).manhattanLength() <= 3 and self.image_pos(at) is not None):
                self.clicked.emit(self.image_xy((at.x() - self.offset.x()) / self.zoom,
                                                (at.y() - self.offset.y()) / self.zoom))

    def mouseDoubleClickEvent(self, event):
        if self._wants_measure(event):    # (the second press of a double click measures again)
            self.mousePressEvent(event)
            return
        if event.button() == Qt.LeftButton:
            self.fit()
            self.activated.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.box is not None:     # give the box up
            self._box_from = self.box = None
            self.update()
            event.accept()
            return
        if event.key() == Qt.Key_Escape and self.measure is not None:
            self.clear_measure()
            event.accept()
            return
        super().keyPressEvent(event)

    def clear_measure(self):
        if self.measure is not None:
            self.measure = None
            self._measuring = False
            self.update()
            self.measured.emit(None)

    def set_measure_mode(self, on):
        self.measure_mode = bool(on)
        if on:
            self.setCursor(Qt.CrossCursor)
        else:
            self.unsetCursor()

    def leaveEvent(self, event):
        self._mouse = None
        self.report_cursor()
