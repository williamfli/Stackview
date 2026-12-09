"""The StackView icon: a stack of three image planes (the channels), drawn with Qt.

    python -m stackview.icon            writes stackview.ico beside this file (the window,
                                        taskbar and shortcut icon) and docs/icon.png (256 px)

The app only loads stackview.ico (app_icon); drawing happens when this module is run."""
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
ICO = os.path.join(HERE, "stackview.ico")
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
PLANES = ((66, 133, 244), (52, 199, 120), (240, 80, 90))       # bottom to top: 488, 647, 750 nm


def app_icon():
    """The icon as a QIcon (empty if the file is missing)."""
    from PySide6.QtGui import QIcon
    return QIcon(ICO) if os.path.exists(ICO) else QIcon()


def draw(size):
    """The icon as a QImage of size x size pixels."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 256.0, size / 256.0)
    back = QLinearGradient(0, 0, 0, 256)
    back.setColorAt(0, QColor(38, 44, 60))
    back.setColorAt(1, QColor(14, 17, 26))
    path = QPainterPath()
    path.addRoundedRect(QRectF(8, 8, 240, 240), 52, 52)
    p.fillPath(path, back)
    small = size < 40
    half_w, half_h = (96, 46) if not small else (100, 50)
    step = 44 if not small else 46
    cx, base = 128, 172 if not small else 174
    for k, (r, g, b) in enumerate(PLANES):
        cy = base - k * step
        plane = QPolygonF([QPointF(cx, cy - half_h), QPointF(cx + half_w, cy), QPointF(cx, cy + half_h),
                           QPointF(cx - half_w, cy)])
        fill = QLinearGradient(cx - half_w, cy, cx + half_w, cy)
        fill.setColorAt(0, QColor(r, g, b))
        fill.setColorAt(1, QColor(min(255, r + 50), min(255, g + 50), min(255, b + 50)))
        p.setPen(QPen(QColor(255, 255, 255, 150 if not small else 90), 3 if not small else 5, Qt.SolidLine, Qt.RoundCap,
                      Qt.RoundJoin))
        p.setBrush(fill)
        p.drawPolygon(plane)
    if not small:                      # a few spots on the top plane
        cy = base - 2 * step
        p.setPen(Qt.NoPen)
        for dx, dy, rad in ((-34, 2, 7), (10, -14, 5), (38, 6, 6), (-2, 18, 4.5)):
            p.setBrush(QColor(255, 255, 255, 60))
            p.drawEllipse(QPointF(cx + dx, cy + dy), rad * 1.9, rad * 1.1)
            p.setBrush(QColor(255, 255, 255, 240))
            p.drawEllipse(QPointF(cx + dx, cy + dy), rad, rad * 0.6)
    p.end()
    return img


def _png(img):
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(data)


def write(path=ICO, png=None):
    """Write the .ico (one PNG image per size) and, if asked, a 256 px .png."""
    images = [_png(draw(s)) for s in SIZES]
    offset = 6 + 16 * len(images)
    head, body = struct.pack("<HHH", 0, 1, len(images)), b""
    for s, data in zip(SIZES, images):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset + len(body))
        body += data
    with open(path, "wb") as f:
        f.write(head + body)
    if png:
        draw(256).save(png, "PNG")


if __name__ == "__main__":
    from PySide6.QtGui import QGuiApplication
    app = QGuiApplication.instance() or QGuiApplication([])
    write(ICO, os.path.join(os.path.dirname(HERE), "docs", "icon.png"))
    print(ICO)
