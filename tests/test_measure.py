"""The measuring line: start and end pixel, and the length between them."""
import math
import os

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from helpers import data, settle, wait_until
from stackview.presets import Settings
from stackview.ui_main import MainWindow
from stackview.ui_remote import RemoteServer

EXP = os.path.join(data("zscan"), "zarr_set", "Experiments")
ZARR1 = os.path.join(EXP, "H11C12", "Conv_zscan_000.zarr")
ZARR2 = os.path.join(EXP, "H12C13", "Conv_zscan_000.zarr")
DAX = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007.dax")
OTHER_SIZE = data("sa_test_300x200.dax")


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1000, 700)
    w.show()
    yield w
    w.close()


def drag(canvas, a, b, mods=Qt.ShiftModifier, button=Qt.LeftButton):
    QTest.mousePress(canvas, button, mods, a)
    QTest.mouseMove(canvas, b)
    QTest.mouseRelease(canvas, button, mods, b)


def pixel(canvas, p):
    return canvas.image_pos(p.toPointF())


def test_shift_drag_measures_without_panning(win):
    assert win.open_path(ZARR1)
    c = win.canvas
    a, b = c.rect().center() - QPoint(60, 40), c.rect().center() + QPoint(90, 30)
    offset = QPointF(c.offset)
    seen = []
    c.measured.connect(seen.append)
    drag(c, a, b)
    (x0, y0), (x1, y1) = c.measure
    assert (x0, y0) == pixel(c, a) and (x1, y1) == pixel(c, b) and c.offset == offset
    length = math.hypot(x1 - x0, y1 - y0)
    assert c.measure_text() == f"start ({x0}, {y0})  end ({x1}, {y1})  length {length:.2f} px"
    assert seen[0] == ((x0, y0), (x0, y0)) and seen[-1] == c.measure
    drag(c, a + QPoint(5, 5), b - QPoint(5, 5), Qt.NoModifier, Qt.MiddleButton)     # a middle drag pans, the line stays
    assert c.offset != offset and c.measure == ((x0, y0), (x1, y1))
    c.setFocus()
    QTest.keyClick(c, Qt.Key_Escape)
    assert c.measure is None and c.measure_text() == "" and seen[-1] is None


def test_the_measure_tool_measures_with_a_plain_drag_and_the_end_stays_on_the_image(win):
    assert win.open_path(ZARR1)
    c = win.canvas
    win.set_measure_mode(True)
    assert win.measure_action.isChecked() and c.measure_mode and win.canvas2.measure_mode
    a = c.rect().center()
    offset = QPointF(c.offset)
    drag(c, a, QPoint(c.width() + 50, -50), Qt.NoModifier)     # dragged off the image: its corner
    assert c.offset == offset
    assert c.measure[0] == pixel(c, a) and c.measure[1] == (c.size_px.width() - 1, 0)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, QPoint(1, 1))   # off the image (fitted: grey bars)
    if c.image_pos(QPoint(1, 1).toPointF()) is None:
        assert c.measure[1] == (c.size_px.width() - 1, 0)    # nothing new measured there
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, QPoint(1, 1))
    win.set_measure_mode(False)
    assert not c.measure_mode and not win.measure_action.isChecked()
    win.clear_measure()
    assert c.measure is None


def test_the_line_stays_for_the_same_frame_size_and_goes_for_another(win):
    assert win.open_path(ZARR1)
    c = win.canvas
    drag(c, c.rect().center(), c.rect().center() + QPoint(40, 0))
    m = c.measure
    win.set_position(z=3)
    settle(win)
    assert c.measure == m
    assert win.open_path(ZARR2)               # the same frame size: kept
    assert c.measure == m
    assert win.open_path(DAX)                 # another layout, the same frame size: kept
    assert c.measure == m
    assert win.open_path(OTHER_SIZE)          # 300 x 200: dropped
    assert c.measure is None


def test_one_measurement_on_both_images(win):
    assert win.open_path(ZARR1)
    results = []
    win.open_beside(ZARR2, results.append)
    assert wait_until(lambda: results and not win.beside.loading())
    settle(win)
    c, c2 = win.canvas, win.canvas2
    drag(c, c.rect().center(), c.rect().center() + QPoint(30, 50))
    assert c2.measure == c.measure is not None
    drag(c2, c2.rect().center(), c2.rect().center() - QPoint(20, 10))   # measured on the right too
    assert c.measure == c2.measure and c.measure[0] == pixel(c2, c2.rect().center())
    win.clear_measure()
    assert c.measure is None and c2.measure is None


def test_remote_status_gives_the_measurement(win):
    from test_remote import cli
    win.server = RemoteServer(win)
    assert cli("open", ZARR1, "--no-raise")["ok"]
    assert cli("status")["measure"] is None
    c = win.canvas
    drag(c, c.rect().center(), c.rect().center() + QPoint(30, 40))
    st = cli("status")["measure"]
    (x0, y0), (x1, y1) = c.measure
    assert st == {"start": [x0, y0], "end": [x1, y1], "length": round(math.hypot(x1 - x0, y1 - y0), 3)}


def test_rotating_the_view_turns_the_display_and_keeps_the_images_pixels(win):
    assert win.open_path(OTHER_SIZE)                      # 300 x 200: a quarter turn shows it 200 x 300
    c = win.canvas
    w, h = c.size_px.width(), c.size_px.height()
    p = c.rect().center() + QPoint(15, -25)
    x, y = pixel(c, p)
    win.rotate_view(+1)
    assert c.rotation == 1 and c._view_size() == (h, w)
    u = math.floor((p.x() - c.offset.x()) / c.zoom)
    v = math.floor((p.y() - c.offset.y()) / c.zoom)
    assert pixel(c, p) == (v, h - 1 - u)                  # the pixel shown there, in the image's own x, y
    win.rotate_view(-1)
    assert c.rotation == 0 and pixel(c, p) == (x, y)


def test_a_drag_boxes_zoom_and_contrast_a_right_drag_measures_and_a_right_click_gives_the_menu(win):
    from stackview.contrast import auto_adjust, plane_stats
    assert win.open_path(ZARR1)
    c = win.canvas
    a, b = c.rect().center() - QPoint(150, 100), c.rect().center() - QPoint(70, 40)
    (x0, y0), (x1, y1) = pixel(c, a), pixel(c, b)
    drag(c, a, b, Qt.NoModifier)
    mid = c._centre(((x0 + x1) // 2, (y0 + y1) // 2)) - QPointF(c.rect().center())
    assert c.box is None and mid.manhattanLength() < 2 * c.zoom + 2      # the box is in the middle
    assert c.zoom == pytest.approx(min(c.width() / (x1 - x0 + 1), c.height() / (y1 - y0 + 1)) / 3)
    part = win.doc.plane()[y0:y1 + 1, x0:x1 + 1]
    lo, hi = auto_adjust(plane_stats(part), 0)[1]
    assert win.doc.display_range() == (round(lo), round(hi))
    drag(c, a, b, Qt.NoModifier, Qt.RightButton)
    assert c.measure == (pixel(c, a), pixel(c, b)) and not hasattr(win, "_menu")
    drag(c, a, a, Qt.NoModifier, Qt.RightButton)           # no drag: the menu, the line stays
    assert win.measure_action in win._menu.actions() and c.measure is not None
    win._menu.close()


def test_the_open_dialog_lists_a_folder_in_the_background_and_picks_a_store_whole(qapp):
    from stackview.ui_main import _OpenDialog
    dlg = _OpenDialog(None, "Open image stack", os.path.dirname(ZARR1))
    assert dlg.bar.isVisibleTo(dlg) and dlg.rows.count() == 0          # listing: the bar, no rows yet
    assert wait_until(lambda: dlg.rows.count() > 0) and not dlg.bar.isVisibleTo(dlg)
    names = [dlg.rows.item(i).text() for i in range(dlg.rows.count())]
    dlg.rows.setCurrentRow(names.index(os.path.basename(ZARR1)))
    dlg._open_row()
    assert dlg.result() == 1 and os.path.normpath(dlg.path) == os.path.normpath(ZARR1)
