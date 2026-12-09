"""A second movie beside the first (ui_beside): one z bar, B&C and Channels tool for both."""
import os

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from helpers import data, settle, wait_until
from stackview import hyperstack as hs
from stackview.io_open import open_movie
from stackview.presets import Settings
from stackview.ui_main import MainWindow
from stackview.ui_remote import RemoteServer

EXP = os.path.join(data("zscan"), "zarr_set", "Experiments")
ZARR1 = os.path.join(EXP, "H11C12", "Conv_zscan_000.zarr")
ZARR2 = os.path.join(EXP, "H12C13", "Conv_zscan_000.zarr")
DAX = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007.dax")


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1200, 700)
    w.show()
    yield w
    w.close()


def frames_of(path):
    m = open_movie(path)
    try:
        return {f: np.asarray(m.frame(f)) for f in range(m.n_frames)}
    finally:
        m.close()


def beside(win, path):
    results = []
    win.open_beside(path, results.append)
    assert wait_until(lambda: results and not win.beside.loading())
    settle(win)
    return results[0]


def drawn_beside(win, expected):
    """The planes drawn beside are those of the movie beside at the position shown."""
    d = win.beside.doc
    return all(np.array_equal(p, expected[d.file_frame(c=c)]) for c, p in win.beside.planes.items())


def test_the_movie_beside_follows_position_display_and_contrast(win):
    assert win.open_path(ZARR1)
    assert not win.canvas2.isVisible() and not win.close_beside_action.isEnabled()
    assert beside(win, ZARR2) is True
    b, d = win.beside.doc, win.doc
    assert win.canvas2.isVisible() and win.close_beside_action.isEnabled()
    assert win.canvas2.image is not None and b.movie.path == ZARR2
    assert (b.nc, b.nz, b.nt, b.z, b.mode) == (d.nc, d.nz, d.nt, d.z, d.mode) and b.nc == 3
    expected = frames_of(ZARR2)
    assert set(win.beside.planes) == set(d.shown_channels()) and drawn_beside(win, expected)
    assert not np.array_equal(win.planes[0], win.beside.planes[0])     # two rounds: other pixels

    win.set_position(z=2)                      # the one z bar moves both
    settle(win)
    assert wait_until(lambda: not win.beside.loading())
    assert b.z == 2 and drawn_beside(win, expected)

    win.set_display(mode=hs.COLOR)             # one Channels tool for both
    settle(win)
    win.set_position(c=1)
    settle(win)
    assert wait_until(lambda: not win.beside.loading())
    assert b.shown_channels() == [1] and list(win.beside.planes) == [1] and drawn_beside(win, expected)
    win.set_display(mode=hs.COMPOSITE, channels=[0, 2])
    settle(win)
    assert wait_until(lambda: not win.beside.loading())
    assert b.shown_channels() == d.shown_channels() == [0, 2] and sorted(win.beside.planes) == [0, 2]

    d.set_display_range(100, 200, c=0)         # one B&C for both
    win.render()
    assert (b.channels[0].lo, b.channels[0].hi) == (100, 200)
    assert [(c.lo, c.hi) for c in b.channels] == [(c.lo, c.hi) for c in d.channels]


def test_one_view_for_both_images(win):
    assert win.open_path(ZARR1)
    beside(win, ZARR2)
    assert win.canvas.size() == win.canvas2.size()
    assert (win.canvas2.zoom, win.canvas2.offset) == (win.canvas.zoom, win.canvas.offset)
    QTest.mouseDClick(win.canvas, Qt.LeftButton)          # (fit)
    win.canvas._zoom_about(QPointF(40, 30), 2.0)          # a wheel zoom on the left ...
    assert win.canvas2.zoom == win.canvas.zoom and win.canvas2.offset == win.canvas.offset and not win.canvas2.fitting
    QTest.mousePress(win.canvas2, Qt.MiddleButton, Qt.NoModifier, QPoint(50, 50))    # ... a pan on the right
    QTest.mouseMove(win.canvas2, QPoint(80, 70))
    QTest.mouseRelease(win.canvas2, Qt.MiddleButton, Qt.NoModifier, QPoint(80, 70))
    assert win.canvas.offset == win.canvas2.offset and win.canvas.zoom == win.canvas2.zoom
    assert wait_until(lambda: win.beside.canvas.area == win.canvas.area or win.canvas.step == 1)
    win.fit_to_window()
    assert win.canvas2.fitting and win.canvas2.zoom == win.canvas.zoom


def test_the_status_bar_gives_the_value_beside(win):
    assert win.open_path(ZARR1)
    beside(win, ZARR2)
    win._cursor_moved((5, 7))
    text = win.pixel_label.text()
    assert text.startswith("x=5, y=7, value=") and " | beside: " in text
    v = {c: int(p[7, 5]) for c, p in win.beside.planes.items()}
    names = win.doc.channel_names()
    assert text.endswith(", ".join(f"{names[c]}:{x}" for c, x in v.items()))


def test_a_movie_of_another_frame_count_says_so_and_close_beside(win):
    assert win.open_path(ZARR1)
    beside(win, DAX)                           # 180 frames beside 120
    assert win.beside.doc is not None and "cannot be shown at the same position" in win.canvas2.message
    assert win.beside.planes == {} and not win.beside.loading()
    win.set_position(z=3)
    settle(win)
    assert "cannot be shown" in win.canvas2.message
    win.beside.close()
    assert win.beside.doc is None and not win.canvas2.isVisible() and not win.close_beside_action.isEnabled()
    win.set_position(z=4)                      # the window goes on alone
    settle(win)
    assert win.doc.z == 4 and win.canvas.image is not None


def test_a_new_movie_shown_is_mirrored_and_close_leaves_the_movie_beside(win):
    assert win.open_path(ZARR1)
    beside(win, ZARR2)
    win.set_position(z=5)
    settle(win)
    assert win.open_path(DAX)                  # 180 frames: not at the same position
    assert "cannot be shown" in win.canvas2.message
    assert win.open_path(ZARR1)
    assert wait_until(lambda: not win.beside.loading())
    assert win.beside.doc.z == win.doc.z and drawn_beside(win, frames_of(ZARR2))
    win.close_document()
    assert win.beside.doc is not None and "open an image stack on the left" in win.canvas2.message


def test_a_failed_open_beside_is_a_note_and_a_newer_one_wins(win, tmp_path):
    assert win.open_path(ZARR1)
    missing = str(tmp_path / "nothing.zarr")
    assert beside(win, missing) is False
    assert any("nothing.zarr" in n for n in win.notes()) and win.beside.doc is None
    assert not win.canvas2.isVisible()
    beside(win, ZARR2)
    assert beside(win, missing) is False       # the movie beside stays
    assert win.beside.doc.movie.path == ZARR2 and win.canvas2.isVisible()
    results = []
    win.beside._done = results.append          # an open waiting for its metadata ...
    win.beside.close()                         # ... is told when Close Beside comes first
    assert results == [None]


def test_drop_on_the_image_beside_opens_beside(win):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtGui import QDropEvent

    def drop(win, path, at):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(path)])
        win.dropEvent(QDropEvent(QPointF(at), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    assert win.open_path(ZARR1)
    beside(win, ZARR2)
    win.beside.close()
    beside(win, ZARR2)
    seen = []
    win.open_beside = lambda path, *a, **k: seen.append(path)
    centre = win.canvas2.mapTo(win, win.canvas2.rect().center())
    drop(win, ZARR1, centre)
    assert wait_until(lambda: seen) and [os.path.normpath(p) for p in seen] == [ZARR1]
    assert win.doc.movie.path == ZARR1


def test_the_files_menu_opens_beside(win, monkeypatch):
    assert win.open_path(ZARR1)
    tree = win.browser.tree
    assert wait_until(lambda: win.browser.shown_path == ZARR1)
    index = tree.currentIndex()
    rect = tree.visualRect(index)
    QTest.mousePress(tree.viewport(), Qt.RightButton, Qt.NoModifier, rect.center())   # the current row stays
    assert tree.currentIndex() == index
    shown = []

    def run(menu, pos):
        shown.append([a.text() for a in menu.actions()])
        menu.actions()[0].trigger()
    monkeypatch.setattr(win.browser, "exec_menu", run)
    opened = []
    win.browser.beside_requested.connect(opened.append)
    win.browser._row_menu(rect.center())
    assert shown == [["Open Beside"]] and opened == [ZARR1]


def test_remote_beside(win):
    from test_remote import cli
    win.server = RemoteServer(win)
    assert cli("beside", ZARR2)["ok"] is False                 # no movie shown yet
    assert cli("open", ZARR1)["ok"]
    st = cli("beside", ZARR2, "--no-raise")
    assert st["ok"] and st["beside"]["path"] == ZARR2 and st["beside"]["frames"] == st["movie"]["frames"]
    assert win.canvas2.image is not None
    out = os.path.join(os.environ["STACKVIEW_CONFIG_DIR"], "..", "both.png")
    snap = cli("snapshot", os.path.abspath(out))
    assert snap["ok"] and snap["width"] > win.canvas.width() + win.canvas2.width() - 10
    assert cli("beside", "--close")["beside"] is None and not win.canvas2.isVisible()
    assert cli("beside")["ok"] is False
