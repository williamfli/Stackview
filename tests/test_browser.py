"""The Files dock in the main window (offscreen)."""
import json
import os
import shutil
import time

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import DATA, wait_until
from stackview.presets import Settings
from stackview.ui_browser import PATH_ROLE
from stackview.ui_main import MainWindow

DAX_SET = os.path.join(DATA, "zscan", "dax_set", "Experiments")
ZARR_SET = os.path.join(DATA, "zscan", "zarr_set", "Experiments")


def pause(seconds):
    wait_until(lambda: False, seconds)


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.opens = []
    real = w.open_path

    def counting(path, *a, **k):
        w.opens.append(path)
        return real(path, *a, **k)
    w.open_path = counting
    w.browser.open_requested.disconnect()
    w.browser.open_requested.connect(w._open_from_browser)
    w.resize(1100, 750)
    w.show()
    yield w
    w.close()


def current(w):
    return w.browser.tree.currentIndex().data(PATH_ROLE)


def test_open_shows_movie_in_tree_without_reopening(win, config_dir):
    movie = os.path.join(DAX_SET, "H2U3", "Conv_zscan_007.dax")
    assert win.open_path(movie)
    assert win.browser.root == DAX_SET
    assert wait_until(lambda: current(win) == movie)
    pause(0.4)
    assert win.opens == [movie] and win.errors == []
    saved = json.loads((config_dir / "settings.json").read_text())
    assert saved["browser_root"] == DAX_SET and saved["last_dir"] == os.path.dirname(movie)
    tree = win.browser.tree
    assert [tree.model().index(r, 0).data() for r in range(2)] == ["H1U2", "H2U3"]
    assert tree.isExpanded(tree.currentIndex().parent())
    assert win.open_path(movie[:-4] + ".inf")         # another route to the same movie
    assert wait_until(lambda: current(win) == movie)


def test_click_through_keeps_position_and_view_for_same_layout(win):
    a = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007.dax")
    b = os.path.join(DAX_SET, "H2U3", "Conv_zscan_007.dax")
    assert win.open_path(a)
    assert wait_until(lambda: current(win) == a)
    win.dims.sliders["z"].setValue(7)
    win.dims.sliders["c"].setValue(2)
    win.flush()
    win.canvas._zoom_about(QPointF(30, 30), 1.25 ** 3)
    zoom, offset = win.canvas.zoom, win.canvas.offset
    m = win.browser.model
    h2 = m.index(1, 0)
    win.browser.tree.expand(h2)
    assert wait_until(lambda: m.rowCount(h2) == 1)
    idx = m.index(0, 0, h2)
    t = time.perf_counter()
    QTest.mouseClick(win.browser.tree.viewport(), Qt.LeftButton, Qt.NoModifier,
                     win.browser.tree.visualRect(idx).center())
    print(f"\nclick -> movie shown in {(time.perf_counter() - t) * 1e3:.0f} ms")
    assert win.opens == [a, b] and win.doc.movie.path == b
    assert (win.doc.c, win.doc.z, win.doc.t) == (2, 7, 0)
    assert win.canvas.zoom == zoom and win.canvas.offset == offset
    assert win.shown[1:4] == (2, 7, 0) and win.doc.movie.path == b
    # another layout (3 x 40) opens fresh: fitted, at the middle z (3 channels: the same channel)
    z = os.path.join(ZARR_SET, "H11C12", "Conv_zscan_000.zarr")
    assert win.open_path(z)
    assert win.browser.root == ZARR_SET and win.canvas.fitting
    assert (win.doc.c, win.doc.z, win.doc.t) == (2, 20, 0)
    assert wait_until(lambda: current(win) == z)


def test_next_previous_movie_shortcuts(win, tmp_path):
    folder = tmp_path / "Exp" / "R1"
    folder.mkdir(parents=True)
    src = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007")
    for i in (0, 1, 2, 10):
        for ext in (".dax", ".inf", ".xml", ".off", ".power"):    # the sidecars are never listed
            shutil.copy(src + ext, folder / f"Conv_zscan_{i}{ext}")
    assert win.open_path(str(folder / "Conv_zscan_1.dax"))
    assert wait_until(lambda: current(win) == str(folder / "Conv_zscan_1.dax"))
    assert win.browser.model.rowCount(win.browser.tree.currentIndex().parent()) == 4
    win.canvas.setFocus()
    for _ in range(2):                    # two quick presses: only the last one opens
        QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    assert len(win.opens) == 1
    assert wait_until(lambda: len(win.opens) == 2, 1.0)
    pause(0.3)
    assert win.opens[-1] == str(folder / "Conv_zscan_10.dax") and len(win.opens) == 2
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)   # the last one: nothing
    pause(0.4)
    assert len(win.opens) == 2
    slider = win.dims.sliders["z"]
    slider.setValue(40)
    win.flush()
    slider.setFocus()                     # works with the slider focused; its keys still work
    QTest.keyClick(slider, Qt.Key_PageDown)          # a horizontal QSlider: PgDown goes down
    QTest.keyClick(slider, Qt.Key_Right, Qt.ControlModifier)
    win.flush()
    assert slider.value() == 40 - slider.pageStep() + 1
    QTest.keyClick(slider, Qt.Key_Comma, Qt.ControlModifier)
    assert wait_until(lambda: len(win.opens) == 3, 1.0)
    assert win.opens[-1] == str(folder / "Conv_zscan_2.dax") and win.errors == []
    assert win.doc.z == 40 - slider.pageStep() + 1      # same layout: same z


def test_holding_next_movie_opens_only_where_it_is_released(win, tmp_path):
    """Ctrl+. held: the shortcut repeats after the system's repeat delay (0.5 s by default),
    longer than the pause before a step opens; only the movie where it is released opens."""
    folder = tmp_path / "Exp" / "R1"
    folder.mkdir(parents=True)
    src = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007")
    for i in range(4):
        for ext in (".dax", ".inf", ".xml"):
            shutil.copy(src + ext, folder / f"Conv_zscan_{i}{ext}")
    assert win.open_path(str(folder / "Conv_zscan_0.dax"))
    assert wait_until(lambda: current(win) == str(folder / "Conv_zscan_0.dax"))
    win.canvas.setFocus()
    QTest.keyPress(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    pause(0.5)
    assert len(win.opens) == 1 and current(win) == str(folder / "Conv_zscan_1.dax")
    for _ in range(2):                    # the repeats
        QTest.keyPress(win.canvas, Qt.Key_Period, Qt.ControlModifier)
        pause(0.033)
    pause(0.3)
    assert len(win.opens) == 1
    QTest.keyRelease(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    assert wait_until(lambda: len(win.opens) == 2, 1.0)
    pause(0.3)
    assert win.opens[-1] == str(folder / "Conv_zscan_3.dax") and len(win.opens) == 2


def test_a_movie_picked_in_file_open_wins_over_a_step_still_to_open(win, tmp_path, monkeypatch):
    """Ctrl+. then at once File > Open (its dialog open longer than the step's pause): the
    movie picked stays, even while its folder is still being listed (slowly, as on the NAS)."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialog, QFileDialog
    exp = tmp_path / "Exp"
    src = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007")
    for rnd in ("R1", "R2"):
        (exp / rnd).mkdir(parents=True)
        for i in (0, 1):
            for ext in (".dax", ".inf", ".xml"):
                shutil.copy(src + ext, exp / rnd / f"Conv_zscan_{i}{ext}")
    first, picked = str(exp / "R1" / "Conv_zscan_0.dax"), str(exp / "R2" / "Conv_zscan_0.dax")
    assert win.open_path(first) and wait_until(lambda: current(win) == first)
    lister = win.browser.model._lister
    real = lister.list_folder
    lister.list_folder = lambda path: (time.sleep(0.5), real(path))[1]

    def pick(*a, **k):
        dlg = QDialog(win)
        QTimer.singleShot(400, dlg.accept)
        dlg.exec()
        return picked, ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    win.browser.step_movie(+1)
    win.open_dialog()
    assert win.doc.movie.path == picked
    assert wait_until(lambda: current(win) == picked, 3)
    pause(0.4)
    assert win.opens == [first, picked] and win.doc.movie.path == picked


def test_the_slider_keeps_the_keyboard_when_the_next_movie_opens(win, tmp_path):
    folder = tmp_path / "Exp" / "R1"
    folder.mkdir(parents=True)
    src = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007")
    for i in (0, 1):
        for ext in (".dax", ".inf", ".xml"):
            shutil.copy(src + ext, folder / f"Conv_zscan_{i}{ext}")
    assert win.open_path(str(folder / "Conv_zscan_0.dax"))
    s = win.dims.sliders["z"]
    s.setFocus()
    QTest.keyClick(s, Qt.Key_Right)
    win.flush()
    assert win.doc.z == 31
    QTest.keyClick(s, Qt.Key_Period, Qt.ControlModifier)          # the next movie, same layout
    assert wait_until(lambda: len(win.opens) == 2, 2.0) and win.doc.z == 31
    assert win.focusWidget() is win.dims.sliders["z"]
    QTest.keyClick(win.focusWidget(), Qt.Key_Right)                # and the arrows step on
    win.flush()
    assert win.doc.z == 32 and win.shown[2] == 32
    assert win.open_path(os.path.join(ZARR_SET, "H11C12", "Conv_zscan_000.zarr"))   # 40 z: new sliders
    assert win.focusWidget() is win.dims.sliders["z"] and win.doc.z == 20


def test_a_remembered_root_with_a_nul_starts_empty(qapp, config_dir):
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "settings.json").write_text(json.dumps({"browser_root": "D:\\user\u0000x"}))
    w = MainWindow(Settings())
    assert w.browser.root is None and w.note_label.toolTip() == ""
    w.close()


def test_root_is_restored_and_a_missing_one_is_quiet(qapp, tmp_path):
    s = Settings()
    assert s.set_browser_root(ZARR_SET)
    w = MainWindow(Settings())
    assert w.browser.path_edit.text() == ZARR_SET                # at once; the rows once the listing
    assert wait_until(lambda: w.browser.root == ZARR_SET)        # cache is read (after the first paint)
    assert wait_until(lambda: w.browser.model.rowCount() == 2)
    w.close()
    for gone in (tmp_path / "gone", tmp_path / "a_file"):       # no longer there, or not a folder
        if gone.name == "a_file":
            gone.write_bytes(b"")
        assert Settings().set_browser_root(str(gone))
        w = MainWindow(Settings())
        w.errors = []
        w.show_error = lambda title, msg: w.errors.append((title, msg))
        assert wait_until(lambda: w.started() and w.browser.root is None    # starts empty, without a note
                          and w.browser.path_edit.text() == "")
        QApplication.processEvents()
        assert w.browser.note.isHidden() and w.browser.path_edit.text() == ""
        assert w.browser.model.rowCount() == 0 and w.errors == [] and w.note_label.toolTip() == ""
        w.close()
        assert Settings().browser_root == str(gone)              # kept: the share may come back
    w = MainWindow(Settings())                                   # a folder typed later: noted
    w.browser.path_edit.setText(str(tmp_path / "gone"))
    w.browser._go_typed()
    assert wait_until(lambda: "Cannot list" in w.browser.note.text())
    w.close()


def test_failed_open_from_browser_is_a_note(win, tmp_path):
    folder = tmp_path / "Exp" / "R1"
    folder.mkdir(parents=True)
    (folder / "broken.dax").write_bytes(b"\0" * 10)          # no .inf
    good = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007.dax")
    assert win.open_path(good)
    win.browser.set_root(str(tmp_path / "Exp"), by_user=True)
    m = win.browser.model
    assert wait_until(lambda: m.rowCount() == 1)
    r1 = m.index(0, 0)
    win.browser.tree.expand(r1)
    assert wait_until(lambda: m.rowCount(r1) == 1)
    QTest.mouseClick(win.browser.tree.viewport(), Qt.LeftButton, Qt.NoModifier,
                     win.browser.tree.visualRect(m.index(0, 0, r1)).center())
    assert win.errors == [] and "No .inf file" in win.note_label.toolTip()
    assert win.doc.movie.path == good
    assert Settings().browser_root == str(tmp_path / "Exp")


def test_a_failed_open_from_the_files_keeps_the_notes_of_the_movie_shown(win, tmp_path):
    folder = tmp_path / "Exp" / "R1"
    folder.mkdir(parents=True)
    src = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007")
    shutil.copy(src + ".dax", folder / "short.dax")
    shutil.copy(src + ".xml", folder / "short.xml")
    inf = open(src + ".inf").read().replace("number of frames = 180", "number of frames = 200")
    (folder / "short.inf").write_text(inf)
    (folder / "broken.dax").write_bytes(b"\0" * 10)          # no .inf
    assert win.open_path(str(folder / "short.dax"))
    warning = "short.dax: .inf says 200 frames, file holds 180.00; using 180."
    assert warning in win.note_label.toolTip()
    win._open_from_browser(str(folder / "broken.dax"))
    tip = win.note_label.toolTip()
    assert warning in tip and "Could not open broken.dax" in tip and win.doc.movie.path == str(folder / "short.dax")
    win._open_from_browser(str(folder / "broken.dax"))       # once, not twice
    assert win.note_label.toolTip().count("Could not open broken.dax") == 1
    win.dims.sliders["z"].setValue(3)
    win.flush()
    assert win.open_path(str(folder / "short.dax"))
    assert "Could not open" not in win.note_label.toolTip()


def test_files_dock_can_be_shown_again(win):
    assert win.files_dock.isVisible()
    act = win.files_dock.toggleViewAction()
    act.trigger()
    assert not win.files_dock.isVisible()
    act.trigger()
    assert win.files_dock.isVisible()
    names = [a.text() for a in win.menuBar().actions()[0].menu().actions()]
    assert "&Next Stack in Folder" in names and "&Previous Stack in Folder" in names


@pytest.mark.async_view
def test_a_bc_control_keeps_the_keyboard_when_another_movie_opens(win):
    """The B&C controls are disabled while a new movie's planes load: the keyboard focus
    comes back to the control afterwards and never goes to the Files path bar."""
    from helpers import settle
    assert win.open_path(os.path.join(DAX_SET, "H1U2", "Conv_zscan_007.dax")) and settle(win)
    nxt = [os.path.join(DAX_SET, "H2U3", "Conv_zscan_007.dax"), os.path.join(ZARR_SET, "H11C12", "Conv_zscan_000.zarr")]
    for control, path in zip((win.contrast.auto_button, win.contrast.sliders["Maximum"]), nxt):
        control.setFocus()
        assert win.focusWidget() is control
        assert win.open_path(path) and not control.isEnabled()
        assert win.focusWidget() is not win.browser.path_edit
        assert settle(win) and control.isEnabled() and win.focusWidget() is control
    s = win.contrast.sliders["Maximum"]
    before = s.value()
    QTest.keyClick(s, Qt.Key_Left)
    assert s.value() == before - 1 and win.browser.path_edit.text() == win.browser.root


def test_a_movie_step_waits_for_a_dialog_to_close(win, tmp_path):
    """The next movie opens after a pause: when a dialog opened meanwhile (here Stack to
    Hyperstack), only once it is closed, so the dialog acts on the movie it was opened for."""
    from PySide6.QtCore import QTimer
    folder = tmp_path / "Exp" / "R1"
    folder.mkdir(parents=True)
    src = os.path.join(DAX_SET, "H1U2", "Conv_zscan_007")
    for i in (0, 1):
        for ext in (".dax", ".inf", ".xml"):
            shutil.copy(src + ext, folder / f"Conv_zscan_{i}{ext}")
    first, second = str(folder / "Conv_zscan_0.dax"), str(folder / "Conv_zscan_1.dax")
    assert win.open_path(first) and wait_until(lambda: current(win) == first)
    win.canvas.setFocus()
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)      # opens after a pause
    seen = []

    def close_dialog():
        seen.append((win.doc.movie.path, len(win.opens)))
        QApplication.activeModalWidget().reject()
    QTimer.singleShot(600, close_dialog)
    win.stack_to_hyperstack()
    assert seen == [(first, 1)]
    assert wait_until(lambda: len(win.opens) == 2, 2.0) and win.opens[-1] == second and win.errors == []
