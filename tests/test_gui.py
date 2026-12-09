"""Offscreen tests of the Qt UI."""
import json
import os

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QImage, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QStyleOptionDockWidget, QTabBar

from helpers import data, settle, wait_until
from make_data import damage_chunk, expected, movie, write_dax, write_hal_v2
from stackview import contrast as C
from stackview import hyperstack as hs
from stackview.presets import LAST_USED, Settings
from stackview.render import index8
from stackview.ui_contrast import HistogramPlot, SetRangeDialog
from stackview.ui_main import MainWindow

ZSCAN_DAX = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007.dax")   # 3 colours
ZSCAN_DAX2 = os.path.join(data("zscan"), "dax_set", "Experiments", "H2U3", "Conv_zscan_007.dax")  # same layout


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(900, 700)
    w.show()
    yield w
    w.close()


def run_modal(action):
    """Run action(dialog) on the next modal dialog that opens."""
    def go():
        action(QApplication.activeModalWidget())
    QTimer.singleShot(0, go)


def test_open_view_and_status(win, gen):
    assert win.open_path(gen["hal_v2"])
    assert "hal_like_v2.zarr" in win.windowTitle() and "10 frames" in win.windowTitle()
    assert list(win.dims.sliders) == ["frame"]
    assert (win.canvas.image.width(), win.canvas.image.height()) == (64, 48)
    assert win.position_label.text() == "6/10"      # v2: a movie opens at its middle plane
    win.dims.sliders["frame"].setValue(3)
    win.flush()
    assert win.doc.plane_index() == 3 and win.position_label.text() == "4/10"
    win._cursor_moved((5, 2))
    assert win.pixel_label.text() == f"x=5, y=2, value={4096 * 3 + 64 * 2 + 5}"
    win._cursor_moved(None)
    assert win.pixel_label.text() == ""
    # canvas: fit, wheel-style zoom about a point, pixel mapping
    win.canvas.fit()
    z = win.canvas.zoom
    win.canvas._zoom_about(QPointF(10, 10), 1.25)
    assert win.canvas.zoom == pytest.approx(z * 1.25) and not win.canvas.fitting
    win.canvas._zoom_about(QPointF(0, 0), 1.0 / win.canvas.zoom)
    assert win.canvas.zoom == pytest.approx(1.0)
    off = win.canvas.offset
    assert win.canvas.image_pos(QPointF(off.x() + 7.5, off.y() + 3.2)) == (7, 3)
    assert win.errors == []


def test_reader_warning_is_shown(win, gen):
    assert win.open_path(gen["truncated"])
    assert win.doc.n_planes == 7 and "using 7" in win.note_label.toolTip()
    win.open_path(gen["le"])
    assert win.note_label.text() == ""


def test_open_errors_do_not_crash(win, gen, tmp_path):
    assert not win.open_path(gen["empty"])
    assert not win.open_path(str(tmp_path / "missing.dax"))
    assert len(win.errors) == 2 and "No image data" in win.errors[0][1]
    assert win.doc is None


def test_unreadable_frame_is_reported_and_never_shown_stale(win, tmp_path):
    """A chunk cut short by a HAL crash: the canvas, status bar and slider must agree."""
    root = write_hal_v2(str(tmp_path / "crash.zarr"), movie(6))
    damage_chunk(root, 4)                            # v2: not the middle plane (3), shown at open
    assert win.open_path(root)
    win._cursor_moved((1, 0))
    assert win.pixel_label.text() == f"x=1, y=0, value={4096 * 3 + 1}"
    win.dims.sliders["frame"].setValue(4)            # file frame 5: unreadable
    win.flush()
    assert win.doc.plane_index() == 4 and win.dims.value_labels["frame"].text() == "5/6"
    assert win.position_label.text() == "5/6  unreadable"
    assert win.planes == {} and win.pixel_label.text() == ""
    assert "Frame 5 could not be read" in win.note_label.toolTip()
    assert "Frame 5 could not be read" in win.canvas.message
    assert not np.asarray(win.canvas.image.constBits()).any()   # blank, not frame 4
    win.contrast.auto()                               # B&C keeps working
    win.contrast.reset()
    assert win.contrast.apply_set(10, 20)
    win._cursor_moved((1, 0))
    assert win.pixel_label.text() == ""
    win.dims.sliders["frame"].setValue(5)             # the next frame reads again
    win.flush()
    assert win.position_label.text() == "6/6" and win.canvas.message is None
    assert win.note_label.toolTip() == ""
    win._cursor_moved((1, 0))
    assert win.pixel_label.text() == f"x=1, y=0, value={4096 * 5 + 1}"
    assert win.convert(2, 3, 1, 0, hs.COMPOSITE)       # frame 5 is c=1 of z=3
    win.dims.sliders["z"].setValue(2)
    win.flush()
    assert "unreadable" in win.position_label.text() and win.planes == {}
    assert win.errors == []


def test_unreadable_first_frame_opens(win, tmp_path):
    """v2: the plane shown first is the middle one (frame 2 of 3); it sets the contrast, or,
    as here when it cannot be read, the nearest plane does (frame 1)."""
    from stackview import contrast as C
    root = write_hal_v2(str(tmp_path / "crash0.zarr"), movie(3))
    damage_chunk(root, 1)
    assert win.open_path(root)
    assert "Frame 2 could not be read" in win.note_label.toolTip()
    assert "No automatic contrast" not in win.note_label.toolTip()
    assert win.doc.display_range() == C.store_range(*C.auto_adjust(C.plane_stats(expected(0)), 0)[1])
    win.dims.sliders["frame"].setValue(2)
    win.flush()
    assert win.planes and win.canvas.message is None
    assert "Frame 3" not in win.note_label.toolTip()


def test_stack_to_hyperstack_dialog_sliders_and_back(win, gen):
    win.open_path(gen["le"])
    dlg = win.make_hyperstack_dialog()
    assert dlg.windowTitle() == "Convert to HyperStack"
    assert [dlg.order_combo.itemText(i) for i in range(6)] == list(hs.ORDERS)
    assert dlg.mode_combo.currentText() == "Color"
    assert (dlg.spins["c"].value(), dlg.spins["z"].value(), dlg.spins["t"].value()) == (1, 10, 1)
    dlg.spins["c"].setValue(2)
    dlg.spins["z"].setValue(4)
    dlg.accept()                                   # 2*4*1 != 10
    assert win.errors[-1] == ("HyperStack Converter", "channels x slices x frames <> stack size")
    assert dlg.result_dims is None
    dlg.spins["z"].setValue(5)
    dlg.order_combo.setCurrentText("xyzct")
    dlg.mode_combo.setCurrentText("Composite")
    dlg.accept()
    assert dlg.result_dims == (2, 5, 1, 2, hs.COMPOSITE)
    assert (dlg.result_limits, dlg.result_from_preset) == (None, False)
    assert win.convert(*dlg.result_dims)
    assert list(win.dims.sliders) == ["c", "z"]                 # only dimensions > 1
    assert win.doc.mode == hs.COMPOSITE
    assert win.canvas.image.format().name.endswith("RGB888")
    win.dims.sliders["z"].setValue(2)
    win.dims.sliders["c"].setValue(1)
    win.flush()
    assert (win.doc.c, win.doc.z) == (1, 2)
    assert win.doc.file_frame() == hs.reorder_map("xyzct", 2, 5, 1)[1 + 2 * 2] == 7
    assert win.position_label.text().startswith("c:2/2 z:3/5 t:1/1")
    win._cursor_moved((1, 1))
    assert win.pixel_label.text() == f"x=1, y=1, value=c1:{4096 * 2 + 65}, c2:{4096 * 7 + 65}"
    assert win.convert(2, 5, 1, 0, hs.COLOR)          # default order: the mapping stays
    assert win.doc.mode == hs.COLOR and win.canvas.image.format().name.endswith("Indexed8")
    assert win.session_order == 0
    win.dims.sliders["c"].setValue(1)
    win.flush()
    win._cursor_moved((1, 1))                       # Color: the current channel's value, labelled
    assert win.pixel_label.text() == f"x=1, y=1, value=c2:{4096 * 5 + 65}"
    win.hyperstack_to_stack()                       # composite: back at slice 1, like ImageJ
    assert list(win.dims.sliders) == ["frame"] and win.doc.plane_index() == 0
    win.dims.sliders["frame"].setValue(1)
    win.flush()
    assert win.position_label.text() == "2/10  (file frame 6)"
    assert win.errors == [("HyperStack Converter", "channels x slices x frames <> stack size")]


def test_dialog_exec_path_and_stack_required(win, gen, tmp_path):
    win.open_path(gen["hal_v3"])

    def fill(dlg):
        dlg.spins["c"].setValue(2)
        dlg.spins["z"].setValue(5)
        dlg.auto_boxes["t"].setChecked(True)
        dlg.accept()
    run_modal(fill)
    win.stack_to_hyperstack()
    assert (win.doc.nc, win.doc.nz, win.doc.nt) == (2, 5, 1)
    assert win.settings.last_used["frames"] == "auto"
    one = write_dax(str(tmp_path / "single"), movie(1))
    win.open_path(one)
    win.stack_to_hyperstack()
    assert win.errors[-1] == ("Stack to HyperStack", "Stack required")
    win.settings.set_preset("c2auto", {"channels": 2, "slices": 1, "frames": "auto"})
    assert not win.apply_preset("c2auto")           # 'Stack required' first, as in ImageJ
    assert win.errors[-1] == ("Stack to HyperStack", "Stack required")


def test_auto_slices_in_the_dialog(win, gen):
    win.open_path(gen["le"])
    dlg = win.make_hyperstack_dialog()
    dlg.spins["c"].setValue(2)
    dlg.auto_boxes["z"].setChecked(True)
    assert dlg.spins["z"].value() == 5 and not dlg.spins["z"].isEnabled()
    dlg.auto_boxes["t"].setChecked(True)            # only one can be auto
    assert not dlg.auto_boxes["z"].isChecked() and dlg.spins["z"].isEnabled()
    dlg.auto_boxes["z"].setChecked(True)
    assert not dlg.auto_boxes["t"].isChecked()
    assert dlg.values()["slices"] == "auto" and dlg.values()["frames"] == 1
    dlg.accept()
    assert dlg.result_dims[:3] == (2, 5, 1)


def test_contrast_panel(win, gen):
    win.open_path(gen["hal_v2"])
    panel = win.contrast
    # v2: the range is Auto's first click on the middle plane (frame 6), and the panel is
    # where ImageJ's is after that click
    assert win.doc.display_range() == (20480, 23540) and panel.bc.auto_threshold == 5000
    win.dims.sliders["frame"].setValue(0)
    win.flush()
    panel.reset()
    assert win.doc.display_range() == (0, 3071)     # frame 0 min/max (v1's range at open)
    s = panel.sliders["Minimum"]
    s.setValue(s.maximum() // 2)
    lo, hi = win.doc.display_range()
    assert 1400 < lo < 1700 and hi == 3071
    assert panel.captions["Minimum"].text() == f"Minimum: {lo}"     # the display range, by its slider
    s = panel.sliders["Maximum"]
    s.setValue(s.maximum() // 4)                    # below min: min follows max
    lo2, hi2 = win.doc.display_range()
    assert lo2 == hi2 < lo
    panel.sliders["Brightness"].setValue(10)
    panel.sliders["Contrast"].setValue(panel.bc.slider_range // 2)
    panel.reset()
    assert win.doc.display_range() == (0, 3071) and panel.bc.auto_threshold == 0
    panel.auto()               # flat histogram, 12 px per bin: max = lower edge of bin 255
    assert win.doc.display_range() == (0, 3060) and panel.bc.auto_threshold == 5000
    for _ in range(4):
        panel.auto()
    assert panel.bc.auto_threshold == 312
    panel.auto()               # threshold 3072 // 156 = 19 > 12: nothing qualifies -> Reset
    assert win.doc.display_range() == (0, 3071) and panel.bc.auto_threshold == 0
    win.dims.sliders["frame"].setValue(1)           # plane change: Auto starts over
    win.flush()
    assert panel.bc.auto_threshold == 0 and panel.bc.default_min == 4096
    assert panel.apply_set(100, 200)
    assert win.doc.display_range() == (100, 200)
    assert not panel.apply_set(300, 200)            # max < min: ignored
    assert win.doc.display_range() == (100, 200)
    assert panel.apply_set(0, 0, unsigned16=12)     # range change: typed values replaced
    assert win.doc.display_range() == (0, 4095) and win.unsigned16 == 12
    win.open_path(gen["le"])                        # it lasts for the session, as in ImageJ ...
    assert win.doc.display_range() == (0, 4095)
    assert "unsigned16" not in json.loads(open(win.settings.path, encoding="utf-8").read())
    w2 = MainWindow(Settings())                     # ... but is not saved: Automatic next time
    w2.open_path(gen["le"])
    assert w2.doc.display_range() == (20480, 23540)
    w2.close()
    win.open_path(gen["hal_v2"])
    win.dims.sliders["frame"].setValue(1)
    win.flush()
    assert panel.apply_set(10, 20, unsigned16=0)
    assert win.doc.display_range() == (4096, 4096 + 3071)


@pytest.mark.parametrize("lo,hi", [("-inf", "100"), ("0", "1e400"), ("nan", "5"), ("abc", "5")])
def test_set_ignores_values_that_are_not_finite(win, gen, lo, hi):
    win.open_path(gen["le"])
    before = win.doc.display_range()
    dlg = SetRangeDialog(win.doc, *before)
    dlg.min_edit.setText(lo)
    dlg.max_edit.setText(hi)
    assert not win.contrast.apply_set(*dlg.values())
    assert win.doc.display_range() == before
    assert not win.contrast.apply_set(-float("inf"), 100.0)
    win.contrast.sliders["Minimum"].setValue(5)      # B&C still works
    assert win.doc.display_range() != before


def test_set_with_huge_values_keeps_drawing(win, gen):
    win.open_path(gen["le"])
    assert win.contrast.apply_set(-1e19, 100)
    assert win.doc.display_range() == (C.INT_MIN, 100)
    assert win.contrast.apply_set(5, 1e19)
    assert win.doc.display_range() == (5, C.INT_MAX)
    win.contrast.sliders["Maximum"].setValue(3)
    win.dims.sliders["frame"].setValue(2)
    win.flush()
    assert win.canvas.image is not None and win.errors == []


def test_set_dialog_and_propagation(win, gen):
    win.open_path(gen["le"])
    win.convert(2, 5, 1, 0, hs.COMPOSITE)

    def fill(dlg):
        assert dlg.windowTitle() == "Set Display Range"
        assert dlg.propagate.text() == "Propagate to the other channel of this image"
        dlg.min_edit.setText("12.5")
        dlg.max_edit.setText("999.5")
        dlg.propagate.setChecked(True)
        dlg.accept()
    run_modal(fill)
    win.contrast.open_set_dialog()
    assert [win.doc.display_range(c) for c in (0, 1)] == [(13, 1000), (13, 1000)]
    win.dims.sliders["c"].setValue(1)
    win.flush()
    win.contrast.auto()
    assert win.doc.display_range(0) == (13, 1000) and win.doc.display_range(1) != (13, 1000)


def test_presets_save_apply_and_remember(win, gen, config_dir):
    win.open_path(gen["le"])
    win.convert(2, 5, 1, "xytcz", hs.COMPOSITE)
    win.doc.set_display_range(10, 500, 0)
    win.doc.set_display_range(20, 600, 1)
    dlg = win.make_hyperstack_dialog()
    assert (dlg.spins["c"].value(), dlg.spins["z"].value()) == (2, 5)   # current dimensions
    dlg.order_combo.setCurrentText("xytcz")
    dlg.mode_combo.setCurrentText("Composite")
    dlg.auto_boxes["t"].setChecked(True)
    assert dlg.save_preset("two-colour", include_limits=True)
    saved = json.loads((config_dir / "settings.json").read_text())["presets"]["two-colour"]
    assert saved == {"channels": 2, "slices": 5, "frames": "auto", "order": "xytcz", "mode": "Composite",
                     "limits": [[10.0, 500.0], [20.0, 600.0]]}
    assert not dlg.save_preset(LAST_USED)
    dlg.accept()                                    # remember last used
    assert win.settings.last_used["order"] == "xytcz"

    win2 = MainWindow(Settings())                   # a new session reads the file
    win2.show_error = lambda *a: pytest.fail(str(a))
    win2.open_path(gen["noendian"])
    assert win2.apply_preset("two-colour")
    d = win2.doc
    assert (d.nc, d.nz, d.nt, d.order, d.mode) == (2, 5, 1, hs.ORDERS.index("xytcz"), hs.COMPOSITE)
    assert [d.display_range(c) for c in (0, 1)] == [(10, 500), (20, 600)]
    assert np.array_equal(d.plane(c=1), expected(hs.reorder_map("xytcz", 2, 5, 1)[1]))
    dlg2 = win2.make_hyperstack_dialog()            # pre-filled from "last used"
    assert dlg2.preset_combo.currentText() == LAST_USED and dlg2.auto_boxes["t"].isChecked()
    assert dlg2.order_combo.currentText() == "xytcz"
    dlg2.select_preset("")
    dlg2.confirm_delete = lambda name: True
    dlg2.delete_preset("two-colour")
    assert "two-colour" not in Settings().presets
    win2._fill_preset_menu()
    assert [a.text() for a in win2.preset_menu.actions()] == [LAST_USED]
    win2.close()


def test_applying_a_preset_twice_or_switching_presets_does_not_scramble(win, tmp_path):
    path = write_dax(str(tmp_path / "m24"), movie(24, 4, 4))
    win.open_path(path)
    win.settings.set_preset("zc", {"channels": 2, "slices": 3, "frames": "auto", "order": "xyzct"})
    win.settings.set_preset("plain", {"channels": 2, "slices": 3, "frames": "auto"})
    once = [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]   # ImageJ's mapping for slots 0..11
    for name in ("zc", "zc", "plain", "zc"):
        assert win.apply_preset(name)
    assert win.doc.frame_map.tolist()[:12] == once
    win.apply_preset("plain")
    assert win.doc.frame_map.tolist() == list(range(24))

    def pick(dlg):                                   # the dialog's Preset list on a hyperstack
        dlg.preset_combo.activated.emit(dlg.preset_combo.findText("zc"))
        dlg.accept()
    win.apply_preset("zc")
    run_modal(pick)
    win.stack_to_hyperstack()
    assert win.doc.frame_map.tolist()[:12] == once


def test_preset_chosen_in_the_dialog_restores_its_limits(win, gen):
    win.open_path(gen["le"])
    win.settings.set_preset("two col", {"channels": 2, "slices": 5, "frames": "auto", "mode": "Composite",
                                        "limits": [[11, 111], [22, 222]]})

    def pick(dlg):
        dlg.preset_combo.activated.emit(dlg.preset_combo.findText("two col"))
        assert dlg.loaded is not None
        dlg.accept()
    run_modal(pick)
    win.stack_to_hyperstack()
    assert (win.doc.nc, win.doc.nz) == (2, 5)
    assert [win.doc.display_range(c) for c in (0, 1)] == [(11, 111), (22, 222)]
    assert win.errors == []

    win.open_path(gen["le"])

    def pick_then_edit(dlg):                         # an edited layout is not the preset any more
        dlg.preset_combo.activated.emit(dlg.preset_combo.findText("two col"))
        dlg.spins["c"].setValue(1)
        dlg.auto_boxes["t"].setChecked(False)
        dlg.spins["z"].setValue(5)
        dlg.spins["t"].setValue(2)
        assert dlg.loaded is None and dlg.preset_combo.currentText() == ""
        dlg.accept()
    run_modal(pick_then_edit)
    win.stack_to_hyperstack()
    assert (win.doc.nc, win.doc.nz, win.doc.nt) == (1, 5, 2)
    assert win.doc.display_range() == (20480, 23540)    # v2: the open-time Auto range


def test_overwriting_a_preset_asks_first(win, gen, monkeypatch):
    win.open_path(gen["le"])
    win.convert(2, 5, 1, 0, hs.COMPOSITE)
    dlg = win.make_hyperstack_dialog()
    assert dlg.save_preset("two col", include_limits=True)
    dlg.spins["c"].setValue(1)
    dlg.spins["z"].setValue(10)

    def answer(button):
        def click(box):
            assert isinstance(box, QMessageBox) and "two col" in box.text()
            box.button(button).click()
        return click
    run_modal(answer(QMessageBox.No))
    assert not dlg.save_preset("two col", include_limits=False)
    assert Settings().presets["two col"]["limits"] == [[20480.0, 23540.0], [20480.0, 23540.0]]   # v2: Auto at open
    run_modal(answer(QMessageBox.Yes))
    assert dlg.save_preset("two col", include_limits=False)
    assert Settings().presets["two col"]["channels"] == 1


def test_preset_that_does_not_fit_reports_error(win, gen):
    win.settings.set_preset("3ch", {"channels": 3, "slices": 1, "frames": "auto"})
    win.open_path(gen["le"])
    assert not win.apply_preset("3ch")
    assert win.errors[-1] == ("HyperStack Converter", "channels x slices x frames <> stack size")
    assert not win.doc.hyperstack


def test_corrupt_settings_start(qapp, config_dir):
    config_dir.mkdir()
    (config_dir / "settings.json").write_text('{"presets": {"x": {"channels": Infinity}}, '
                                              '"last_used": {"channels": 10000000000}}')
    w = MainWindow()
    assert "x" not in w.settings.presets and w.settings.last_used is None
    w.close()
    (config_dir / "settings.json").write_text("{{{{")
    w = MainWindow()
    assert w.settings.problems and "unreadable" in w.note_label.toolTip()
    w.close()


def test_settings_problems_stay_shown_after_a_movie_opens(qapp, gen, config_dir):
    """A launch with a movie (run_stackview.bat movie.dax) opens it at once: the user must
    still learn that the settings file was unreadable or a preset was skipped."""
    config_dir.mkdir()
    (config_dir / "settings.json").write_text('{"presets": {"bad": {"channels": 0}}}')
    w = MainWindow()
    w.show_error = lambda *a: pytest.fail(str(a))
    assert w.open_path(gen["truncated"])
    tip = w.note_label.toolTip()
    assert "Preset 'bad' skipped" in tip and "using 7" in tip     # with the movie's own warning
    w.open_path(gen["le"])
    assert "Preset 'bad' skipped" in w.note_label.toolTip() and "using 7" not in w.note_label.toolTip()
    w.close()
    (config_dir / "settings.json").write_text("{{{{")
    w = MainWindow()
    w.open_path(gen["le"])
    assert "Settings file unreadable" in w.note_label.toolTip()
    w.close()


def test_failed_settings_saves_are_reported(qapp, gen, tmp_path, monkeypatch):
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    monkeypatch.setenv("STACKVIEW_CONFIG_DIR", str(blocker))
    w = MainWindow()
    w.show_error = lambda *a: None
    w.open_path(gen["le"])
    assert w.note_label.toolTip().count("Could not save settings") == 1   # the last folder

    def ok(dlg):
        dlg.spins["c"].setValue(2)
        dlg.spins["z"].setValue(5)
        dlg.remember_box.setChecked(True)
        dlg.accept()
    run_modal(ok)
    w.stack_to_hyperstack()
    assert w.doc.nc == 2 and w.note_label.toolTip().count("Could not save settings") == 2
    w.close()


def test_failed_preset_delete_is_reported_and_the_preset_stays_listed(win, gen, config_dir):
    import stat
    win.open_path(gen["le"])
    assert win.settings.set_preset("two ch", {"channels": 2, "slices": "auto", "frames": 1})
    dlg = win.make_hyperstack_dialog()
    dlg.confirm_delete = lambda name: True
    dlg.preset_combo.activated.emit(dlg.preset_combo.findText("two ch"))
    path = config_dir / "settings.json"
    os.chmod(path, stat.S_IREAD)                     # can be read, not replaced
    try:
        assert not dlg.delete_preset("two ch")
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    assert win.errors and win.errors[-1][0] == "Delete Preset"
    assert "Could not save settings" in win.errors[-1][1]
    items = [dlg.preset_combo.itemText(i) for i in range(dlg.preset_combo.count())]
    assert "two ch" in items and dlg.preset_combo.currentText() == "two ch"
    assert "two ch" in win.settings.presets and "two ch" in Settings().presets
    assert dlg.delete_preset("two ch")               # writable again: deleted
    assert "two ch" not in Settings().presets


def test_last_used_is_not_offered_when_remember_is_unticked(win, gen):
    win.open_path(gen["le"])

    def ok(remember, c, z):
        def go(dlg):
            dlg.spins["c"].setValue(c)
            dlg.spins["z"].setValue(z)
            dlg.spins["t"].setValue(1)
            dlg.remember_box.setChecked(remember)
            dlg.accept()
        run_modal(go)
        win.stack_to_hyperstack()
        win.hyperstack_to_stack()
    ok(True, 2, 5)
    win._fill_preset_menu()
    assert [a.text() for a in win.preset_menu.actions()] == [LAST_USED]
    ok(False, 1, 10)                                  # last used now, but not remembered
    win._fill_preset_menu()
    assert [a.text() for a in win.preset_menu.actions()] == ["(no presets saved)"]
    assert win.settings.get(LAST_USED) is None and Settings().last_used is None
    dlg = win.make_hyperstack_dialog()
    assert [dlg.preset_combo.itemText(i) for i in range(dlg.preset_combo.count())] == [""]
    assert not dlg.remember_box.isChecked()


def test_two_windows_keep_each_others_presets(qapp, gen, config_dir):
    a, b = MainWindow(), MainWindow()
    for w in (a, b):
        w.show_error = lambda *e: pytest.fail(str(e))
        w.open_path(gen["le"])
    dlg = a.make_hyperstack_dialog()
    assert dlg.save_preset("my 2-colour", include_limits=False)
    run_modal(lambda d: d.accept())                  # B: plain OK in Stack to Hyperstack
    b.stack_to_hyperstack()
    assert list(json.loads((config_dir / "settings.json").read_text())["presets"]) == ["my 2-colour"]
    b._fill_preset_menu()
    assert "my 2-colour" in [x.text() for x in b.preset_menu.actions()]
    a.close()
    b.close()


def test_last_folder_is_remembered_across_sessions(qapp, gen):
    w = MainWindow()
    assert w._start_dir() == os.path.expanduser("~")
    w.open_path(gen["hal_v2"])
    folder = os.path.dirname(gen["hal_v2"])
    assert w._start_dir() == folder
    w.close_document()
    assert w._start_dir() == folder
    w.close()
    assert MainWindow()._start_dir() == folder


def drop(win, path):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(path)])
    win.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))


def test_drop_and_close(win, gen):
    drop(win, gen["be"])
    assert win.doc is None                           # opened once the drop is over ...
    QApplication.processEvents()
    assert win.doc is not None and win.doc.movie.big_endian     # ... straight after it
    assert not win.doc.hyperstack and win.doc.n_planes == 10
    win.close_document()
    assert win.doc is None and win.windowTitle() == "StackView"


@pytest.mark.parametrize("url,accepted", [("https://example.com/movie.dax", False), (None, True)])
def test_drag_enter_accepts_only_local_files(win, gen, url, accepted):
    mime = QMimeData()
    mime.setUrls([QUrl(url) if url else QUrl.fromLocalFile(gen["le"])])
    ev = QDragEnterEvent(QPoint(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    ev.setAccepted(False)
    win.dragEnterEvent(ev)
    assert ev.isAccepted() == accepted


def test_open_with_array_choice(win, gen, monkeypatch):
    monkeypatch.setattr(win, "choose_array", lambda cands, default: "thumb")
    assert win.open_path(gen["candidates"])
    assert win.doc.movie.array_path == "thumb" and list(win.dims.sliders) == ["frame"]
    monkeypatch.setattr(win, "choose_array", lambda cands, default: None)
    assert not win.open_path(gen["candidates"]) and win.errors == []


def test_canvas_mouse_events(win, gen):
    from PySide6.QtGui import QWheelEvent

    win.open_path(gen["le"])
    c = win.canvas
    c.fit()
    z0 = c.zoom
    centre = QPointF(c.width() / 2, c.height() / 2)
    wheel = QWheelEvent(centre, c.mapToGlobal(centre), QPoint(0, 0), QPoint(0, 240), Qt.NoButton,
                        Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(c, wheel)
    assert c.zoom == pytest.approx(z0 * 1.25 ** 2) and not c.fitting
    before = QPointF(c.offset)
    QTest.mousePress(c, Qt.MiddleButton, Qt.NoModifier, QPoint(100, 100))
    QTest.mouseMove(c, QPoint(130, 90))
    QTest.mouseRelease(c, Qt.MiddleButton, Qt.NoModifier, QPoint(130, 90))
    assert (c.offset.x() - before.x(), c.offset.y() - before.y()) == pytest.approx((30, -10))
    QTest.mouseDClick(c, Qt.LeftButton, Qt.NoModifier, QPoint(10, 10))
    assert c.fitting and c.zoom == pytest.approx(z0)
    seen = []
    c.cursor_pixel.connect(seen.append)
    p = c.offset + QPointF(c.zoom * 10.5, c.zoom * 20.5)
    QTest.mouseMove(c, p.toPoint())
    assert seen and seen[-1] == (10, 20)
    assert win.pixel_label.text().startswith("x=10, y=20, value=")


def _expected_label(win):
    pos = win.canvas.image_pos(win.canvas._mouse) if win.canvas._mouse is not None else None
    if pos is None:
        return ""
    x, y = pos
    return f"x={x}, y={y}, value={int(win.doc.plane()[y, x])}"


def test_pixel_readout_follows_fit_zoom_and_new_files(win, gen, tmp_path):
    """The readout must describe the pixel under a mouse that does not move while the view
    or the image changes."""
    win.open_path(gen["le"])
    c = win.canvas
    c._zoom_about(QPointF(c.offset), 3.0)
    p = c.offset + QPointF(c.zoom * 10.5, c.zoom * 5.5)
    QTest.mouseMove(c, p.toPoint())
    v = 4096 * 5 + 64 * 5 + 10                       # v2: the middle plane (6 of 10) is shown
    assert win.pixel_label.text() == f"x=10, y=5, value={v}"
    c.fit()                                          # Ctrl+0
    assert win.pixel_label.text() == _expected_label(win) != f"x=10, y=5, value={v}"
    c._zoom_about(QPointF(c.width() / 2, c.height() / 2), 1.0 / c.zoom)   # wheel zoom
    assert win.pixel_label.text() == _expected_label(win)
    other = write_dax(str(tmp_path / "other movie"), (np.arange(3 * 20 * 70).reshape(3, 20, 70) % 60000)
                      .astype(np.uint16))
    win.open_path(other)
    assert (c.image.width(), c.image.height()) == (70, 20)
    assert win.pixel_label.text() == _expected_label(win)
    QTest.mouseMove(c, QPoint(1, 1))                 # outside the fitted image (letterbox)
    assert c.image_pos(QPointF(1, 1)) is None and win.pixel_label.text() == ""
    win.close_document()
    assert win.pixel_label.text() == ""


def test_drop_opens_after_the_drop_handler_returns(win, gen, tmp_path):
    """On Windows Explorer waits inside DoDragDrop until dropEvent returns: a dialog (array
    chooser, error box) or a slow network read must not run inside it."""
    no_inf = tmp_path / "recording.dax"
    no_inf.write_bytes(bytes(64 * 48 * 2))
    asked = []
    win.choose_array = lambda cands, default: asked.append(default) or default
    drop(win, str(no_inf))
    drop(win, gen["candidates"])
    assert win.errors == [] and asked == [] and win.doc is None
    QApplication.processEvents()
    assert win.errors and "No .inf file" in win.errors[0][1]
    assert asked == ["sub/movie"] and win.doc.movie.array_path == "sub/movie"


def test_hyperstack_to_stack_then_the_dialog_proposes_the_previous_dimensions(win, tmp_path):
    win.open_path(write_dax(str(tmp_path / "m24"), movie(24, 4, 4)))
    assert win.convert(2, 3, 4, "xyzct", hs.COMPOSITE)
    win.hyperstack_to_stack()
    dlg = win.make_hyperstack_dialog()               # 'Remember last used' is off
    assert (dlg.spins["c"].value(), dlg.spins["z"].value(), dlg.spins["t"].value()) == (2, 3, 4)
    assert dlg.order_combo.currentText() == "xyzct"
    assert list(win.dims.sliders) == ["frame"]       # still shown as a plain stack


def test_cancelled_or_ignored_set_starts_from_the_stored_range(win, tmp_path):
    """ImageJ's Set replaces B&C's working min/max with the image's rounded range before the
    dialog shows, so a cancelled Set (or max < min) changes the next Brightness move."""
    rng = np.random.default_rng(0)
    win.open_path(write_dax(str(tmp_path / "u"), rng.integers(1000, 1256, (2, 64, 64)).astype(np.uint16)))
    panel = win.contrast
    panel.sliders["Contrast"].setValue(67)
    assert (panel.bc.min, panel.bc.max) != tuple(map(float, win.doc.display_range()))
    run_modal(lambda dlg: dlg.reject())
    panel.open_set_dialog()
    assert (panel.bc.min, panel.bc.max) == tuple(map(float, win.doc.display_range())) == (884.0, 1371.0)
    panel.sliders["Brightness"].setValue(10)
    assert win.doc.display_range() == (1002, 1489)   # ImageJ (the unrounded values give 1001, 1489)
    panel.sliders["Contrast"].setValue(67)
    assert not panel.apply_set(3000, 2000)           # max < min: ignored, working range synced
    assert (panel.bc.min, panel.bc.max) == tuple(map(float, win.doc.display_range()))


def test_fixed_16bit_range_plot_spans_0_to_2_bits(win, tmp_path):
    """ImageJ's plotHistogram: with an 'Unsigned 16-bit range' whose max is shown, the plot is
    StackStatistics over [0, 2^bits] (256 bins) after every new image, plane or channel."""
    rng = np.random.default_rng(1)
    planes = [rng.poisson(300 + 100 * k, (48, 64)) for k in range(3)]
    planes[1][0, :4] = [4095, 4096, 4097, 60000]     # 4096 in the last bin; above 4096 left out
    data = np.stack(planes).astype(np.uint16)
    path = write_dax(str(tmp_path / "fixedhist"), data)

    def ij_plot(plane):
        v = plane.ravel().astype(np.int64)
        v = v[v <= 4096]
        return np.bincount(np.minimum(v // 16, 255), minlength=256)
    win.open_path(path)
    assert win.doc.plane_index() == 1                # v2: opens at the middle plane
    win.dims.sliders["frame"].setValue(0)
    win.flush()
    panel = win.contrast
    automatic = panel.plot.hist.copy()
    assert panel.apply_set(0, 0, unsigned16=12)
    assert np.array_equal(panel.plot.hist, ij_plot(data[0])) and not np.array_equal(automatic, panel.plot.hist)
    for k in (1, 2):
        win.dims.sliders["frame"].setValue(k)
        win.flush()
        assert win.doc.display_range() == (0, 4095)
        assert np.array_equal(panel.plot.hist, ij_plot(data[k]))
        assert (panel.bc.default_min, panel.bc.default_max) == (data[k].min(), data[k].max())   # sliders
    # a new movie of the same session; v2: same frame size and layout, so it opens at the same
    # plane (3), which holds data[0] in this reversed copy
    win.open_path(write_dax(str(tmp_path / "fixedhist_rev"), data[::-1].copy()))
    assert win.doc.plane_index() == 2
    assert np.array_equal(panel.plot.hist, ij_plot(data[0]))
    panel.sliders["Maximum"].setValue(10)            # the plot is redone only when set up again
    assert np.array_equal(panel.plot.hist, ij_plot(data[0]))
    win.dims.sliders["frame"].setValue(1)
    win.flush()                                      # max is not 4095 now: the plane's histogram,
    st = panel.stats                                 # short of its brightest pixel (60000)
    top = C.plot_top(st, keep=win.doc.display_range()[1])
    assert (panel.bc.default_min, panel.bc.default_max) == (st.min, st.max) == (st.min, 60000) > (st.min, top)
    assert np.array_equal(panel.plot.hist, C.display_histogram(st, st.min, top))


def _plot_pixels(plot):
    """The plot as drawn: (QImage, y of the colour strip's middle row)."""
    img = plot.grab().toImage().convertToFormat(QImage.Format_RGB888)
    return img, int(plot.bars_rect().bottom() + 3 + plot.STRIP_H / 2)


def test_the_bc_histogram_is_labelled(win, tmp_path):
    """The x axis' ends are the pixel values the histogram spans (the plane's range, ImageJ's),
    not the display range: that is beside the Minimum and Maximum captions and marked on the
    plot. A bar cut off (one spike) has a break mark."""
    rng = np.random.default_rng(3)
    plane = np.clip(rng.normal(2000, 150, (48, 64)), 1000, 3000)
    plane.ravel()[:1500] = 1800                       # a spike: its bar is cut at 1.5x the next one
    data = np.stack([plane] * 3).astype(np.uint16)
    assert win.open_path(write_dax(str(tmp_path / "spike"), data))
    panel, plot = win.contrast, win.contrast.plot
    st = C.plane_stats(data[1])
    lo, hi = win.doc.display_range()
    assert plot.labels() == (str(int(st.min)), str(int(st.max))) != (str(lo), str(hi))
    assert panel.captions["Minimum"].text() == f"Minimum: {lo}" and panel.captions["Maximum"].text() == f"Maximum: {hi}"
    assert [c.text() for c in panel.captions.values()][2:] == ["Brightness", "Contrast"]
    assert not [w.text() for w in panel.findChildren(QLabel) if w.text().strip().isdigit()]   # no bare numbers
    assert "number of pixels" in plot.toolTip() and "brightness on screen" in plot.toolTip()
    spike = int((1800 - st.min) / (st.max - st.min + 1) * 256)
    assert plot.cut == (spike, int(st.histogram[spike])) and f"{plot.cut[1]} pixels" in plot.toolTip()
    img, _ = _plot_pixels(plot)
    r = plot.bars_rect()
    cx = int(r.left() + (spike + 0.5) * r.width() / 256)
    assert img.pixelColor(cx, int(r.top()) + 10).getRgb()[:3] == (255, 255, 255)    # the break mark's gap
    assert img.pixelColor(cx, int(r.top()) + 20).getRgb()[:3] == (128, 128, 128)    # the bar (gray)
    for v in (lo, hi):                                # min and max: dashed lines across the plot
        column = [img.pixelColor(x, y).getRgb()[:3] for x in range(int(plot.x_of(v)) - 1, int(plot.x_of(v)) + 2)
                  for y in range(int(r.top()), int(r.bottom()))]
        assert column.count((110, 110, 110)) > 20
    s = panel.sliders["Maximum"]                      # dragged: the numbers and the marks follow
    s.setValue(s.value() + 40)
    lo2, hi2 = win.doc.display_range()
    assert hi2 > hi and panel.captions["Maximum"].text() == f"Maximum: {hi2}" and plot.line[:2] == (lo2, hi2)
    assert plot.labels() == (str(int(st.min)), str(int(st.max)))                   # the axis stays
    assert panel.apply_set(0, 0, unsigned16=12)       # a 12-bit range shown in full: 0 to 4096, as in ImageJ
    assert plot.labels() == ("0", "4096") and panel.captions["Maximum"].text() == "Maximum: 4095"


def test_the_bc_plot_leaves_out_a_few_bright_pixels(win, tmp_path):
    """Hot pixels near the camera's top (as on HAL planes) would squeeze the histogram against
    the left end: the x axis stops short of them, a note under the plot says how many are left
    out, and min and max stay on the plot. The axis is made when B&C moves to a plane, with
    room for the display max of the moment: it stays while the sliders move, on a click in the
    image and after Reset (max: the plane's max, its label pointing past the end); a fixed
    16-bit range shown in full is ImageJ's axis, without a note."""
    rng = np.random.default_rng(5)
    plane = np.clip(rng.normal(2000, 300, (256, 256)), 0, 4000)    # (Auto's threshold over 6 pixels)
    plane.ravel()[rng.choice(plane.size, 6, replace=False)] = 46000
    data = np.stack([plane] * 3).astype(np.uint16)
    assert win.open_path(write_dax(str(tmp_path / "hot"), data))
    panel, plot = win.contrast, win.contrast.plot
    st = C.plane_stats(data[1])
    lo, hi = win.doc.display_range()
    low, high = (int(v) for v in plot.labels())
    assert low == st.min and high == C.plot_top(st, keep=hi) < 4000 and plot.mark_labels() == ("min", "max")
    n = int((data[1] > high).sum())
    assert 6 <= n <= C.PLOT_FEW * st.pixel_count and plot.beyond == (n, 46000)
    note = f"Not shown: {n} brighter pixels (up to 46000)"
    assert plot.beyond_text() == note and note in plot.toolTip()
    one = HistogramPlot()
    one.set_data(plot.hist, plot.range, plot.span, lo, hi, (255, 0, 0), beyond=(1, 46000))
    assert one.beyond_text() == "Not shown: 1 brighter pixel (up to 46000)"
    assert np.array_equal(plot.hist, C.display_histogram(st, st.min, high))

    def note_ink():                   # dark pixels in the plot's last row of text (the note's)
        img = plot.grab().toImage().convertToFormat(QImage.Format_RGB888)
        fh = plot.fontMetrics().height()
        return sum(img.pixelColor(x, y).lightness() < 128 for x in range(img.width())
                   for y in range(img.height() - fh, img.height()))
    assert note_ink() > 20
    s = panel.sliders["Maximum"]
    s.setValue(s.value() + 40)        # the axis stays
    assert plot.labels() == (str(low), str(high)) and win.doc.display_range()[1] > hi
    rest = int(st.min) + int(np.argmax(st.pixel_count - np.cumsum(st.counts) <= C.PLOT_FEW * st.pixel_count))
    far = int(st.min) + int(1.9 * (rest - st.min))            # beyond the axis, within twice its reach
    assert panel.apply_set(lo, far) and C.plot_top(st, keep=far) > high
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(50, 50))
    assert plot.labels() == (str(low), str(high)) and plot.mark_labels() == ("min", "max >")
    win.dims.sliders["frame"].setValue(2)                       # another plane: room for that max
    win.flush()
    assert settle(win)
    assert plot.labels() == (str(low), str(C.plot_top(st, keep=far))) and plot.mark_labels() == ("min", "max")
    win.dims.sliders["frame"].setValue(1)                       # back: made again, with that max
    win.flush()
    assert settle(win)
    high = C.plot_top(st, keep=far)
    assert plot.labels() == (str(low), str(high))
    panel.reset()
    assert win.doc.display_range() == (st.min, 46000) and plot.labels() == (str(low), str(high))
    assert plot.mark_labels() == ("min", "max >") and plot.beyond == (int((data[1] > high).sum()), 46000)
    assert panel.apply_set(0, 0, unsigned16=12)
    assert plot.labels() == ("0", "4096") and plot.beyond is None and plot.beyond_text() == ""
    assert "Not shown" not in plot.toolTip() and note_ink() == 0


def test_the_bc_dock_reads_b_and_c_everywhere(win):
    """Qt takes the & of "B&C" for a shortcut mark (showing "BC") in the dock's title bar, its
    tab when it is tabbed with another dock, and the menu listing the docks: the title is
    "B&&C" there, and "B&C" in the title bar of the floating dock (Windows' own)."""
    dock, opt = win.contrast_dock, QStyleOptionDockWidget()
    dock.initStyleOption(opt)
    assert dock.windowTitle() == "B&&C" and opt.title == "B&&C"                  # drawn "B&C"
    assert "B&&C" in [a.text() for a in win.createPopupMenu().actions()]
    win.tabifyDockWidget(win.channels_dock, dock)
    QApplication.processEvents()
    tabs = [b.tabText(i) for b in win.findChildren(QTabBar) for i in range(b.count())]
    assert "B&&C" in tabs and "Channels" in tabs
    dock.setFloating(True)
    QApplication.processEvents()
    dock.initStyleOption(opt)
    assert dock.windowTitle() == "B&C" and opt.title == "B&&C" and dock.toggleViewAction().text() == "B&&C"
    dock.setFloating(False)
    QApplication.processEvents()
    assert dock.windowTitle() == "B&&C" and dock.toggleViewAction().text() == "B&&C"
    assert "B&&C" in [b.tabText(i) for b in win.findChildren(QTabBar) for i in range(b.count())]


def test_the_bc_plot_draws_everything_on_the_axis_of_its_bars(win):
    """While an 'Unsigned 16-bit range' is shown in full, the bars and the axis span 0 to
    2^bits (ImageJ's) but the sliders the plane's range: min and max are marked, and the line
    and the strip drawn, on the axis of the bars, also after a z step, on another channel and
    for another movie (here after Auto)."""
    assert win.open_path(ZSCAN_DAX)
    panel, plot = win.contrast, win.contrast.plot

    def strip(x):
        img, y = _plot_pixels(plot)
        return img.pixelColor(int(x), y).getRgb()[:3]

    def on_the_axis(color):
        lo, hi = win.doc.display_range(panel.channel)
        r = plot.bars_rect()
        assert plot.labels() == ("0", "4096") and plot.line[:2] == (lo, hi)
        for v in (lo, hi):                            # each where the axis reads it
            assert abs(plot.x_of(v) - (r.left() + v / 4096 * r.width())) < 0.5
        assert max(strip(max(plot.x_of(lo) - 2, r.left()))) <= 2               # black (up to min)
        assert strip(min(plot.x_of(hi) + 2, r.right() - 1)) == color            # full colour (from max)
    assert panel.apply_set(0, 0, unsigned16=12)
    on_the_axis(hs.RED)
    win.set_position(z=win.doc.z + 1)                 # a new plane: the sliders span its range
    win.flush()
    assert (panel.bc.default_min, panel.bc.default_max) != (0, 4095)
    on_the_axis(hs.RED)
    win.set_position(c=1)
    win.flush()
    on_the_axis(hs.GREEN)
    assert win.open_path(ZSCAN_DAX2)                  # (the same channel, z and range)
    panel.auto()
    assert win.doc.display_range(1) != (0, 4095)
    on_the_axis(hs.GREEN)
    assert plot.mark_labels() == ("min", "max")       # (not '< min', 'max >': both are on the plot)


def test_the_bc_plot_never_takes_the_display_range_for_its_axis(win, tmp_path):
    """The statistics of a plane follow its image: until they come, the plot keeps the
    previous plane of the same channel, saying so (just after a change of channel: no plot),
    and an unreadable plane has none. The ends of the x axis are never the display range."""
    root = write_hal_v2(str(tmp_path / "crash.zarr"), movie(6))
    damage_chunk(root, 4)                             # file frame 5: unreadable
    assert win.open_path(root)
    plot, seen = win.contrast.plot, []
    real = plot.set_data

    def spy(*args):
        real(*args)
        seen.append((win.contrast.stats is not None, plot.labels(), plot.toolTip()))
    plot.set_data = spy
    before, display = plot.labels(), tuple(str(v) for v in win.doc.display_range())
    assert before[0] != "" and before != display
    win.dims.sliders["frame"].setValue(2)
    win.flush()
    st = C.plane_stats(win.doc.plane())
    pending = [s for s in seen if not s[0]]
    assert pending and all(s[1] == before and s[2].startswith("Histogram of the previous plane") for s in pending)
    assert seen[-1][:2] == (True, (str(int(st.min)), str(int(st.max)))) and "of the plane shown" in seen[-1][2]
    seen.clear()
    win.dims.sliders["frame"].setValue(4)             # unreadable
    win.flush()
    assert "unreadable" in win.position_label.text()
    assert seen and all(s[1] == ("", "") for s in seen) and plot.mark_labels() is None
    assert plot.toolTip() == "The plane shown cannot be read: no histogram."
    win.contrast.reset()                              # B&C still works, with no plot
    assert plot.labels() == ("", "")
    assert win.open_path(ZSCAN_DAX)                   # a channel not plotted yet, at a new plane
    assert wait_until(lambda: not win.loader.busy())  # (in memory: only its statistics to make)
    seen.clear()
    win.set_position(c=1, z=win.doc.z + 1)
    win.flush()
    display = tuple(str(v) for v in win.doc.display_range(1))
    assert seen[0] == (False, ("", ""), "The histogram of the plane shown is being made.")
    assert seen[-1][0] and seen[-1][1] != ("", "") and all(s[1] != display for s in seen)


def test_the_sliders_keep_the_scale_of_the_plot_kept_while_the_statistics_are_made(win):
    """While the statistics of a new plane are made, the plot of the previous plane stays, and
    so does its scale on the sliders: Minimum and Maximum stay where they were (where the plot
    marks min and max), not at the ends."""
    assert win.open_path(ZSCAN_DAX)
    assert wait_until(lambda: not win.loader.busy())  # (in memory: only the statistics are made)
    panel, plot, seen = win.contrast, win.contrast.plot, []
    real = plot.set_data

    def fractions():
        return tuple(panel.sliders[n].value() / panel.sliders[n].maximum() for n in ("Minimum", "Maximum"))

    def spy(*args):
        real(*args)
        seen.append((panel.stats is not None, fractions(), plot.labels()))
    plot.set_data = spy
    for _ in range(3):
        before, labels = fractions(), plot.labels()
        assert 0 < before[0] < before[1] < 1
        seen.clear()
        win.set_position(z=win.doc.z + 1)
        win.flush()
        pending = [s for s in seen if not s[0]]
        assert pending and seen[-1][0]
        for _, (fmin, fmax), shown in pending:        # (the range is unchanged; the slider range may differ)
            assert shown == labels and abs(fmin - before[0]) < 0.01 and abs(fmax - before[1]) < 0.01


def test_a_bar_cut_off_at_an_end_of_the_plot_stands_clear_of_the_frame(win, tmp_path):
    """The real 750 planes have their spike in the lowest bins: the bar cut off is drawn at
    least 3 px wide, with its break mark across it."""
    rng = np.random.default_rng(4)
    plane = np.clip(rng.normal(2000, 150, (48, 64)), 1000, 3000)
    plane.ravel()[:1500] = 900                        # the spike: the plane's lowest value
    assert win.open_path(write_dax(str(tmp_path / "low"), np.stack([plane] * 3).astype(np.uint16)))
    plot = win.contrast.plot
    assert plot.cut is not None and plot.cut[0] == 0
    img, _ = _plot_pixels(plot)
    r = plot.bars_rect()
    x0, top, bar = int(r.left()), int(r.top()), plot.color.getRgb()[:3]

    def px(x, y):
        return img.pixelColor(x, y).getRgb()[:3]
    assert px(x0 - 1, top + 40) == (0, 0, 0)                                    # the frame
    assert [px(x, top + 40) for x in range(x0, x0 + 3)] == [bar] * 3             # the bar, 3 px wide
    assert (px(x0 + 1, top + 4), px(x0 + 1, top + 10), px(x0 + 1, top + 20)) == (bar, (255, 255, 255), bar)


def _drawn_plot(hist, hist_range, lo, hi, color=(255, 0, 0), palette=None):
    """A B&C plot at its least width (a pixel per bin) of hist over the values hist_range
    (ShortStatistics' bins), display range lo..hi, drawn: (plot, QImage)."""
    plot = HistogramPlot()
    if palette is not None:
        plot.setPalette(palette)
        plot.setAutoFillBackground(True)
    plot.resize(plot.minimumWidth(), plot.height())
    plot.set_data(np.asarray(hist, np.int64), hist_range, (hist_range[0], hist_range[1] + 1), lo, hi, color)
    return plot, plot.grab().toImage().convertToFormat(QImage.Format_RGB888)


def test_only_a_bar_at_an_end_of_the_plot_is_widened(qapp):
    """A bar cut off mid-plot is drawn on its own bin: its neighbours keep their height. At an
    end of the plot, the bar cut off or a bar with no bar beside it (a plane of one or two
    values) is drawn 3 px wide, inward; one with a bar beside it is not."""
    red, white = (255, 0, 0), (255, 255, 255)
    hist = np.zeros(256, np.int64)
    hist[40:200] = 100
    hist[88] = 5000                                   # a spike mid-plot: cut off
    plot, img = _drawn_plot(hist, (1000, 1255), 1100, 1200)
    r = plot.bars_rect()
    x0, top, bottom = int(r.left()), int(r.top()), int(r.bottom())

    def px(x, y):
        return img.pixelColor(x, y).getRgb()[:3]
    assert r.width() == 256 and plot.cut == (88, 5000)
    assert px(x0 + 88, top + 20) == red                                        # the bar cut off
    assert px(x0 + 87, top + 20) == px(x0 + 89, top + 20) == white             # not its neighbours,
    assert px(x0 + 87, bottom - 5) == px(x0 + 89, bottom - 5) == red           # drawn at their height
    one = np.zeros(256, np.int64)
    one[0] = 64 * 48                                  # one value: its only bar, at the left end
    plot, img = _drawn_plot(one, (0, 0), 958, 1332)
    mid = int(r.center().y())
    assert plot.cut is None and [px(x, mid) for x in range(x0 - 1, x0 + 4)] == [(0, 0, 0)] + [red] * 3 + [white]
    assert "Every pixel is 0." in plot.toolTip()
    two = np.zeros(256, np.int64)
    two[0], two[255] = 1000, 600                      # two values: a bar at each end
    plot, img = _drawn_plot(two, (100, 101), 50, 60)  # (min and max below the plot: no marks inside)
    assert plot.cut is None and [px(x, mid) for x in range(x0, x0 + 4)] == [red] * 3 + [white]
    assert [px(x, bottom - 20) for x in range(x0 + 252, x0 + 257)] == [white] + [red] * 3 + [(0, 0, 0)]
    near = np.zeros(256, np.int64)
    near[0], near[2:200] = 30, 50                     # a bar two bins away: drawn on its own bin
    plot, img = _drawn_plot(near, (100, 355), 50, 60)
    assert plot.cut is None and (px(x0, bottom - 5), px(x0 + 1, bottom - 5)) == (red, white)


def test_the_line_legend_reads_on_a_dark_palette(qapp):
    """The legend's sample of the black line is drawn on white, as the line is on the plot: it
    stays visible with a dark palette (Qt's Windows style follows Windows' dark mode)."""
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(32, 32, 32))
    pal.setColor(QPalette.WindowText, QColor(230, 230, 230))
    hist = np.zeros(256, np.int64)
    hist[40:120] = 100
    plot, img = _drawn_plot(hist, (1000, 1255), 1100, 1200, palette=pal)
    r, fh = plot.bars_rect(), plot.fontMetrics().height()
    x0, yl = int(r.left()), int(r.bottom() + 5 + plot.STRIP_H + fh)    # the legend's row
    assert img.pixelColor(x0 + 250, yl + fh // 2).getRgb()[:3] == (32, 32, 32)        # (the background)
    sample = {img.pixelColor(x, y).getRgb()[:3] for x in range(x0 + 2, x0 + 12) for y in range(yl + 3, yl + fh - 3)}
    assert (0, 0, 0) in sample and (255, 255, 255) in sample and (32, 32, 32) not in sample


def test_a_display_limit_beyond_the_plot_points_to_where_it_lies(win):
    """A limit beyond an end of the plot has no line; its label, at that end, points beyond it
    ('min >' past the right end, '< max' past the left one), so it is not read as lying there."""
    assert win.open_path(ZSCAN_DAX)
    panel, plot = win.contrast, win.contrast.plot
    low, high = (int(v) for v in plot.labels())
    for (lo, hi), labels in (((low + 10, high - 10), ("min", "max")), ((low - 200, high + 200), ("< min", "max >")),
                             ((high + 300, high + 900), ("min >", "max >")),
                             ((low - 900, low - 300), ("< min", "< max"))):
        assert panel.apply_set(lo, hi) and win.doc.display_range() == (lo, hi)
        assert plot.labels() == (str(low), str(high)) and plot.mark_labels() == labels


def test_a_blank_plane_shows_its_one_bar(win, tmp_path):
    """A plane of one value (a chunk missing from a zarr store reads as zeros): its one bar
    stands clear of the frame, the tooltip says what it is, and the display range (above it)
    is marked at the right end as lying beyond it."""
    rng = np.random.default_rng(5)
    data = np.stack([np.zeros((48, 64))] + [rng.normal(2000, 150, (48, 64))] * 2).astype(np.uint16)
    assert win.open_path(write_dax(str(tmp_path / "blank"), data))
    win.dims.sliders["frame"].setValue(0)
    win.flush()
    plot = win.contrast.plot
    assert plot.labels() == ("0", "0") and win.doc.display_range()[0] > 0
    assert plot.mark_labels() == ("min >", "max >") and "Every pixel is 0." in plot.toolTip()
    img, _ = _plot_pixels(plot)
    r = plot.bars_rect()
    x0, mid, gray = int(r.left()), int(r.center().y()), (128, 128, 128)
    assert r.width() < 3 * 256                        # (bins narrower than 3 px)
    assert [img.pixelColor(x, mid).getRgb()[:3] for x in range(x0 - 1, x0 + 4)] == [(0, 0, 0)] + [gray] * 3 + [
        (255, 255, 255)]


def test_the_bc_strip_shows_each_pixel_value_as_on_screen(win, tmp_path):
    """Under the x axis, each pixel value in the colour the image shows it in: black up to
    min, the channel's colour at max and above (gray: white); it follows B&C's channel."""
    assert win.open_path(ZSCAN_DAX)
    win.set_display(mode="Color")                     # (one channel drawn, an image pixel per value)
    plot, d = win.contrast.plot, win.doc
    lo, hi = d.display_range(0)

    def strip(v):
        img, y = _plot_pixels(plot)
        return img.pixelColor(int(plot.x_of(v)), y).getRgb()[:3]
    assert strip(lo - 30) == (0, 0, 0) and strip(hi + 30) == hs.RED
    image = win.canvas.image.convertToFormat(QImage.Format_RGB888)
    plane = d.plane(c=0)
    for y, x in ((10, 10), (60, 40), (100, 90), (64, 64)):     # as the image shows those pixels
        v = int(plane[y, x])
        shown = image.pixelColor(x, y).getRgb()[:3]
        if lo < v < hi:
            assert abs(strip(v)[0] - shown[0]) <= 6 and strip(v)[1:] == (0, 0) == shown[1:]
    mid = strip((lo + hi) / 2)
    assert 110 < mid[0] < 145 and mid[1:] == (0, 0)
    win.set_display(mode="Grayscale")
    assert settle(win) and strip(hi + 30) == (255, 255, 255) and strip(lo - 30) == (0, 0, 0)
    win.set_display(mode="Composite")
    win.set_position(c=1)                             # B&C on 647: green
    assert settle(win) and strip(d.display_range(1)[1] + 10) == hs.GREEN
    s = win.contrast.sliders["Minimum"]               # moved: the strip follows at once
    s.setValue(s.value() + 30)
    lo1, hi1 = d.display_range(1)
    assert strip(lo1 - 10) == (0, 0, 0) and strip(hi1 + 10) == hs.GREEN
    # a plane of 4 values (100 to 103): its bars are 64 bins apart; under each, and at the
    # marks of min and max, the strip shows that value as the image does (0, 64, 128, 192)
    plane = np.repeat(np.arange(100, 104, dtype=np.uint16), 48 * 16).reshape(48, 64)
    assert win.open_path(write_dax(str(tmp_path / "four"), np.stack([plane] * 3)))
    plot = win.contrast.plot
    assert win.doc.display_range() == (100, 103) and plot.labels() == ("100", "103")
    img, y = _plot_pixels(plot)
    r = plot.bars_rect()
    assert np.flatnonzero(plot.hist).tolist() == [0, 64, 128, 192]
    for v, i in zip(range(100, 104), (0, 64, 128, 192)):
        x = r.left() + i * r.width() / 256            # the left edge of value v's bar
        assert abs(plot.x_of(v) - x) < 0.5
        assert img.pixelColor(int(x + r.width() / 512), y).getRgb()[:3] == (int(index8(np.uint16(v), 100, 103)),) * 3


def test_the_line_goes_through_the_strip(win, tmp_path):
    """The black line (brightness on screen) is drawn from the strip, column by column: on a
    plane of a single value after Auto (display range v to v) it stays black, along the bottom,
    as the strip and the image are; on a plane of 4 values it steps where the strip does."""
    def line_and_strip():
        plot = win.contrast.plot
        img, y = _plot_pixels(plot)
        r = plot.bars_rect()
        x0, top, h = int(r.left()), int(r.top()), plot.BARS_H
        rows = {x: [yy for yy in range(top, top + h) if img.pixelColor(x, yy).getRgb()[:3] == (0, 0, 0)]
                for x in range(x0, x0 + int(r.width()))}
        strip = {x: max(img.pixelColor(x, y).getRgb()[:3]) for x in rows}    # its brightness (gray here)
        return rows, strip, top + h - 1, h
    rng = np.random.default_rng(5)
    for value in (0, 100):
        data = np.stack([np.full((48, 64), value)] + [rng.normal(2000, 150, (48, 64))] * 2).astype(np.uint16)
        assert win.open_path(write_dax(str(tmp_path / f"blank{value}"), data))
        win.dims.sliders["frame"].setValue(0)
        win.flush()
        win.contrast.auto()
        assert win.doc.display_range() == (value, value) and win.contrast.plot.labels() == (str(value),) * 2
        assert win.canvas.image.convertToFormat(QImage.Format_RGB888).pixelColor(10, 10).getRgb()[:3] == (0, 0, 0)
        rows, strip, bottom, _ = line_and_strip()
        assert set(strip.values()) == {0} and all(ys == [bottom] for ys in rows.values())
    plane = np.repeat(np.arange(100, 104, dtype=np.uint16), 48 * 16).reshape(48, 64)
    assert win.open_path(write_dax(str(tmp_path / "four"), np.stack([plane] * 3)))
    assert win.doc.display_range() == (100, 103)
    rows, strip, bottom, h = line_and_strip()
    assert sorted(set(strip.values())) == [0, 64, 128, 192]
    for x, ys in rows.items():                        # the line's height over each column: the strip's
        assert ys and min(abs(yy - (bottom - strip[x] / 255 * (h - 1))) for yy in ys) <= 1


@pytest.mark.parametrize("gesture", ["pan", "wheel", "fit", "click"])
def test_working_in_the_image_restarts_auto(win, gen, gesture):
    """ImageJ's B&C runs setupNewImage when it is activated again from the image window:
    after a pan, zoom or fit the next Auto starts over at threshold 5000."""
    from PySide6.QtGui import QWheelEvent

    win.open_path(gen["hal_v2"])
    panel, c = win.contrast, win.canvas
    first = win.doc.display_range()                  # v2: the open-time Auto is the first click
    assert panel.bc.auto_threshold == 5000
    panel.auto()
    assert panel.bc.auto_threshold == 2500
    assert wait_until(lambda: not win.loader.busy())  # the movie is prefetched
    reads = win.loader.reads                          # nothing is read again
    if gesture == "pan":
        QTest.mousePress(c, Qt.MiddleButton, Qt.NoModifier, QPoint(100, 100))
        QTest.mouseMove(c, QPoint(130, 90))
        QTest.mouseRelease(c, Qt.MiddleButton, Qt.NoModifier, QPoint(130, 90))
    elif gesture == "wheel":
        centre = QPointF(c.width() / 2, c.height() / 2)
        QApplication.sendEvent(c, QWheelEvent(centre, c.mapToGlobal(centre), QPoint(0, 0), QPoint(0, 120),
                                              Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    elif gesture == "fit":
        win.fit_to_window()
    else:
        QTest.mouseClick(c, Qt.RightButton, Qt.NoModifier, QPoint(100, 100))
    assert panel.bc.auto_threshold == 0 and win.loader.reads == reads
    assert (panel.bc.min, panel.bc.max) == tuple(map(float, win.doc.display_range()))
    win.doc.set_display_range(*first)
    panel.auto()
    assert panel.bc.auto_threshold == 5000 and win.doc.display_range() == first


def test_preset_delete_asks_first(win, gen):
    win.open_path(gen["le"])
    for name in ("two", "three"):
        assert win.settings.set_preset(name, {"channels": 2, "slices": "auto", "frames": 1})
    dlg = win.make_hyperstack_dialog()
    dlg.preset_combo.activated.emit(dlg.preset_combo.findText("three"))

    def answer(button):
        def click(box):
            assert isinstance(box, QMessageBox) and box.text() == 'Delete the preset "three"?'
            box.button(button).click()
        return click
    run_modal(answer(QMessageBox.No))
    dlg.delete_button.click()
    assert sorted(Settings().presets) == ["three", "two"] and dlg.preset_combo.currentText() == "three"
    run_modal(answer(QMessageBox.Yes))
    dlg.delete_button.click()
    assert sorted(Settings().presets) == ["two"]
    assert [dlg.preset_combo.itemText(i) for i in range(dlg.preset_combo.count())] == ["", "two"]
