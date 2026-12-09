"""What a movie opens with: its layout (HAL settings or a guess from pixel values), the middle
z, and each channel's range from ImageJ's Auto (first click) on its middle plane."""
import gc
import os
import shutil
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from helpers import FakeMovie, data, settle, wait_until
from make_data import damage_chunk, movie, write_dax
from slow_movie import NAS_ZARR, SlowMovie
from stackview import contrast as C
from stackview import hyperstack as hs
from stackview.document import Document
from stackview.io_open import open_movie
from stackview.presets import LAST_USED, Settings
from stackview.ui_main import MainWindow

ZSCAN = data("zscan")
DAX1 = os.path.join(ZSCAN, "dax_set", "Experiments", "H1U2", "Conv_zscan_007.dax")
DAX2 = os.path.join(ZSCAN, "dax_set", "Experiments", "H2U3", "Conv_zscan_007.dax")
ZARR1 = os.path.join(ZSCAN, "zarr_set", "Experiments", "H11C12", "Conv_zscan_000.zarr")
ZARR2 = os.path.join(ZSCAN, "zarr_set", "Experiments", "H12C13", "Conv_zscan_000.zarr")
SIDECARS = (".inf", ".xml", ".off", ".power")

# ImageJ's Auto, first click (threshold 5000), on each channel's plane at the middle z, as
# stored (rounded); then what the next Auto click gives on that plane (threshold 2500).
FIRST_CLICK = {
    DAX1: [(1671, 2292), (1248, 2568), (860, 3447)],
    DAX2: [(1670, 2718), (1304, 2531), (1051, 3700)],
    ZARR1: [(226, 1165), (695, 3022), (302, 3615)],
    ZARR2: [(213, 1187), (682, 3157), (316, 4137)],
}
SECOND_CLICK = {
    DAX1: [(1692, 2292), (1303, 2362), (1071, 3408)],
    DAX2: [(1699, 2442), (1328, 2435), (1122, 3582)],
    ZARR1: [(226, 998), (695, 3022), (302, 2850)],
    ZARR2: [(213, 1125), (714, 2964), (316, 2864)],
}
SHAPE = {DAX1: (3, 60), DAX2: (3, 60), ZARR1: (3, 40), ZARR2: (3, 40)}


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1000, 750)
    w.show()
    yield w
    w.close()


def copy_movie(src, dest_dir, name=None, sidecars=SIDECARS):
    """A copy of a fixture movie (and the sidecars named) in dest_dir; returns its path."""
    base, ext = os.path.splitext(src)
    name = name or os.path.basename(base)
    dest = os.path.join(str(dest_dir), name + ext)
    (shutil.copytree if os.path.isdir(src) else shutil.copyfile)(src, dest)
    for s in sidecars:
        shutil.copyfile(base + s, os.path.join(str(dest_dir), name + s))
    return dest


# ---- the numbers on the real movies ------------------------------------------------------------
def test_open_time_auto_is_imagejs_first_click_at_the_middle_z():
    """The pure computation, independent of the window: plane statistics of the middle-z
    plane, auto_adjust from a fresh state (0 -> threshold 5000)."""
    for path, ranges in FIRST_CLICK.items():
        m = open_movie(path)
        c, nz = SHAPE[path]
        for ch in range(c):
            s = C.plane_stats(m.frame(c * (nz // 2) + ch))
            thr, rng = C.auto_adjust(s, 0)
            assert thr == C.AUTO_THRESHOLD and C.store_range(*rng) == ranges[ch]
            assert C.store_range(*C.auto_adjust(s, thr)[1]) == SECOND_CLICK[path][ch]


@pytest.mark.parametrize("path", list(FIRST_CLICK))
def test_open_shows_the_hal_layout_at_the_middle_z_with_auto_ranges(win, path):
    c, nz = SHAPE[path]
    assert win.open_path(path)
    d, panel = win.doc, win.contrast
    assert (d.nc, d.nz, d.nt, d.mode, d.c, d.z, d.t) == (3, nz, 1, hs.COMPOSITE, 0, nz // 2, 0)
    assert [d.display_range(ch) for ch in range(3)] == FIRST_CLICK[path]
    assert [ch.color for ch in d.channels] == [hs.RED, hs.GREEN, hs.BLUE]
    assert d.auto_seeds == {ch: 3 * (nz // 2) + ch for ch in range(3)}
    assert win.layout_label.text() == f"HAL settings: 3 channels (750/647/488), {nz} z"
    assert win.dims.value_labels["z"].text() == f"{nz // 2 + 1}/{nz}"
    assert win.dims.value_labels["c"].text() == "1/3 750"
    assert panel.channel_label.text() == "Channel: 750" and panel.channel_label.isVisibleTo(panel)
    assert panel.captions["Minimum"].text() == f"Minimum: {FIRST_CLICK[path][0][0]}" and panel.bc.auto_threshold == 5000
    assert sorted(win.planes) == [0, 1, 2] and win.canvas.image.format().name.endswith("RGB888")
    assert set(win.shown[4]) == {3 * (nz // 2) + ch for ch in range(3)}
    win._cursor_moved((5, 5))
    vals = [int(win.doc.plane(c=ch)[5, 5]) for ch in range(3)]
    assert win.pixel_label.text() == f"x=5, y=5, value=750:{vals[0]}, 647:{vals[1]}, 488:{vals[2]}"
    panel.auto()                                    # the next click continues ImageJ's sequence
    assert d.display_range(0) == SECOND_CLICK[path][0] and panel.bc.auto_threshold == 2500
    win.dims.sliders["c"].setValue(1)               # another channel's open-time plane: primed too
    win.flush()
    assert panel.bc.auto_threshold == 5000 and panel.channel_label.text() == "Channel: 647"
    panel.auto()
    assert d.display_range(1) == SECOND_CLICK[path][1]
    win.dims.sliders["c"].setValue(0)               # c1's range was changed: Auto starts fresh
    win.flush()
    assert panel.bc.auto_threshold == 0
    panel.auto()
    assert d.display_range(0) == FIRST_CLICK[path][0]
    assert win.errors == [] and win.note_label.toolTip() == ""


def test_primed_panel_matches_imagej_after_one_click(win):
    """ImageJ: setupNewImage on the plane at its own min/max, then Auto once."""
    assert win.open_path(DAX1)
    bc = win.contrast.bc
    s = C.plane_stats(win.doc.plane())
    ref = C.BrightnessContrast()
    ref.setup(s.min, s.max, s.min, s.max)
    ref.auto(s)
    assert (bc.min, bc.max, bc.default_min, bc.default_max) == (ref.min, ref.max, s.min, s.max) == \
        (1671.16796875, 2291.63671875, 1509.0, 3313.0)
    assert (bc.slider_range, bc.positions()) == (360, (32, 155, 265, 298))
    assert [s.value() for s in win.contrast.sliders.values()] == [32, 155, 265, 298]


def test_working_in_the_image_or_another_z_restarts_auto(win):
    assert win.open_path(DAX1)
    panel, c = win.contrast, win.canvas
    centre = QPointF(c.width() / 2, c.height() / 2)
    QApplication.sendEvent(c, QWheelEvent(centre, c.mapToGlobal(centre), QPoint(0, 0), QPoint(0, 120),
                                          Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    assert panel.bc.auto_threshold == 0 and win.doc.auto_seeds == {}
    panel.auto()                                    # fresh: the first click again
    assert win.doc.display_range(0) == (1671, 2292) and panel.bc.auto_threshold == 5000

    assert win.open_path(DAX2) and win.open_path(DAX1)
    win.dims.sliders["z"].setValue(0)               # elsewhere: Auto starts fresh, as in v1
    win.flush()
    assert panel.bc.auto_threshold == 0
    win.dims.sliders["z"].setValue(30)              # back on the open-time plane: primed again
    win.flush()
    assert panel.bc.auto_threshold == 5000
    panel.auto()
    assert win.doc.display_range(0) == (1692, 2292)


def test_reset_on_the_open_time_plane_gives_its_min_max(win):
    assert win.open_path(DAX1)
    win.contrast.reset()
    assert win.doc.display_range(0) == (1509, 3313) and 0 not in win.doc.auto_seeds
    assert win.doc.auto_seeds == {1: 91, 2: 92}


def test_switching_to_the_same_layout_keeps_the_view_and_sets_new_ranges(win):
    assert win.open_path(DAX1)
    win.dims.sliders["c"].setValue(2)
    win.dims.sliders["z"].setValue(7)
    win.flush()
    win.canvas._zoom_about(QPointF(40, 40), 3.0)
    zoom, offset = win.canvas.zoom, QPointF(win.canvas.offset)
    drawn = []
    win.canvas.set_image = (lambda f: lambda *a, **k: (drawn.append(win.doc.movie.path), f(*a, **k)))(
        win.canvas.set_image)
    assert win.open_path(DAX2)
    assert (win.doc.c, win.doc.z, win.doc.t) == (2, 7, 0)
    assert win.canvas.zoom == zoom and win.canvas.offset == offset
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[DAX2]
    panel = win.contrast                             # not the open-time plane: fresh
    s = C.plane_stats(win.doc.plane())
    assert panel.bc.auto_threshold == 0 and (panel.bc.default_min, panel.bc.default_max) == (s.min, s.max)
    assert drawn and set(drawn) == {DAX2}            # the old movie is never drawn after the switch
    assert win.open_path(ZARR1)                      # another layout: fresh, but as many channels:
    assert (win.doc.c, win.doc.z, win.doc.t) == (2, 20, 0) and win.canvas.fitting    # the same channel


def test_a_preset_with_limits_overrides_the_open_time_ranges(win):
    win.settings.set_preset("hal", {"channels": 3, "slices": "auto", "frames": 1, "mode": "Composite",
                                    "limits": [[1, 2], [3, 4], [5, 6]]})
    win.settings.set_preset("hal nolim", {"channels": 3, "slices": "auto", "frames": 1, "mode": "Composite"})
    assert win.open_path(DAX1)
    assert win.apply_preset("hal nolim")            # same channels, no limits: ranges stay
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[DAX1]
    assert win.apply_preset("hal")
    d = win.doc
    assert [d.display_range(ch) for ch in range(3)] == [(1, 2), (3, 4), (5, 6)]
    assert d.auto_seeds == {} and (d.c, d.z, d.t) == (0, 0, 0)
    win.contrast.auto()                             # frame 1: the first click there
    assert d.display_range(0) == (1654, 2263)
    assert win.layout_label.text() == ""


def test_hyperstack_to_stack_and_the_dialog_proposes_the_detected_layout(win):
    win.settings.set_last_used(True, {"channels": 2, "slices": "auto", "frames": 1, "order": "xyzct",
                                      "mode": "Color"})
    assert win.open_path(DAX1)
    dlg = win.make_hyperstack_dialog()
    assert (dlg.spins["c"].value(), dlg.auto_boxes["z"].isChecked(), dlg.spins["z"].value(),
            dlg.spins["t"].value()) == (3, True, 60, 1)
    assert dlg.order_combo.currentText() == "xyczt(default)" and dlg.mode_combo.currentText() == "Composite"
    assert dlg.preset_combo.currentText() == "" and dlg.preset_combo.findText(LAST_USED) >= 0
    win.hyperstack_to_stack()
    d = win.doc
    assert not d.hyperstack and d.plane_index() == 0 and d.display_range() == (1671, 2292)
    assert win.make_hyperstack_dialog().spins["c"].value() == 3
    dlg = win.make_hyperstack_dialog()
    dlg.accept()
    win.convert(*dlg.result_dims, from_file=dlg.result_from_preset)
    assert (d.nc, d.nz, d.mode) == (3, 60, hs.COMPOSITE) and d.channel_names() == ["750", "647", "488"]
    dlg = win.make_hyperstack_dialog()               # after a user conversion: as in v1
    assert dlg.preset_combo.currentText() == LAST_USED and dlg.spins["c"].value() == 3
    win.convert(3, 60, 1, "xyzct", hs.COMPOSITE)     # another order: no names any more
    assert d.channel_names() is None and win.dims.value_labels["c"].text() == "1/3"
    win._cursor_moved((1, 1))
    assert win.pixel_label.text().startswith("x=1, y=1, value=c1:")


def test_names_survive_another_split_of_the_same_colours():
    d = Document(open_movie(DAX1))
    d.frame_names = ("750", "647", "488")
    d.to_hyperstack(3, 30, 2, 0, hs.COLOR)
    assert d.channel_names() == ["750", "647", "488"] and d.channel_label(1) == "647"
    d.to_hyperstack(1, 180, 1)
    assert d.channel_names() is None and d.channel_label(0) == "C1"


def test_a_fixed_16bit_range_wins_over_the_open_time_auto(win):
    assert win.open_path(DAX1)
    assert win.contrast.apply_set(0, 0, unsigned16=12)
    assert win.open_path(ZARR1)
    assert [win.doc.display_range(ch) for ch in range(3)] == [(0, 4095)] * 3
    assert win.doc.auto_seeds == {} and win.contrast.bc.auto_threshold == 0


def test_an_unreadable_middle_plane_takes_the_nearest_readable_plane(win, tmp_path):
    path = copy_movie(ZARR1, tmp_path)
    damage_chunk(path, 61)                            # 647 nm at the middle z
    assert win.open_path(path)
    d = win.doc
    s = C.plane_stats(open_movie(path).frame(58))     # 647 nm at z = 19
    assert d.display_range(1) == C.store_range(*C.auto_adjust(s, 0)[1]) == (622, 3003)
    assert d.auto_seeds[1] == 58
    assert [d.display_range(ch) for ch in (0, 2)] == [(226, 1165), (302, 3615)]
    tip = win.note_label.toolTip()
    assert "No automatic contrast" not in tip
    assert "Frame 62 could not be read" in win.canvas.message and win.planes == {}
    assert win.errors == []


def test_a_read_error_only_once_at_the_middle_z_is_read_again(win, tmp_path, monkeypatch):
    """A network blip on the first read of the middle plane: it is read again after a pause
    and sets the range (not the nearest z, nor 0-65535 for the whole session)."""
    from stackview import ui_main
    path = copy_movie(ZARR1, tmp_path)
    real, failed = ui_main.open_movie, []

    def blip_once(*a, **k):
        m = real(*a, **k)
        read = m.read_frame

        def read_frame(i):
            if i == 61 and not failed:
                failed.append(i)
                raise OSError(64, "The specified network name is no longer available")
            return read(i)
        m.read_frame = read_frame
        return m
    monkeypatch.setattr(ui_main, "open_movie", blip_once)
    assert win.open_path(path) and failed == [61]
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[ZARR1]
    assert win.doc.auto_seeds[1] == 61 and win.note_label.toolTip() == ""
    win.dims.sliders["z"].setValue(19)
    win.flush()
    win.dims.sliders["z"].setValue(20)
    win.flush()
    assert win.frame_error is None and set(win.planes) == {0, 1, 2}


def test_a_missing_chunk_at_the_middle_z_takes_the_nearest_plane_with_data(win, tmp_path):
    """A copy still running (or interrupted) leaves chunks missing: they read as the fill
    value, a plane without data, which must not give its channel a (0, 0) range."""
    path = copy_movie(ZARR1, tmp_path)
    os.remove(os.path.join(path, "data", "60.0.0"))   # 750 nm at the middle z (z = 20)
    assert win.open_path(path)
    d = win.doc
    s = C.plane_stats(open_movie(path).frame(57))       # 750 nm at z = 19
    assert d.display_range(0) == C.store_range(*C.auto_adjust(s, 0)[1]) and d.auto_seeds[0] == 57
    assert [d.display_range(ch) for ch in (1, 2)] == FIRST_CLICK[ZARR1][1:]
    assert win.note_label.toolTip() == "Contrast for 750 from z 20: frame 61 holds no data." and win.errors == []


def test_a_channel_without_data_near_the_middle_z_gets_the_full_range_and_a_note(win, tmp_path):
    path = copy_movie(ZARR1, tmp_path)
    for f in range(0, 120, 3):                          # every 750 nm plane
        os.remove(os.path.join(path, "data", f"{f}.0.0"))
    assert win.open_path(path)
    d = win.doc
    assert d.display_range(0) == (0, 65535) and 0 not in d.auto_seeds    # frame 1 has no data either
    assert [d.display_range(ch) for ch in (1, 2)] == FIRST_CLICK[ZARR1][1:]
    assert "No automatic contrast for 750: frame 61 holds no data." in win.note_label.toolTip()


def test_a_store_still_being_written_gets_v1s_range_from_frame_1(win, tmp_path):
    """Chunks 30..119 not there yet: no plane near the middle z holds data, so every channel
    gets v1's range (frame 1's min/max) and a note, not 0-65535."""
    path = copy_movie(ZARR1, tmp_path)
    for f in range(30, 120):
        os.remove(os.path.join(path, "data", f"{f}.0.0"))
    assert win.open_path(path)
    d = win.doc
    first = open_movie(path).frame(0)
    assert [d.display_range(ch) for ch in range(3)] == [(int(first.min()), int(first.max()))] * 3
    assert "No automatic contrast for 647: frame 62 holds no data." in win.note_label.toolTip()


def test_open_time_auto_skips_planes_without_data():
    ramp = np.arange(64, dtype=np.uint16).reshape(8, 8)
    frames = [np.zeros((8, 8), np.uint16) if i in (3, 4) else ramp * (i + 1) for i in range(9)]
    d = Document(FakeMovie(frames))
    d.start_auto_ranges()                               # middle plane 4, then 3, then 5
    assert d.pending_ranges == {0: ("auto", 4)}
    assert d.resolve_pending_ranges() == ["Contrast from plane 6: frame 5 holds no data."]
    assert d.auto_seeds == {0: 5} and d.pending_ranges == {}
    assert d.display_range() == C.store_range(*C.auto_adjust(C.plane_stats(frames[5]), 0)[1])


@pytest.mark.async_view
def test_limits_still_waiting_for_the_open_time_auto_cannot_be_saved(win, monkeypatch):
    from stackview import ui_main
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: SlowMovie(real(*a, **k), latency=0.3))
    assert win.open_path(ZARR1)
    assert win.doc.pending_ranges and win.current_limits(3) is None
    dlg = win.make_hyperstack_dialog()
    assert dlg.save_preset("early", include_limits=True)
    assert "limits" not in win.settings.get("early")
    assert settle(win)
    assert win.current_limits(3) == [list(r) for r in FIRST_CLICK[ZARR1]]


def test_a_plain_stack_opens_at_its_middle_plane_with_auto(win, tmp_path):
    path = write_dax(str(tmp_path / "plain"), movie(10))
    assert win.open_path(path)
    d, panel = win.doc, win.contrast
    assert not d.hyperstack and win.position_label.text() == "6/10"
    assert d.display_range() == (20480, 23540) and d.auto_seeds == {0: 5}
    assert (panel.bc.slider_range, panel.bc.positions(), panel.bc.auto_threshold) == (614, (0, 610, 308, 308), 5000)
    assert not panel.channel_label.isVisibleTo(panel)
    assert win.layout_label.text() == "Guessed from pixel values: 1 channel"
    panel.auto()
    assert d.display_range() == (20480, 23540) and panel.bc.auto_threshold == 2500


def test_reopening_a_movie_reads_nothing_again(win, monkeypatch):
    from stackview import ui_main
    reads = []
    real = ui_main.open_movie

    def counting(path, *a, **k):
        m = real(path, *a, **k)
        r = m.read_frame
        m.read_frame = lambda i: reads.append((path, i)) or r(i)
        return m
    monkeypatch.setattr(ui_main, "open_movie", counting)
    assert win.open_path(ZARR1)
    assert wait_until(lambda: not win.loader.busy())
    assert sorted(i for p, i in reads if p == ZARR1) == list(range(120))   # every frame once (prefetch)
    assert win.open_path(ZARR2) and wait_until(lambda: not win.loader.busy())
    assert win.open_path(ZARR1) and wait_until(lambda: not win.loader.busy())
    assert sorted(i for p, i in reads if p == ZARR1) == list(range(120))   # nothing read again
    assert sorted(i for p, i in reads if p == ZARR2) == list(range(120))
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[ZARR1]
    assert win.contrast.bc.auto_threshold == 5000


# ---- layout guessed from pixel values -----------------------------------------------------------
def test_without_settings_the_layout_is_guessed(win, tmp_path):
    path = copy_movie(DAX1, tmp_path, sidecars=(".inf",))
    ready = []
    win.layout_ready.connect(lambda: ready.append(win.layout_label.text()))
    assert win.open_path(path)
    assert ready == ["Guessed from pixel values: 3 channels, 60 z"]
    d = win.doc
    assert (d.nc, d.nz, d.mode, d.c, d.z) == (3, 60, hs.COMPOSITE, 0, 30) and d.channel_names() is None
    assert [d.display_range(ch) for ch in range(3)] == FIRST_CLICK[DAX1]
    assert "HAL settings not used: no HAL settings file" in win.layout_label.toolTip()
    assert win.dims.value_labels["c"].text() == "1/3" and win.contrast.channel_label.text() == "Channel: C1"
    dlg = win.make_hyperstack_dialog()
    assert (dlg.spins["c"].value(), dlg.mode_combo.currentText()) == (3, "Composite")


@pytest.mark.async_view
def test_the_guess_runs_in_the_background(win, tmp_path, monkeypatch):
    from stackview import ui_main
    path = copy_movie(ZARR1, tmp_path, sidecars=(".inf",))
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: SlowMovie(real(*a, **k), **NAS_ZARR))
    ticks = []
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    gc.collect()    # the test session's garbage: collected now, not in a 0.1 s pause below
    timer.start()
    try:
        t0 = time.perf_counter()
        assert win.open_path(path)
        assert time.perf_counter() - t0 < 0.3
        assert win.layout_label.text() == "Detecting channels..." and not win.doc.hyperstack
        assert wait_until(lambda: win.doc.hyperstack and win._view_req is None and win._guess is None)
    finally:    # a QTimer held by a failure's traceback is freed by the GC on any thread: a crash
        timer.stop()
        del timer
    print(f"\nMEASURED guess on a simulated NAS: {time.perf_counter() - t0:.2f} s, "
          f"max event-loop gap {max(np.diff(ticks)) * 1e3:.0f} ms")
    assert max(np.diff(ticks)) < 0.1
    assert (win.doc.nc, win.doc.nz, win.doc.z) == (3, 40, 20)
    assert win.layout_label.text() == "Guessed from pixel values: 3 channels, 40 z"
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[ZARR1]


@pytest.mark.async_view
def test_a_layout_chosen_while_guessing_stays(win, tmp_path):
    path = copy_movie(DAX1, tmp_path, sidecars=(".inf",))
    win.settings.set_preset("six", {"channels": 6, "slices": "auto", "frames": 1, "mode": "Color"})
    assert win.open_path(path)
    assert win._guess is not None
    assert win.apply_preset("six")
    assert settle(win)
    assert (win.doc.nc, win.doc.nz, win.doc.mode) == (6, 30, hs.COLOR) and win.layout_label.text() == ""


def test_a_guess_that_does_not_divide_the_movie_keeps_the_plain_stack(win, tmp_path):
    m = open_movie(DAX1)
    frames = np.stack([m.frame(i) for i in range(179)])
    path = write_dax(str(tmp_path / "short"), frames)
    assert win.open_path(path)
    assert not win.doc.hyperstack and win.doc.plane_index() == 89
    assert "Pixel values suggest 3 channels, but 179 frames is not a multiple of 3" in win.note_label.toolTip()


def test_hal_settings_that_do_not_fit_the_frame_count_say_so_without_a_guess(win, tmp_path):
    path = copy_movie(DAX1, tmp_path)
    with open(path, "r+b") as f:
        f.truncate(178 * 128 * 128 * 2)
    asked = []
    real = win.loader.request
    win.loader.request = lambda m, frames, *a, **k: asked.append(list(frames)) or real(m, frames, *a, **k)
    assert win.open_path(path)
    assert not win.doc.hyperstack and win.doc.plane_index() == 89
    assert win.layout_label.text() == "HAL settings: 3 frames per z step, 178 frames (not whole z steps): plain stack"
    assert "178 frames is not a multiple of the 3 frames per z step" in win.note_label.toolTip()
    assert all(len(f) < 24 for f in asked)              # no pixel guess was read


def test_a_damaged_settings_file_is_reported(win, tmp_path):
    path = copy_movie(DAX1, tmp_path)
    xml = path[:-4] + ".xml"
    data = open(xml, "rb").read()
    open(xml, "wb").write(data[:data.index(b"</z_offsets>") + 12])     # cut short by a copy
    assert win.open_path(path)
    assert win.layout_label.text() == "Guessed from pixel values: 3 channels, 60 z"
    assert "HAL settings not used: Conv_zscan_007.xml could not be read: no element found" in \
        win.layout_label.toolTip()
    assert "HAL settings Conv_zscan_007.xml could not be read: no element found" in win.note_label.toolTip()


@pytest.mark.parametrize("second", ["no settings", "damaged settings"])
def test_a_guessed_layout_like_the_last_one_keeps_the_view(win, tmp_path, second):
    a = copy_movie(DAX1, tmp_path, "A", sidecars=(".inf",))
    b = copy_movie(DAX2, tmp_path, "B", sidecars=(".inf", ".xml"))
    if second == "damaged settings":
        open(b[:-4] + ".xml", "wb").write(b"<settings><acquisition>")
    else:
        os.remove(b[:-4] + ".xml")
    assert win.open_path(a) and win.doc.nc == 3
    win.dims.sliders["c"].setValue(2)
    win.dims.sliders["z"].setValue(7)
    win.flush()
    win.canvas._zoom_about(QPointF(40, 40), 2.0)
    zoom, offset = win.canvas.zoom, QPointF(win.canvas.offset)
    assert win.open_path(b)
    assert win.layout_label.text() == "Guessed from pixel values: 3 channels, 60 z"
    assert (win.doc.c, win.doc.z, win.doc.t) == (2, 7, 0)
    assert win.canvas.zoom == zoom and win.canvas.offset == offset and not win.canvas.fitting
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[DAX2]   # still its own Auto
    one = write_dax(str(tmp_path / "one"), np.stack([open_movie(DAX1).frame(i) for i in range(0, 180, 3)]))
    assert win.open_path(one)                           # 128 x 128 too, but 1 channel: fresh
    assert win.layout_label.text() == "Guessed from pixel values: 1 channel"
    assert win.doc.plane_index() == 30 and win.canvas.fitting


def test_an_aborted_hal_movie_shows_its_whole_z_steps(win, tmp_path):
    path = copy_movie(DAX1, tmp_path)
    inf = path[:-4] + ".inf"
    text = open(inf).read().replace("number of frames = 180", "number of frames = 177")
    assert "177" in text
    open(inf, "w").write(text)
    with open(path, "r+b") as f:
        f.truncate(177 * 128 * 128 * 2)
    assert win.open_path(path)
    assert (win.doc.nc, win.doc.nz, win.doc.z) == (3, 59, 29)
    assert "Only 177 of the 180 z-scan frames are in the image stack" in win.note_label.toolTip()


# ---- opening while loading ----------------------------------------------------------------------
@pytest.mark.async_view
def test_opening_another_movie_while_one_loads(win, monkeypatch):
    from stackview import ui_main
    slow = []
    real = ui_main.open_movie

    def open_(path, *a, **k):
        m = real(path, *a, **k)
        if path == DAX1:
            slow.append(SlowMovie(m, latency=0.3, max_concurrent=4))
            return slow[-1]
        return m
    monkeypatch.setattr(ui_main, "open_movie", open_)
    assert win.open_path(DAX1)
    assert win.canvas.image is None and win.canvas.message.startswith("Loading Conv_zscan_007.dax")
    assert not win.contrast.auto_button.isEnabled() and "loading..." in win.position_label.text()
    drawn = []
    real_set = win.canvas.set_image
    win.canvas.set_image = lambda *a, **k: (drawn.append(win.doc.movie.path), real_set(*a, **k))
    assert win.open_path(ZARR1)
    switched = time.perf_counter()
    assert settle(win) and wait_until(lambda: not win.loader.busy())
    assert drawn and set(drawn) == {ZARR1}
    assert all(start < switched for _, start, _ in slow[0].log)      # nothing more of DAX1 read
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[ZARR1]


@pytest.mark.async_view
def test_a_kept_view_is_not_redrawn_before_its_ranges_are_known(win, monkeypatch):
    from stackview import ui_main
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie",
                        lambda p, *a, **k: SlowMovie(real(p, *a, **k), latency=0.3) if p == DAX2 else real(p, *a, **k))
    assert win.open_path(DAX1) and settle(win)
    win.dims.sliders["z"].setValue(7)
    win.flush()
    assert settle(win)
    old = win.canvas.image
    assert win.open_path(DAX2)
    assert win.doc.z == 7 and win.canvas.image is old             # kept view: the old image stays
    assert not win.contrast.auto_button.isEnabled()
    win.render()                                                  # e.g. a zoom or resize meanwhile
    assert win.canvas.image is old
    assert settle(win)
    assert win.canvas.image is not old and win.doc.pending_ranges == {}
    assert [win.doc.display_range(ch) for ch in range(3)] == FIRST_CLICK[DAX2]
    assert win.contrast.auto_button.isEnabled()


@pytest.mark.async_view
def test_closing_while_loading(win, monkeypatch):
    from stackview import ui_main
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: SlowMovie(real(*a, **k), latency=0.2))
    assert win.open_path(DAX1)
    win.close_document()
    pumped = time.perf_counter() + 0.5
    wait_until(lambda: time.perf_counter() > pumped)
    assert win.doc is None and win.canvas.image is None and win.errors == []


@pytest.mark.async_view
def test_a_drag_on_a_simulated_nas_never_blocks_and_ends_on_the_slider_position(win, monkeypatch):
    """The user's case: a HAL zarr on the NAS (270 ms per chunk read, 4 at a time)."""
    from stackview import ui_main
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: SlowMovie(real(*a, **k), **NAS_ZARR))
    assert win.open_path(ZARR1)
    assert settle(win) and win.shown[2] == 20
    ticks = []
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    timer.start()
    s = win.dims.sliders["z"]
    s.setSliderDown(True)
    for z in list(range(20, 40)) + list(range(39, -1, -1)) + list(range(0, 13)):
        s.setValue(z)
        end = time.perf_counter() + 0.03
        while time.perf_counter() < end:
            QApplication.processEvents()
            time.sleep(0.001)
    s.setSliderDown(False)
    assert wait_until(lambda: win._view_req is None and not win._pending and win.shown[2] == 12)
    print(f"\nMEASURED NAS drag: max event-loop gap {max(np.diff(ticks)) * 1e3:.0f} ms")
    assert max(np.diff(ticks)) < 0.1
    assert win.doc.z == 12 and win.shown[1:4] == (0, 12, 0) and win.canvas.step == 1
    assert all(win.planes[ch] is win.doc.plane(c=ch) for ch in range(3))


def test_fake_movies_without_a_path_open(win, monkeypatch):
    from stackview import ui_main
    fm = FakeMovie([np.full((16, 16), i, np.uint16) for i in range(4)])
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: fm)
    assert win.open_path("anything") and win.doc.plane_index() == 2 and win.layout_label.text() == ""


# ---- round-2 fixes ---------------------------------------------------------------------------
def slow_open(monkeypatch, **params):
    from stackview import ui_main
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: SlowMovie(real(*a, **k), **params))


def always_on_movie(tmp_path):
    """A 3-colour .dax of 60 time points with HAL settings of lock mode 'Always On' (no z
    scan): guessed as c + t."""
    mid = frames_of(DAX1)[90:93]
    return write_with_settings(tmp_path, noisy(np.tile(mid, (60, 1, 1))),
                               {b"<lock_mode type=\"string\">Hardware Z Scan": b"<lock_mode type=\"string\">Always On"})


@pytest.mark.async_view
@pytest.mark.parametrize("kind", ["z", "t"])
def test_the_arrow_keys_step_z_after_a_guess_replaced_the_plain_slider(win, tmp_path, monkeypatch, kind):
    """Keys go to the application's focus widget (the window is active, as at the keyboard):
    the new z slider (t for a movie of time points) must have the focus once the guess
    turned the plain stack into c / z (c / t)."""
    from PySide6.QtCore import QEvent
    from PySide6.QtTest import QTest
    if kind == "z":
        path = copy_movie(DAX1, tmp_path, sidecars=(".inf",))    # no HAL settings: guessed
    else:
        path = always_on_movie(tmp_path)
    slow_open(monkeypatch, latency=0.05)
    win.activateWindow()
    assert wait_until(lambda: QApplication.activeWindow() is win, 2)
    assert win.open_path(path)
    win.dims.sliders["frame"].setFocus()                          # the user clicked the slider
    QApplication.processEvents()
    assert win._guess is not None
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Right)      # while the channels are detected
    win.flush()
    assert wait_until(lambda: win._guess is None) and settle(win)
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)    # the old slider is gone
    QApplication.processEvents()
    assert win.doc.nc == 3 and QApplication.focusWidget() is win.dims.sliders[kind]
    pos = getattr(win.doc, kind)
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Right)
    win.flush()
    assert getattr(win.doc, kind) == pos + 1


@pytest.mark.async_view
def test_the_arrow_keys_step_t_after_next_movie_in_folder_to_a_guessed_movie(win, tmp_path, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtTest import QTest
    first = always_on_movie(tmp_path)
    second = copy_movie(first, tmp_path, "Conv_zscan_008", sidecars=(".inf", ".xml"))
    slow_open(monkeypatch, latency=0.05)
    win.activateWindow()
    assert wait_until(lambda: QApplication.activeWindow() is win, 2)
    assert win.open_path(first) and settle(win) and win.doc.nt == 60
    win.dims.sliders["t"].setFocus()
    for _ in range(2):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key_Right)
        win.flush()
    assert settle(win) and win.doc.t == 2
    assert wait_until(lambda: win.browser.tree.currentIndex().isValid())    # the tree shows it
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Period, Qt.ControlModifier)    # Next Movie
    assert wait_until(lambda: win.doc.movie.path == second, 5)
    assert wait_until(lambda: win._guess is None) and settle(win)
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()
    assert win.doc.nt == 60 and QApplication.focusWidget() is win.dims.sliders["t"]
    t = win.doc.t
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Right)
    win.flush()
    assert win.doc.t == t + 1


def test_a_guess_from_frames_without_data_claims_nothing_and_is_guessed_again(win, tmp_path):
    path = copy_movie(ZARR1, tmp_path, sidecars=())               # no settings; a copy still running:
    aside = tmp_path / "aside"
    aside.mkdir()
    for f in range(30, 120):                                      # chunks 30.. not there yet
        shutil.move(os.path.join(path, "data", f"{f}.0.0"), str(aside / f"{f}.0.0"))
    assert win.open_path(path)
    assert (win.doc.nc, win.doc.hyperstack, win.layout_label.text()) == (1, False, "")
    assert "Could not guess the channels: the sampled frames hold no data." in win.note_label.toolTip()
    for f in range(30, 120):                                      # the copy is complete
        shutil.move(str(aside / f"{f}.0.0"), os.path.join(path, "data", f"{f}.0.0"))
    win.close_document()
    assert win.open_path(path)
    assert (win.doc.nc, win.doc.nz) == (3, 40)
    assert win.layout_label.text() == "Guessed from pixel values: 3 channels, 40 z"


def test_too_few_frames_to_tell_the_channels_claim_nothing(win):
    for name in ("real_hal_dax_crop.dax", "real_hal_zarr_crop.zarr"):
        assert win.open_path(data(name))
        assert not win.doc.hyperstack and win.layout_label.text() == ""
        assert "guess" not in win.note_label.toolTip()


@pytest.mark.async_view
def test_a_range_set_while_the_channels_are_detected_stays(win, tmp_path, monkeypatch):
    path = copy_movie(DAX1, tmp_path, sidecars=(".inf",))
    slow_open(monkeypatch, latency=0.1)
    assert win.open_path(path)
    assert wait_until(lambda: win.canvas.image is not None and win._view_req is None)
    assert win._guess is not None and win.contrast.set_button.isEnabled()   # the plain stack, detecting
    assert win.contrast.apply_set(1500, 2500)
    assert wait_until(lambda: win._guess is None) and settle(win)
    d = win.doc
    assert d.nc == 3 and [d.display_range(c) for c in range(3)] == [(1500, 2500)] * 3   # ImageJ's copy


@pytest.mark.async_view
def test_reset_while_a_new_z_loads_resets_to_the_plane_on_screen(win, monkeypatch):
    slow_open(monkeypatch, latency=0.2)
    assert win.open_path(ZARR1) and settle(win)
    win.dims.sliders["c"].setValue(1)
    win.flush()
    assert settle(win)
    shown = win.contrast.stats                                    # 647 at z = 20, on screen
    win.dims.sliders["z"].setValue(1)                             # far from z = 20: not read yet
    win.flush()
    assert win._view_req is not None and win.contrast.reset_button.isEnabled()
    win.contrast.reset()
    assert win.doc.display_range(1) == (int(shown.min), int(shown.max))
    assert settle(win) and win.doc.display_range(1) == (int(shown.min), int(shown.max))


@pytest.mark.parametrize("kind", ["dax", "zarr"])
def test_a_movie_recorded_again_under_its_name_never_shows_old_frames(win, tmp_path, kind):
    from make_data import write_hal_v2
    n = 12
    old = np.full((n, 16, 16), 1000, np.uint16) + np.arange(n, dtype=np.uint16)[:, None, None]
    old[:, 0, 0] = 0
    new = old + 4000
    new[:, 0, 0] = 0
    path = (write_dax(str(tmp_path / "movie"), old) if kind == "dax"
            else write_hal_v2(str(tmp_path / "movie.zarr"), old))
    assert win.open_path(path) and wait_until(lambda: not win.loader.busy())
    if kind == "dax":                                             # HAL records to the same name again
        write_dax(str(tmp_path / "movie"), new)
        meta = path
    else:
        shutil.rmtree(path)
        write_hal_v2(path, new)
        meta = os.path.join(path, "data", ".zarray")
    later = time.time_ns() + 10**9                                # (whatever the file system's clock step)
    os.utime(meta, ns=(later, later))
    seen = []
    for k in range(n):
        win.doc.set_plane(k)
        win._pending = True
        win.flush()
        assert wait_until(lambda: not win.loader.busy() and win._view_req is None and win._guess is None)
        seen.append(int(win.planes[0][5, 5]) if win.planes else None)
    assert seen[0] in (None, 1000, 5000) and seen[1:] == list(range(5001, 5012)), seen
    assert int(win.doc.plane()[5, 5]) == 5011
    assert f"{os.path.basename(path)} changed on disk: opened again." in win.note_label.toolTip()


def test_the_pixel_readout_shows_at_once_after_a_movie_of_the_same_size_opens(win):
    assert win.open_path(ZARR1)
    point = QPointF(win.canvas.width() / 2, win.canvas.height() / 2)
    win._open_dropped(ZARR2, point)                               # as a drop on the image does
    assert win.doc.movie.name == os.path.basename(ZARR2) and win.cursor is not None
    x, y = win.cursor
    vals = [int(win.doc.plane(c=ch)[y, x]) for ch in range(3)]
    assert win.pixel_label.text() == f"x={x}, y={y}, value=750:{vals[0]}, 647:{vals[1]}, 488:{vals[2]}"


@pytest.mark.async_view
def test_a_failed_open_leaves_the_prefetch_of_the_movie_shown_running(win, tmp_path, monkeypatch):
    from stackview.frame_cache import movie_key
    slow_open(monkeypatch, latency=0.02)
    assert win.open_path(ZARR1) and settle(win)
    broken = tmp_path / "broken.dax"
    broken.write_bytes(b"\0" * 10)                                # no .inf: cannot be opened
    assert not win.open_path(str(broken), from_browser=True)      # the prefetch stopped meanwhile
    m = win.doc.movie
    assert wait_until(lambda: all((movie_key(m), f) in win.cache for f in range(m.n_frames)), 20)


# ---- read errors while the open-time Auto runs -------------------------------------------------
def failing_open(monkeypatch, fails):
    """Movies whose read_frame(i) raises fails(i) (an exception, or None to read); returns the
    list of failed reads."""
    from stackview import ui_main
    real, failed = ui_main.open_movie, []

    def open_(*a, **k):
        m = real(*a, **k)
        read = m.read_frame

        def read_frame(i):
            e = fails(i)
            if e is not None:
                failed.append(i)
                raise e
            return read(i)
        m.read_frame = read_frame
        return m
    monkeypatch.setattr(ui_main, "open_movie", open_)
    return failed


def test_two_unreadable_planes_of_one_channel_end_in_an_error_image(win, tmp_path):
    """The middle plane of 647 and the one below are damaged: the open-time Auto takes the
    one above, the middle z shows its error, and nothing is read again and again."""
    from stackview.frame_cache import movie_key
    path = copy_movie(ZARR1, tmp_path)
    for f in (61, 58):
        damage_chunk(path, f)
    assert win.open_path(path)
    d = win.doc
    assert win._view_req is None and d.pending_ranges == {} and d.auto_seeds[1] == 64
    assert d.display_range(1) == C.store_range(*C.auto_adjust(C.plane_stats(open_movie(path).frame(64)), 0)[1])
    assert win.canvas.message.startswith("Frame 62 could not be read: chunk 61 is incomplete")
    assert win.note_label.toolTip().startswith("Contrast for 647 from z 22: Frame 62 could not be read")
    assert win.contrast.auto_button.isEnabled()
    assert wait_until(lambda: not win.loader.busy(), 20)
    reads = win.loader.reads
    assert reads <= 120 + 8 and all((movie_key(d.movie), f) in win.cache for f in range(120) if f not in (58, 61))
    pump = time.perf_counter() + 0.5
    wait_until(lambda: time.perf_counter() > pump)
    assert win.loader.reads == reads


def test_a_share_gone_after_open_settles_with_notes_and_few_reads(win, monkeypatch):
    from stackview import ui_main
    from stackview.document import AUTO_RETRIES, AUTO_SEARCH
    monkeypatch.setattr(ui_main, "AUTO_RETRY_S", 0.01)
    failed = failing_open(monkeypatch, lambda i: OSError(64, "The specified network name is no longer available"))
    assert win.open_path(ZARR1)
    d = win.doc
    assert win._view_req is None and d.pending_ranges == {}
    assert [d.display_range(ch) for ch in range(3)] == [(0, 65535)] * 3          # v1: frame 1 unreadable
    tip = win.note_label.toolTip()
    assert all(f"No automatic contrast for {n}: Frame" in tip for n in ("750", "647", "488")), tip
    assert "could not be read" in win.canvas.message and win.contrast.auto_button.isEnabled()
    planes = 3 * (2 * AUTO_SEARCH + 1 + AUTO_RETRIES) + 1          # each Auto plane once, the middle ones again
    assert len(failed) <= planes + 8, len(failed)                  # (+ a few prefetch reads, then it pauses)
    n = len(failed)
    pump = time.perf_counter() + 0.5
    wait_until(lambda: time.perf_counter() > pump)
    assert len(failed) - n <= 4                                    # no loop over the failing frames


@pytest.mark.async_view
def test_auto_clicked_while_another_channels_plane_is_read_again_goes_on(win, monkeypatch):
    """647's middle plane failed once (a share blip): the composite waits for its retry while
    the user clicks Auto on 750. The redraw after the retry is the same plane for B&C, so the
    next click is ImageJ's third, not its first again."""
    from stackview import ui_main
    monkeypatch.setattr(ui_main, "AUTO_RETRY_S", 0.3)
    error = OSError(64, "The specified network name is no longer available")
    failed = failing_open(monkeypatch, lambda i: error if i == 61 and not failed else None)
    panel = win.contrast
    assert win.open_path(ZARR1)
    assert wait_until(lambda: panel.auto_button.isEnabled() and panel.stats is not None, 5)
    assert failed == [61] and win._retry_timer.isActive() and panel.bc.auto_threshold == 5000
    panel.auto()
    assert win.doc.display_range(0) == SECOND_CLICK[ZARR1][0] and panel.bc.auto_threshold == 2500
    assert settle(win) and win.doc.display_range(1) == FIRST_CLICK[ZARR1][1] and win.frame_error is None
    s, thr = C.plane_stats(open_movie(ZARR1).frame(60)), 0
    for _ in range(3):
        thr, rng = C.auto_adjust(s, thr)
    panel.auto()
    assert win.doc.display_range(0) == C.store_range(*rng) and panel.bc.auto_threshold == thr


@pytest.mark.parametrize("outage", [True, False])
def test_a_middle_plane_the_share_did_not_deliver_is_read_again(win, monkeypatch, outage):
    """The share does not answer for a moment while the movie opens: the middle planes are
    read again after a pause and set the contrast. A plane that keeps failing is given up
    after AUTO_RETRIES: its channel takes the nearest z, and a note says so."""
    from stackview import ui_main
    from stackview.document import AUTO_RETRIES
    monkeypatch.setattr(ui_main, "AUTO_RETRY_S", 0.1 if outage else 0.01)
    until = time.perf_counter() + 0.3
    error = OSError(64, "The specified network name is no longer available")
    failed = failing_open(monkeypatch, (lambda i: error if time.perf_counter() < until else None) if outage
                          else (lambda i: error if i == 61 else None))
    assert win.open_path(ZARR1) and failed
    d = win.doc
    assert d.pending_ranges == {} and win._view_req is None
    if outage:
        assert win.frame_error is None and [d.display_range(ch) for ch in range(3)] == FIRST_CLICK[ZARR1]
        assert d.auto_seeds == {0: 60, 1: 61, 2: 62} and win.note_label.toolTip() == ""
        assert win.contrast.bc.auto_threshold == C.AUTO_THRESHOLD      # Auto goes on from the first click
    else:
        assert failed.count(61) == 1 + AUTO_RETRIES and d.auto_seeds[1] == 58
        assert d.display_range(1) == (622, 3003)                      # 647 at z 19
        assert win.note_label.toolTip().startswith("Contrast for 647 from z 20: Frame 62 could not be read")


# ---- HAL settings whose z steps are not colours ---------------------------------------------------
def frames_of(path):
    m = open_movie(path)
    return np.stack([m.frame(i) for i in range(m.n_frames)])


def write_with_settings(tmp_path, frames, replace):
    """A .dax of these frames with DAX1's settings file, edited by replace {old: new}."""
    base = str(tmp_path / "Conv_zscan_007")
    write_dax(base, frames)
    xml = open(DAX1[:-4] + ".xml", "rb").read()
    for old, new in replace.items():
        assert old in xml
        xml = xml.replace(old, new)
    open(base + ".xml", "wb").write(xml)
    return base + ".dax"


def noisy(planes, seed=3):
    return np.clip(np.random.default_rng(seed).poisson(planes.astype(np.float64)), 0, 65535).astype(np.uint16)


def test_a_z_scan_without_the_shutter_sequence_is_guessed_from_pixels(win, tmp_path):
    """'Run Shutters' off: each z was imaged 3 times under one light, not in 3 colours."""
    one = frames_of(DAX1)[2::3]                                    # 488 nm, 60 z
    path = write_with_settings(tmp_path, noisy(np.repeat(one, 3, axis=0)),
                               {b'<auto_shutters type="boolean">True': b'<auto_shutters type="boolean">False'})
    assert win.open_path(path)
    assert (win.doc.nc, win.doc.hyperstack) == (1, False)
    assert win.layout_label.text() == "Guessed from pixel values: 1 channel"
    assert "HAL settings not used: the shutter sequence did not run" in win.layout_label.toolTip()


def test_a_shutter_file_of_four_colours_with_z_steps_of_three_is_guessed(win, tmp_path):
    d, z = frames_of(DAX1), frames_of(ZARR1)
    chans = [d[0::3][:45], d[1::3][:45], d[2::3][:45], np.concatenate([z[1::3], z[1::3][:5]]) * 2]
    frames = np.empty((180,) + d.shape[1:], np.uint16)
    for k, ch in enumerate(chans):
        frames[k::4] = ch
    path = write_with_settings(tmp_path, frames, {b"shutter_750_647_488_s60": b"shutter_750_647_488_405_s45"})
    assert win.open_path(path)
    assert (win.doc.nc, win.doc.nz) == (4, 45)
    assert win.layout_label.text() == "Guessed from pixel values: 4 channels, 45 z"
    assert "the shutter file names 4 colours, the z steps hold 3 frames" in win.layout_label.toolTip()


@pytest.mark.parametrize("mode", [b"Always On", b"No lock"])
def test_a_guess_with_settings_of_a_fixed_focus_shows_time_points(win, tmp_path, mode):
    """Not a hardware z scan: after the channels come time points, not z."""
    mid = frames_of(DAX1)[90:93]                                   # 750/647/488 at one focus
    path = write_with_settings(tmp_path, noisy(np.tile(mid, (60, 1, 1))),
                               {b"<lock_mode type=\"string\">Hardware Z Scan": b"<lock_mode type=\"string\">" + mode})
    assert win.open_path(path)
    d = win.doc
    assert (d.nc, d.nz, d.nt, d.c, d.z, d.t) == (3, 1, 60, 0, 0, 0)
    assert win.layout_label.text() == "Guessed from pixel values: 3 channels (750/647/488), 60 t"
    assert d.auto_layout_preset() == {"channels": 3, "slices": 1, "frames": "auto", "order": hs.ORDERS[0],
                                      "mode": "Composite"}


# ---- clicking on while a guess runs ----------------------------------------------------------------
@pytest.mark.async_view
@pytest.mark.parametrize("then", ["C", "A"])
def test_the_next_movie_keeps_the_view_while_the_one_shown_is_still_guessed(win, tmp_path, monkeypatch, then):
    """A, B and C have the same frame size and (guessed) layout. B opened, still detecting its
    channels, when the next movie opens: the view kept is A's (c, z, zoom, pan), which B holds
    for its own guess, not B's plain-stack placeholder."""
    paths = {k: copy_movie(DAX1, tmp_path, k, sidecars=(".inf",)) for k in "ABC"}
    slow_open(monkeypatch, latency=0.05)
    assert win.open_path(paths["A"]) and settle(win) and win.doc.nc == 3
    win.dims.sliders["c"].setValue(1)
    win.dims.sliders["z"].setValue(10)
    win.flush()
    assert settle(win)
    win.canvas._zoom_about(QPointF(40, 40), 2.0)
    zoom, offset = win.canvas.zoom, QPointF(win.canvas.offset)
    assert win.open_path(paths["B"]) and win._guess is not None
    assert win.open_path(paths[then]) and settle(win)
    d = win.doc
    assert d.movie.path == paths[then] and (d.nc, d.c, d.z, d.t) == (3, 1, 10, 0)
    assert win.canvas.zoom == zoom and win.canvas.offset == offset
