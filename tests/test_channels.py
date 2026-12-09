"""One colour at a time: the Channels tool (channels drawn, B&C's channel), the c slider it
replaces, what is read for a single colour, and the display kept for the next movie."""
import os
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox

from helpers import FakeMovie, data, settle, wait_until
from make_data import write_dax
from slow_movie import SlowMovie
from stackview import hyperstack as hs
from stackview.contrast import plane_stats
from stackview.document import Document, prefetch_order
from stackview.frame_cache import movie_key
from stackview.io_open import open_movie
from stackview.loader import OPEN
from stackview.presets import Settings
from stackview.render import GRAY_LUT, composite_sum, index8, lut_from_color
from stackview.ui_main import MainWindow

ZSCAN = data("zscan")
DAX1 = os.path.join(ZSCAN, "dax_set", "Experiments", "H1U2", "Conv_zscan_007.dax")
DAX2 = os.path.join(ZSCAN, "dax_set", "Experiments", "H2U3", "Conv_zscan_007.dax")
ZARR1 = os.path.join(ZSCAN, "zarr_set", "Experiments", "H11C12", "Conv_zscan_000.zarr")
FIRST_CLICK = {DAX1: [(1671, 2292), (1248, 2568), (860, 3447)],
               DAX2: [(1670, 2718), (1304, 2531), (1051, 3700)],
               ZARR1: [(226, 1165), (695, 3022), (302, 3615)]}


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1000, 750)
    w.show()
    yield w
    w.close()


def fake(nc=3, nz=6, h=8, w=8):
    """Frame f holds 1000 * (f % nc) + 10 * (f // nc) + pixel index (distinct per channel and z)."""
    px = np.arange(h * w, dtype=np.uint16).reshape(h, w)
    return FakeMovie([(1000 * (f % nc) + 10 * (f // nc) + px).astype(np.uint16) for f in range(nc * nz)])


def hyper(nc=3, nz=6, mode="Composite"):
    d = Document(fake(nc, nz))
    d.to_hyperstack(nc, nz, 1, mode=mode)
    return d


def click(box):
    """A click on a checkbox's box."""
    QTest.mouseClick(box, Qt.LeftButton, Qt.NoModifier, QPoint(6, box.height() // 2))


def click_name(panel, i):
    """A click on channel i's name (its row, outside the box)."""
    row = panel.rows[i]
    QTest.mouseClick(row, Qt.LeftButton, Qt.NoModifier, row.name.geometry().center())


def double_click(w, pos):
    """A double-click on widget w at pos as Qt delivers it: a press, a release, a press, the
    double-click, a release (QTest.mouseDClick sends the double-click alone)."""
    local, glob = QPointF(pos), QPointF(w.mapToGlobal(pos))
    for kind, buttons in ((QEvent.MouseButtonPress, Qt.LeftButton), (QEvent.MouseButtonRelease, Qt.NoButton),
                          (QEvent.MouseButtonPress, Qt.LeftButton), (QEvent.MouseButtonDblClick, Qt.LeftButton),
                          (QEvent.MouseButtonRelease, Qt.NoButton)):
        QApplication.sendEvent(w, QMouseEvent(kind, local, glob, Qt.LeftButton, buttons, Qt.NoModifier))


def dclick_name(panel, i):
    """A double-click on channel i's name."""
    row = panel.rows[i]
    double_click(row, row.name.geometry().center())


def dclick_box(panel, i):
    """A double-click on channel i's box."""
    box = panel.boxes[i]
    double_click(box, QPoint(6, box.height() // 2))


def swatches(panel):
    """The colour of each channel's swatch."""
    return [r.swatch.pixmap().toImage().pixelColor(5, 5).getRgb()[:3] for r in panel.rows]


def ticks(panel):
    """The channel boxes: x ticked, . not (~ partly ticked: there is no such state any more)."""
    return "".join({Qt.Checked: "x", Qt.PartiallyChecked: "~"}.get(b.checkState(), ".") for b in panel.boxes)


def current(panel):
    """The row shown as B&C's channel: highlighted, its name in bold (None: no row is)."""
    marked = [i for i, r in enumerate(panel.rows) if r.current]
    assert all(r.name.font().bold() == r.current for r in panel.rows)
    assert len(marked) <= 1
    return marked[0] if marked else None


def open_fake(win, monkeypatch, m, nc=3):
    """Open FakeMovie m in the window as a movie whose channels were guessed before (nc)."""
    from stackview import ui_main
    monkeypatch.setattr(ui_main, "open_movie", lambda *a, **k: m)
    win._guesses[movie_key(m)] = nc
    assert win.open_path("fake.dax")


def colours(img, y=None):
    """The (r, g, b) of a row of an image (the middle row by default)."""
    img = img.convertToFormat(QImage.Format_RGB888)
    y = img.height() // 2 if y is None else y
    return [img.pixelColor(x, y).getRgb()[:3] for x in range(img.width())]


# ---- the document: ImageJ's modes and active channels ---------------------------------------------
def test_modes_follow_imagejs_set_mode():
    d = hyper()
    assert (d.mode, d.active, d.shown_channels()) == (hs.COMPOSITE, [True] * 3, [0, 1, 2])
    d.set_position(c=1)
    assert d.set_mode("Color") and d.active == [False, True, False] and d.shown_channels() == [1]
    assert not d.set_mode(hs.COLOR)                       # unchanged
    assert d.set_mode("Grayscale") and d.shown_channels() == [1]
    d.set_position(c=2)                                   # the current channel is the one drawn
    assert d.active == [False, False, True] and d.shown_channels() == [2]
    assert d.set_mode("Composite") and d.active == [True] * 3 and d.c == 2   # every channel again
    plain = Document(fake(1, 6))
    assert not plain.set_mode("Color") and plain.shown_channels() == [0]
    many = hyper(9, 2)                                    # > 8 channels: never Composite
    assert many.mode == hs.COLOR and not many.set_mode("Composite")


def test_composite_checkboxes_never_leave_nothing_or_a_hidden_current_channel():
    d = hyper()
    d.set_position(c=1)
    assert d.set_channel_active(0, False) == (False, True) and d.shown_channels() == [1, 2]
    assert d.set_channel_active(1, False) == (True, True)  # the current channel hidden: the nearest drawn
    assert d.c == 2 and d.shown_channels() == [2]
    assert d.set_channel_active(2, False) == (False, False) and d.shown_channels() == [2]   # the last stays
    assert d.set_channel_active(0, True) == (False, True) and d.shown_channels() == [0, 2]
    d.set_position(c=1)                                   # a channel made current is ticked
    assert d.shown_channels() == [0, 1, 2] and d.active == [True] * 3
    assert d.set_channel_active(1, False) == (True, True) and d.c == 0      # nearest of 0 and 2: the lower
    assert d.set_active_channels([1]) == (True, True) and d.shown_channels() == [1]
    assert d.set_active_channels([0, 2]) == (True, True) and d.c == 0   # nearest of them, the lower on a tie
    assert d.set_active_channels([]) == (False, False) and d.set_active_channels([5]) == (False, False)
    assert d.shown_channels() == [0, 2]


def test_a_channel_made_current_is_ticked_and_stays_ticked():
    """No channel is drawn with its box unticked (there is no partly ticked box): whatever makes
    a channel current (stackctl --channel, the c slider when the tool is closed, a pixel guess
    that keeps the position) ticks it in Composite, and it stays ticked when c moves on."""
    d = hyper()
    d.set_channel_active(1, False)                        # 750 + 488
    assert d.shown_channels() == [0, 2] and d.c == 0
    assert d.set_position(c=1)[0] and d.active == [True, True, True]
    assert d.set_position(c=2)[0] and d.shown_channels() == [0, 1, 2]
    assert d.display_state() == (3, hs.COMPOSITE, (True, True, True), 2)
    e = hyper()
    assert e.set_display((3, hs.COMPOSITE, (True, False, False), 0), c=1)    # the position kept: 647
    assert e.c == 1 and e.active == [True, True, False] and e.shown_channels() == [0, 1]


def test_names_pick_the_current_channel_and_show_one_channel_alone():
    d = hyper()
    d.set_channel_active(1, False)                        # 750 + 488, B&C on 750
    assert d.select_channel(2) == (True, False) and (d.c, d.shown_channels()) == (2, [0, 2])
    assert d.select_channel(1) == (True, True) and (d.c, d.shown_channels()) == (1, [0, 1, 2])  # ticked too
    assert d.select_channel(1) == (False, False)
    assert d.set_channel_active(0, False) == (False, True) and d.c == 1   # a box never moves B&C ...
    assert d.set_channel_active(0, True) == (False, True) and d.c == 1
    assert d.set_channel_active(1, False) == (True, True) and d.c == 0    # ... unless it hides its channel
    assert d.solo_channel(2) == (True, True) and (d.c, d.shown_channels()) == (2, [2])      # alone
    assert d.solo_channel(2) == (False, True) and (d.c, d.shown_channels()) == (2, [0, 1, 2])   # all again
    assert d.solo_channel(0) == (True, True) and d.shown_channels() == [0]
    assert d.solo_channel(1) == (True, True) and (d.c, d.shown_channels()) == (1, [1])      # another alone
    assert d.mode == hs.COMPOSITE


def test_a_click_in_the_tool_makes_color_or_grayscale_the_same_composite_first():
    d = hyper(mode="Color")
    d.set_position(c=1)                                   # Color 647
    assert d.shown_channels() == [1]
    assert d.set_channel_active(2, True) == (False, True)                   # tick 488: 647 + 488
    assert (d.mode, d.c, d.shown_channels()) == (hs.COMPOSITE, 1, [1, 2])
    d.set_mode("Color")
    assert d.select_channel(0) == (True, True) and (d.mode, d.shown_channels()) == (hs.COMPOSITE, [0, 1])
    d.set_mode("Color")
    d.set_position(c=1)
    d.select_channel(0)                                   # a double-click on 750's name: 750 alone
    d.solo_channel(0)
    assert (d.mode, d.c, d.shown_channels()) == (hs.COMPOSITE, 0, [0])
    d.set_mode("Color")
    d.select_channel(0)                                   # ... on the name of the channel shown: all
    assert d.solo_channel(0) == (False, True) and d.shown_channels() == [0, 1, 2]
    g = hyper(mode="Grayscale")
    g.set_position(c=1)
    assert g.set_channel_active(1, False) == (False, True)    # the box of the one drawn: it stays, in colour
    assert (g.mode, g.c, g.shown_channels()) == (hs.COMPOSITE, 1, [1])
    g.set_mode("Grayscale")
    assert g.set_channel_active(2, True) == (False, True) and (g.mode, g.shown_channels()) == (hs.COMPOSITE, [1, 2])
    many = hyper(9, 2)                                    # > 8 channels: always Color, a click picks the channel
    assert many.set_channel_active(3, True) == (True, True) and (many.mode, many.shown_channels()) == (hs.COLOR, [3])
    assert many.select_channel(4)[0] and many.solo_channel(5)[0] and many.shown_channels() == [5]
    assert many.set_channel_active(5, False) == (False, False) and many.mode == hs.COLOR


def test_render_draws_only_the_channels_drawn():
    d = hyper()
    d.set_position(z=3)
    planes = [d.plane(c=c) for c in range(3)]
    for c, (lo, hi) in enumerate([(0, 100), (1000, 1200), (2000, 2300)]):
        d.set_display_range(lo, hi, c)
    d.set_channel_active(1, False)
    drawn, (kind, rgb) = d.render()
    assert kind == "rgb" and set(drawn) == {0, 2}
    assert np.array_equal(rgb, composite_sum([planes[0], planes[2]], [(0, 100), (2000, 2300)],
                                             [hs.RED, hs.BLUE]))
    d.set_mode("Color")
    d.set_position(c=1)
    drawn, (kind, idx, lut) = d.render()
    assert kind == "indexed" and set(drawn) == {1}
    assert np.array_equal(idx, index8(planes[1], 1000, 1200)) and np.array_equal(lut, lut_from_color(hs.GREEN))
    d.set_mode("Grayscale")
    assert np.array_equal(d.render()[1][2], GRAY_LUT)


def test_the_view_needs_only_the_channels_drawn_and_the_open_time_auto_all():
    d = Document(fake(), reader=None)
    d.to_hyperstack(3, 6, 1, mode="Color")
    d.set_position(1, 1, 0)
    d.start_auto_ranges()                                 # middle z = 3: frames 9, 10, 11
    assert d.needed_frames(view=True) == [d.file_frame(c=1)] + [10]
    assert set(d.needed_frames()) == {d.file_frame(c=1), 9, 10, 11}
    assert d.pending_stats(view=True) == [10] and set(d.pending_stats()) == {9, 10, 11}
    assert d.drawn_pending()
    d.hold({4: np.zeros((8, 8), np.uint16), 10: np.ones((8, 8), np.uint16)})
    assert d.missing_frames(view=True) == [] and set(d.missing_frames()) == {9, 11}


def test_prefetch_reads_the_channels_drawn_first_nearest_z_first():
    fm = np.arange(3 * 10 * 2, dtype=np.int64)
    pos = {f: (f % 3, (f // 3) % 10, f // 30) for f in range(60)}
    order = prefetch_order(fm, 3, 10, 2, 4, 1, None, [2]).tolist()
    assert sorted(order) == list(range(60))
    assert [pos[f] for f in order[:5]] == [(2, z, 1) for z in (4, 5, 3, 6, 2)]
    assert {pos[f][0] for f in order[:20]} == {2} and {pos[f][0] for f in order[20:]} == {0, 1}
    assert [pos[f][1:] for f in order[20:24]] == [(4, 1), (4, 1), (5, 1), (5, 1)]
    assert prefetch_order(fm, 3, 10, 2, 4, 1, 7, [2]).tolist() == order[:7]
    assert prefetch_order(fm, 3, 10, 2, 4, 1, 25, [2]).tolist() == order[:25]
    every = prefetch_order(fm, 3, 10, 2, 4, 1)
    assert np.array_equal(prefetch_order(fm, 3, 10, 2, 4, 1, None, [0, 1, 2]), every)
    d = hyper()
    d.set_channel_active(1, False)
    assert {f % 3 for f in d.prefetch_plan(12)().tolist()} == {0, 2}


def test_layout_changes_set_the_channels_drawn_as_now():
    d = hyper()
    d.set_channel_active(0, False)
    d.to_hyperstack(3, 6, 1, mode="Composite")            # Stack to Hyperstack again: every channel
    assert d.shown_channels() == [0, 1, 2]
    d.to_hyperstack(3, 6, 1, mode="Grayscale")
    assert d.mode == hs.GRAYSCALE and d.active == [True, False, False]
    d.to_stack()
    assert (d.mode, d.active, d.shown_channels()) == (hs.GRAYSCALE, [True], [0])
    state = hyper().display_state()
    assert not d.set_display(state) and not hyper(2).set_display(state)


# ---- the Channels tool --------------------------------------------------------------------------
def test_the_channels_tool_dock(win):
    dock, panel = win.channels_dock, win.channels
    assert win.dockWidgetArea(dock) == Qt.RightDockWidgetArea == win.dockWidgetArea(win.contrast_dock)
    assert dock.isVisible() and panel.rows == [] and not panel.findChildren(QComboBox)   # no mode list
    assert dock.toggleViewAction() in win.menuBar().actions()[2].menu().actions()     # View
    tool = [a for a in win.findChildren(type(dock.toggleViewAction())) if a.text() == "&Channels Tool..."]
    assert len(tool) == 1 and tool[0].shortcut().toString() == "Ctrl+Shift+Z"
    dock.hide()
    tool[0].trigger()
    assert dock.isVisible()
    assert win.open_path(DAX1)
    assert dock.geometry().bottom() < win.contrast_dock.geometry().top()   # above B&C
    assert not panel.findChildren(QComboBox)              # a row per channel: box, colour, name
    assert [r.name.text() for r in panel.rows] == ["750", "647", "488"] and ticks(panel) == "xxx"
    assert swatches(panel) == [hs.RED, hs.GREEN, hs.BLUE]
    assert current(panel) == 0                            # B&C's channel: highlighted, in bold
    shade = [colours(r.grab().toImage())[-3] for r in panel.rows]
    assert shade[0] != shade[1] == shade[2]
    assert all(r.box.text() == "" and r.box.focusPolicy() == Qt.NoFocus for r in panel.rows)
    assert all("Double-click" in r.toolTip() and r.name.text() in r.toolTip() for r in panel.rows)
    # the names are what picks B&C's channel: a hand over them, and B&C's channel label says so
    assert all((r.cursor().shape(), r.box.cursor().shape()) == (Qt.PointingHandCursor, Qt.ArrowCursor)
               for r in panel.rows)
    assert "click its name in the Channels Tool" in win.contrast.channel_label.toolTip()
    win.convert(3, 60, 1, "xyzct", hs.COMPOSITE)          # no names any more
    assert [r.name.text() for r in panel.rows] == ["C1", "C2", "C3"]
    win.hyperstack_to_stack()                             # a plain stack: nothing to choose
    assert not any(r.isEnabled() for r in panel.rows) and current(panel) is None

    def disabled():                                       # no clicks offered, nor a hand
        return all((r.toolTip(), r.box.toolTip(), r.cursor().shape()) == (
            "One channel: nothing to choose.", "", Qt.ArrowCursor) for r in panel.rows)
    assert panel.rows and disabled()
    win.convert(1, 180, 1)                                # one channel: likewise
    assert not any(r.isEnabled() for r in panel.rows) and disabled()
    win.convert(3, 60, 1, 0, hs.COLOR)                    # Color (Stack to Hyperstack): the channel drawn ticked
    assert win.doc.mode == hs.COLOR and ticks(panel) == "x.." and current(panel) == 0
    assert all(r.toolTip().startswith("Click: B&C adjusts") and r.cursor().shape() == Qt.PointingHandCursor
               for r in panel.rows)
    win.close_document()
    assert panel.rows == []


def test_a_click_on_a_name_picks_the_channel_and_a_double_click_shows_it_alone(win):
    assert win.open_path(DAX1)
    panel, d = win.channels, win.doc
    click_name(panel, 1)                                  # B&C on 647; every channel still drawn
    assert settle(win) and (d.c, d.shown_channels(), current(panel)) == (1, [0, 1, 2], 1)
    assert win.contrast.channel_label.text() == "Channel: 647" and win.contrast.channel == 1
    dclick_name(panel, 1)                                 # 647 alone
    assert settle(win) and (d.c, d.shown_channels(), ticks(panel)) == (1, [1], ".x.")
    assert set(win.planes) == {1} and d.mode == hs.COMPOSITE
    row = colours(win.canvas.image)
    assert all(r == 0 == b for r, _, b in row) and any(g for _, g, _ in row)     # green only
    dclick_name(panel, 2)                                 # 488 alone
    assert settle(win) and (d.c, d.shown_channels(), ticks(panel), current(panel)) == (2, [2], "..x", 2)
    dclick_name(panel, 2)                                 # the channel shown alone: every channel again
    assert settle(win) and (d.c, d.shown_channels(), ticks(panel)) == (2, [0, 1, 2], "xxx")
    click_name(panel, 1)
    click(panel.boxes[1])                                 # B&C's channel unticked: the nearest, the lower
    assert settle(win) and (d.c, ticks(panel), current(panel)) == (0, "x.x", 0)
    assert win.contrast.channel_label.text() == "Channel: 750"
    click_name(panel, 1)                                  # a name not ticked: ticked, and B&C's
    assert settle(win) and (d.c, ticks(panel), d.shown_channels()) == (1, "xxx", [0, 1, 2])
    click(panel.boxes[2])                                 # a box: drawn or not, B&C stays
    assert settle(win) and (d.c, ticks(panel), set(win.planes)) == (1, "xx.", {0, 1})
    click(panel.boxes[2])
    assert settle(win) and (d.c, ticks(panel)) == (1, "xxx")
    # two quick clicks on a box tick it off and on, as on any checkbox: nothing shown alone, and
    # B&C stays where it was, also on the current channel's box (the second click makes it current again)
    dclick_box(panel, 2)
    assert settle(win) and (d.c, d.shown_channels(), ticks(panel), current(panel)) == (1, [0, 1, 2], "xxx", 1)
    dclick_box(panel, 1)                                  # B&C's channel
    assert settle(win) and (d.c, d.shown_channels(), ticks(panel), current(panel)) == (1, [0, 1, 2], "xxx", 1)
    assert win.contrast.channel_label.text() == "Channel: 647" and set(win.planes) == {0, 1, 2}
    click(panel.boxes[1])                                 # two slow clicks: B&C moves on, and stays there
    click(panel.boxes[1])
    assert settle(win) and (d.c, ticks(panel), current(panel)) == (0, "xxx", 0)
    click(panel.boxes[2])                                 # a box not ticked: on and off
    dclick_box(panel, 2)
    assert settle(win) and (d.c, ticks(panel), current(panel)) == (0, "xx.", 0)


def test_composite_with_channels_unticked(win):
    assert win.open_path(DAX1)
    panel, d = win.channels, win.doc
    click(panel.boxes[0])
    settle(win)
    assert d.shown_channels() == [1, 2] and set(win.planes) == {1, 2} and d.c == 1   # c was 750
    assert win.contrast.channel_label.text() == "Channel: 647" and current(panel) == 1
    win._cursor_moved((3, 4))
    v = {c: int(p[4, 3]) for c, p in win.planes.items()}
    assert win.pixel_label.text() == f"x=3, y=4, value=647:{v[1]}, 488:{v[2]}"
    click(panel.boxes[1])
    click(panel.boxes[2])       # the last one: stays ticked
    settle(win)
    assert d.shown_channels() == [2] and ticks(panel) == "..x"
    rgb = win.canvas.image.convertToFormat(win.canvas.image.Format.Format_RGB888)
    assert rgb.pixelColor(5, 5).red() == 0 == rgb.pixelColor(5, 5).green()            # blue only
    assert [win.doc.display_range(c) for c in range(3)] == FIRST_CLICK[DAX1]
    win.set_position(c=0)                                 # B&C on 750 (e.g. stackctl --channel): ticked
    assert settle(win) and d.shown_channels() == [0, 2] and set(win.planes) == {0, 2}
    assert ticks(panel) == "x.x" and current(panel) == 0
    assert win.contrast.channel_label.text() == "Channel: 750"
    win.set_position(c=2)                                 # ... and it stays drawn when B&C moves on
    assert settle(win) and d.shown_channels() == [0, 2] and ticks(panel) == "x.x" and current(panel) == 2


def test_a_click_in_the_tool_turns_color_or_grayscale_into_composite(win):
    """Stack to Hyperstack, presets and stackctl still set Color or Grayscale: the tool shows the
    channel drawn ticked, and a click there first makes the same image in Composite."""
    assert win.open_path(DAX1)
    panel, d = win.channels, win.doc
    win.set_display(mode="Color")
    win.set_position(c=1)                                 # Color 647
    assert settle(win) and ticks(panel) == ".x." and current(panel) == 1
    assert win.canvas.image.format().name.endswith("Indexed8")
    click(panel.boxes[2])                                 # tick 488: Composite 647 + 488
    assert settle(win) and (d.mode, d.c, d.shown_channels(), ticks(panel)) == (hs.COMPOSITE, 1, [1, 2], ".xx")
    assert win.canvas.image.format().name.endswith("RGB888") and set(win.planes) == {1, 2}
    win.set_display(mode="Color")                         # Color 647 again
    dclick_name(panel, 0)                                 # 750 alone
    assert settle(win) and (d.mode, d.c, d.shown_channels(), ticks(panel)) == (hs.COMPOSITE, 0, [0], "x..")
    win.set_display(mode="Grayscale")
    assert settle(win) and win.contrast.plot.color.getRgb()[:3] == (128,) * 3     # gray, as in ImageJ's B&C
    assert win.canvas.image.colorTable()[255] == 0xFFFFFFFF and ticks(panel) == "x.."
    assert swatches(panel) == [(128,) * 3, hs.GREEN, hs.BLUE]                    # the tool says so too
    assert "Grayscale" in panel.rows[0].toolTip() and "Grayscale" not in panel.rows[1].toolTip()
    click(panel.boxes[0])                                 # its own box: it stays, now in its colour
    assert settle(win) and (d.mode, d.shown_channels(), ticks(panel)) == (hs.COMPOSITE, [0], "x..")
    assert win.contrast.plot.color.getRgb()[:3] == hs.RED
    assert swatches(panel) == [hs.RED, hs.GREEN, hs.BLUE] and "Grayscale" not in panel.rows[0].toolTip()
    row = colours(win.canvas.image)
    assert all(g == 0 == b for _, g, b in row) and any(r for r, _, _ in row)     # red only
    win.set_display(mode="Grayscale")
    win.set_position(c=1)
    click_name(panel, 2)                                  # from Grayscale 647: 647 + 488, B&C on 488
    assert settle(win) and (d.mode, d.c, d.shown_channels(), current(panel)) == (hs.COMPOSITE, 2, [1, 2], 2)


@pytest.mark.async_view
def test_clicking_the_tool_leaves_the_arrow_keys_on_the_sliders(win):
    win.activateWindow()
    assert wait_until(lambda: QApplication.activeWindow() is win, 2)
    assert win.open_path(DAX1) and settle(win)
    win.dims.sliders["z"].setFocus()
    QApplication.processEvents()
    panel = win.channels
    click(panel.boxes[1])       # hide 647
    click_name(panel, 2)        # B&C on 488
    dclick_name(panel, 0)       # 750 alone
    assert settle(win) and win.doc.shown_channels() == [0]
    assert QApplication.focusWidget() is win.dims.sliders["z"]
    z = win.doc.z
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Right)
    win.flush()
    assert win.doc.z == z + 1


@pytest.mark.async_view
def test_b_and_c_is_on_a_channel_made_current_at_once_also_while_its_plane_loads(win, monkeypatch):
    """A click on the name of a channel whose plane is not read yet (on a share): B&C is on that
    channel at once, disabled until its plane comes, so that no slider or button acts on the
    channel current before (whose range stays)."""
    from stackview import ui_main
    real = ui_main.open_movie
    monkeypatch.setattr(ui_main, "open_movie",
                        lambda p, *a, **k: SlowMovie(real(p, *a, **k), latency=0.3, max_concurrent=2))
    assert win.open_path(DAX1) and settle(win, 30)
    panel, d, bc = win.channels, win.doc, win.contrast
    dclick_name(panel, 0)                                 # 750 alone
    win.dims.sliders["z"].setValue(5)                     # a z where only 750 is read
    win.flush()
    assert settle(win, 30) and (d.shown_channels(), bc.channel) == ([0], 0) and bc.auto_button.isEnabled()
    assert not win.cache.present(movie_key(d.movie), d.movie.n_frames)[d.file_frame(c=1, z=5)]
    ranges = [d.display_range(c) for c in range(3)]
    click_name(panel, 1)                                  # 647: ticked and current; its plane is read
    win.flush()
    assert win._view_req is not None and (d.c, ticks(panel), current(panel)) == (1, "xx.", 1)
    assert bc.channel == 1 and bc.channel_label.text() == "Channel: 647"
    controls = list(bc.sliders.values()) + [bc.auto_button, bc.reset_button, bc.set_button]
    assert not any(w.isEnabled() for w in controls) and bc.plot.labels() == ("", "")
    QTest.mouseClick(bc.auto_button, Qt.LeftButton)       # (disabled: nothing happens)
    s = bc.sliders["Maximum"]
    QTest.mouseClick(s, Qt.LeftButton, Qt.NoModifier, QPoint(s.width() // 4, s.height() // 2))
    assert settle(win, 30) and win.shown[1:4] == (1, 5, 0)
    assert bc.channel == 1 and all(w.isEnabled() for w in controls) and bc.plot.labels() != ("", "")
    assert [d.display_range(c) for c in range(3)] == ranges


def test_no_c_slider_while_the_channels_tool_offers_the_channels(win):
    """The tool's names replace the c slider: it is hidden (taking no room) while the tool is
    open, docked or floating, for 2 to 8 channels; closing the tool brings it back, and an
    image of more than 8 channels (the tool shows 8) has it too."""
    assert win.open_path(DAX1)
    dims, dock = win.dims, win.channels_dock
    QApplication.processEvents()
    assert list(dims.sliders) == ["c", "z"] and dims.sliders["z"].isVisible()
    assert not dims.sliders["c"].isVisible() and not dims.value_labels["c"].isVisible()
    assert win.position_label.text().startswith("c:1/3 z:31/60")          # c is still the position
    one_row, canvas = dims.height(), win.canvas.height()
    assert win.canvas.geometry().bottom() + 1 == dims.geometry().top()
    dock.close()                                          # the tool closed: the c slider is back
    assert dims.sliders["c"].isVisible() and wait_until(lambda: dims.height() > one_row, 2)
    assert win.canvas.height() < canvas
    win.set_display(channels=[0, 2])
    dims.sliders["c"].setFocus()
    dims.sliders["c"].setValue(1)                         # onto a channel not ticked: ticked
    win.flush()
    assert settle(win) and win.doc.c == 1 and win.doc.active == [True, True, True]
    win.set_display(channels=[0])                         # 750 alone: a drag to 488 ticks 647 on the way
    for v in (1, 2):
        dims.sliders["c"].setValue(v)
    win.flush()
    assert settle(win) and win.doc.c == 2 and win.doc.active == [True, True, True]
    win.channels_action.trigger()                         # Ctrl+Shift+Z: hidden again, no gap
    assert dock.isVisible() and not dims.sliders["c"].isVisible()
    assert wait_until(lambda: (dims.height(), win.canvas.height()) == (one_row, canvas), 2)
    assert win.focusWidget() is dims.sliders["z"]       # its keys go to z, not elsewhere
    click(win.channels.boxes[1])                          # and the tool unticks what the c slider ticked
    assert settle(win) and win.doc.active == [True, False, True] and ticks(win.channels) == "x.x"
    dock.toggleViewAction().trigger()                     # View > Channels: off, on
    assert dims.sliders["c"].isVisible()
    dock.toggleViewAction().trigger()
    assert not dims.sliders["c"].isVisible()
    dock.setFloating(True)                                # floating, it offers them too
    QApplication.processEvents()
    assert dock.isVisible() and not dims.sliders["c"].isVisible()
    dock.setFloating(False)
    win.convert(9, 20, 1, 0, hs.COMPOSITE)                # more than 8 channels: Color; the tool shows 8
    assert win.doc.mode == hs.COLOR and len(win.channels.rows) == 8 and dims.sliders["c"].isVisible()
    tip = win.channels.rows[4].toolTip()                  # a click picks the one channel shown
    assert tip.startswith("Click: show C5 (one channel at a time") and "Double-click" not in tip
    dclick_name(win.channels, 4)
    assert settle(win) and (win.doc.c, win.doc.shown_channels()) == (4, [4])
    dclick_name(win.channels, 4)                          # (not every channel: one at a time)
    assert settle(win) and (win.doc.mode, win.doc.shown_channels()) == (hs.COLOR, [4])
    win.set_display(mode="Grayscale")                     # in gray, which a click does not change
    tip = win.channels.rows[4].toolTip()
    assert "Grayscale" in tip and "in its colour" not in tip
    win.convert(3, 60, 1)
    assert not dims.sliders["c"].isVisible()
    win.hyperstack_to_stack()                             # a plain stack: its one slider
    assert list(dims.sliders) == ["frame"] and wait_until(lambda: dims.height() == one_row, 2)
    win.convert(1, 180, 1)                                # one channel: no c slider either
    assert list(dims.sliders) == ["z"]


def test_the_floating_tool_leaves_the_arrow_keys_on_the_sliders_too(win):
    win.activateWindow()
    assert wait_until(lambda: QApplication.activeWindow() is win, 2)
    assert win.open_path(DAX1) and settle(win)
    win.dims.sliders["z"].setFocus()
    win.channels_dock.setFloating(True)                      # (its title bar's float button)
    win.channels_dock.show()
    win.channels_dock.activateWindow()                       # Windows activates it when it is clicked
    assert wait_until(lambda: QApplication.activeWindow() is win.channels_dock, 2)
    click(win.channels.boxes[1])
    assert win.doc.shown_channels() == [0, 2] and settle(win)

    def right():
        z = win.doc.z
        QTest.keyClick(QApplication.focusWidget() or QApplication.activeWindow(), Qt.Key_Right)
        win.flush()
        return win.doc.z == z + 1
    assert right()                                           # the key went to the image ...
    assert wait_until(lambda: QApplication.activeWindow() is win, 2)
    assert QApplication.focusWidget() is win.dims.sliders["z"] and right()   # ... which has the keyboard again
    win.channels_dock.setFloating(False)


def test_the_tool_and_its_keys_with_the_keyboard_in_the_files_path_bar(win):
    """A movie path pasted in the Files path bar + Enter: the keyboard stays there. Ctrl+Shift+Z
    (the line edit's Redo) still shows the tool, and keys pressed in the floating tool still go
    to the image, never into the path bar."""
    win.activateWindow()
    assert wait_until(lambda: QApplication.activeWindow() is win, 2)
    bar = win.browser.path_edit
    QTest.mouseClick(bar, Qt.LeftButton)
    bar.setText(DAX1)
    QTest.keyClick(bar, Qt.Key_Return)
    assert settle(win) and win.doc is not None and QApplication.focusWidget() is bar
    win.channels_dock.hide()
    QTest.keyClick(bar, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert win.channels_dock.isVisible()
    text = bar.text()
    win.channels_dock.setFloating(True)
    win.channels_dock.activateWindow()
    assert wait_until(lambda: QApplication.activeWindow() is win.channels_dock, 2)
    assert win.focusWidget() is bar
    z = win.doc.z
    for key in (Qt.Key_Right, Qt.Key_Right, Qt.Key_X):
        QTest.keyClick(QApplication.focusWidget() or QApplication.activeWindow(), key)
        win.flush()
    assert win.doc.z == z + 2 and bar.text() == text
    assert QApplication.focusWidget() is win.dims.sliders["z"]
    win.channels_dock.setFloating(False)


# ---- what a single colour reads ------------------------------------------------------------------
@pytest.mark.async_view
def test_a_single_colour_view_reads_only_its_channel_and_prefetches_it_first(win, monkeypatch):
    m = fake(3, 10)
    open_fake(win, monkeypatch, m)
    assert settle(win) and wait_until(lambda: not win.loader.busy())
    win.set_display(mode="Color")
    win.dims.sliders["c"].setValue(1)
    win.flush()
    asked, plans = [], []
    real_request, real_prefetch = win.loader.request, win.loader.prefetch
    monkeypatch.setattr(win.loader, "request", lambda mv, frames, *a, **k: (
        asked.append((list(frames), k.get("stats"))), real_request(mv, frames, *a, **k))[1])
    monkeypatch.setattr(win.loader, "prefetch", lambda mv, frames=(): (plans.append(frames), real_prefetch(mv, frames)))
    win.cache.drop(movie_key(m))                           # nothing read yet
    win.doc.forget()
    win.dims.sliders["z"].setValue(7)
    win.flush()
    assert asked[0][0] == [win.doc.file_frame(c=1, z=7)] == [22]   # the view: just the channel drawn
    plan = plans[-1]().tolist()
    assert [f % 3 for f in plan[:10]] == [1] * 10 and [f // 3 for f in plan[:3]] == [7, 8, 6]
    assert settle(win) and win.shown[1:4] == (1, 7, 0)


@pytest.mark.async_view
def test_the_open_time_auto_of_channels_not_drawn_never_delays_the_image(win, monkeypatch):
    from stackview import ui_main
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)        # (DAX2, the same FOV in the next round, is not
    #                                                        read ahead: its open reads its planes)
    real = ui_main.open_movie
    slow = []

    def open_(p, *a, **k):
        slow.append(SlowMovie(real(p, *a, **k), latency=0.3, max_concurrent=2))
        return slow[-1]
    assert win.open_path(DAX1) and settle(win)
    win.set_display(mode="Color")
    win.dims.sliders["c"].setValue(2)
    win.dims.sliders["z"].setValue(10)
    win.flush()
    assert settle(win)
    monkeypatch.setattr(ui_main, "open_movie", open_)
    requests = []
    real_request = win.loader.request
    monkeypatch.setattr(win.loader, "request", lambda mv, frames, cb, priority=0, **k: (
        requests.append((list(frames), priority)), real_request(mv, frames, cb, priority, **k))[1])
    assert win.open_path(DAX2)                             # same layout: Color, 488, z 11 kept
    d = win.doc
    assert (d.mode, d.c, d.z) == (hs.COLOR, 2, 10)
    view = [d.file_frame(c=2, z=10), d.file_frame(c=2, z=30)]
    assert requests[0] == (view, 0)                        # the plane drawn and its own Auto plane
    assert requests[1] == ([d.file_frame(c=0, z=30), d.file_frame(c=1, z=30)], OPEN)
    assert wait_until(lambda: win.shown is not None and win.shown[0] == movie_key(d.movie), 5)
    assert win._auto_req is not None and d.pending_ranges.keys() == {0, 1}   # drawn before the others' Auto
    assert d.display_range(2) == FIRST_CLICK[DAX2][2] and win.contrast.auto_button.isEnabled()
    assert settle(win) and wait_until(lambda: not d.pending_ranges, 5)
    assert [d.display_range(c) for c in range(3)] == FIRST_CLICK[DAX2]   # every channel's Auto
    first_other = min(s for f, s, _ in slow[0].log if f not in view)
    assert max(s for f, s, _ in slow[0].log if f in view) < first_other    # the view's reads went first


@pytest.mark.async_view
def test_a_single_colour_fills_about_three_times_sooner_on_a_slow_share(win, monkeypatch):
    m = SlowMovie(fake(3, 12, 16, 16), latency=0.04, max_concurrent=4)
    open_fake(win, monkeypatch, m)
    assert settle(win)
    win.set_display(mode="Color")
    win.dims.sliders["c"].setValue(1)
    win.flush()
    t0 = time.perf_counter()
    key, drawn = movie_key(m), [f for f in range(36) if f % 3 == 1]

    def cached(frames):
        return bool(win.cache.present(key, 36)[frames].all())
    assert wait_until(lambda: cached(drawn), 10)
    t_drawn = time.perf_counter() - t0
    assert wait_until(lambda: cached(list(range(36))), 10)
    t_all = time.perf_counter() - t0
    print(f"\nMEASURED one colour cached in {t_drawn:.2f} s, every colour in {t_all:.2f} s")
    assert t_drawn < 0.6 * t_all
    after = [f for f, start, _ in sorted(m.log, key=lambda r: r[1]) if start > t0]   # read since
    k = sum(f in drawn for f in after)
    # the channel drawn first, then the others (but reads begun just before t0 by the previous
    # plan, at most one per prefetch slot, may log their start a moment later)
    assert k and len([f for f in after[:k] if f not in drawn]) <= 3


# ---- the display kept for the next movie -------------------------------------------------------
def test_the_next_movie_keeps_the_mode_and_channels_drawn(win, tmp_path):
    assert win.open_path(DAX1)
    win.set_display(mode="Color")
    win.dims.sliders["c"].setValue(1)
    win.dims.sliders["z"].setValue(7)
    win.flush()
    win.canvas._zoom_about(win.canvas.rect().center().toPointF(), 2.0)
    zoom = win.canvas.zoom
    assert win.open_path(DAX2)                            # same layout: everything kept
    d = win.doc
    assert (d.mode, d.c, d.z, d.shown_channels()) == (hs.COLOR, 1, 7, [1]) and win.canvas.zoom == zoom
    assert ticks(win.channels) == ".x." and current(win.channels) == 1 and set(win.planes) == {1}
    assert [d.display_range(c) for c in range(3)] == FIRST_CLICK[DAX2]
    win._open_from_browser(ZARR1)                          # another layout, 3 channels: mode and channel
    d = win.doc
    assert (d.mode, d.c, d.z, d.shown_channels()) == (hs.COLOR, 1, 20, [1]) and win.canvas.fitting
    assert [d.display_range(c) for c in range(3)] == FIRST_CLICK[ZARR1]
    win.set_display(mode="Composite", channels=[0, 2])
    assert (d.c, d.shown_channels()) == (0, [0, 2])
    assert win.open_path(DAX1)
    assert (win.doc.mode, win.doc.c, win.doc.shown_channels()) == (hs.COMPOSITE, 0, [0, 2])
    one = write_dax(str(tmp_path / "one"), np.stack([open_movie(DAX1).frame(i) for i in range(0, 180, 3)]))
    assert win.open_path(one) and win.doc.nc == 1          # another channel count: as it opens
    assert win.open_path(DAX2)
    assert (win.doc.mode, win.doc.shown_channels()) == (hs.COMPOSITE, [0, 1, 2])
    assert "mode" not in open(os.path.join(os.environ["STACKVIEW_CONFIG_DIR"], "settings.json")).read()
    other = MainWindow(Settings())                         # a new session starts as Composite
    try:
        assert other.open_path(DAX1) and other.doc.shown_channels() == [0, 1, 2]
    finally:
        other.close()


def test_the_display_is_kept_through_a_pixel_guess(win, tmp_path):
    import shutil
    b = str(tmp_path / "B.dax")
    shutil.copyfile(DAX2, b)
    shutil.copyfile(DAX2[:-4] + ".inf", b[:-4] + ".inf")   # no HAL settings: guessed
    assert win.open_path(DAX1)
    win.set_display(mode="Grayscale")
    win.dims.sliders["c"].setValue(2)
    win.flush()
    assert win.open_path(b)
    d = win.doc
    assert win.layout_label.text().startswith("Guessed from pixel values: 3 channels")
    assert (d.mode, d.c, d.shown_channels()) == (hs.GRAYSCALE, 2, [2])
    assert ticks(win.channels) == "..x" and current(win.channels) == 2


def test_a_movie_dropped_or_from_the_command_line_keeps_it_too(win):
    from PySide6.QtCore import QPointF
    assert win.open_path(DAX1)
    win.set_display(channels=[1])
    win._open_dropped(DAX2, QPointF(5, 5))
    assert win.doc.movie.path == DAX2 and win.doc.shown_channels() == [1]


def test_hyperstack_to_stack_and_back_shows_the_state_in_the_tool(win):
    assert win.open_path(DAX1)
    win.set_display(mode="Color")
    win.hyperstack_to_stack()
    assert win.doc.mode == hs.GRAYSCALE and not any(r.isEnabled() for r in win.channels.rows)
    win.convert(3, 60, 1, 0, hs.COMPOSITE)
    assert ticks(win.channels) == "xxx" and all(r.isEnabled() for r in win.channels.rows)
    assert win.doc.shown_channels() == [0, 1, 2]


def test_the_dock_shows_the_mode_of_a_stack_to_hyperstack_in_color(win, gen):
    assert win.open_path(gen["le"])
    win.convert(2, 5, 1, 0, hs.COLOR)
    assert win.doc.mode == hs.COLOR
    assert [r.name.text() for r in win.channels.rows] == ["C1", "C2"]
    assert ticks(win.channels) == "x." and current(win.channels) == 0
    assert win.planes.keys() == {0}
    win._cursor_moved((1, 1))
    assert win.pixel_label.text() == f"x=1, y=1, value=c1:{int(win.doc.plane(c=0)[1, 1])}"
    assert plane_stats(win.doc.plane()).max == win.contrast.stats.max


def test_every_image_opens_with_only_the_750_channel_drawn(win, monkeypatch):
    from stackview import ui_main
    monkeypatch.setattr(ui_main, "DEFAULT_CHANNEL", "800, 750,647")    # the first name the image has
    assert win.open_path(DAX1)
    assert ticks(win.channels) == "x.." and win.doc.shown_channels() == [0]
    win.set_display(mode="Composite", channels=[0, 1, 2])
    assert win.open_path(DAX2)                            # the next image too, whatever was drawn
    assert ticks(win.channels) == "x.." and win.doc.shown_channels() == [0]
