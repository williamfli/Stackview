"""Next/Previous Round: the same FOV (the same file name) in the next or previous round of the
experiment, as the Files dock lists its rounds (Ctrl+Shift+. and Ctrl+Shift+, in either form
Qt reports them, the File menu, stackctl next --round / prev --round): rounds without it are
skipped with a note, the display is kept as by Next Movie, the Files dock's selection follows.
On the simulated NAS a round not listed is not waited for (the file is looked up: one quick
request), one listed in this session needs no request at all, and the same FOV in the next
and previous rounds is read ahead, so that the next round shows at once."""
import os
import shutil
import time

import pytest
from PySide6.QtCore import Qt, qInstallMessageHandler
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import data, settle, wait_until
from slow_movie import NAS_SHARE, Link, SlowMovie, SlowShare
from stackview import browse, jobs, remote, ui_browser, ui_main
from stackview import hyperstack as hs
from stackview.frame_cache import movie_key
from stackview.loader import AHEAD
from stackview.presets import Settings
from stackview.ui_main import MainWindow

DAX1 = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007")
PROJECT = "20261022_RPE1_hrct_full_3nM"
CS = Qt.ControlModifier | Qt.ShiftModifier
NEXT_FORMS = [(Qt.Key_Period, CS), (Qt.Key_Greater, CS), (Qt.Key_Greater, Qt.ControlModifier)]
PREV_FORMS = [(Qt.Key_Comma, CS), (Qt.Key_Less, CS), (Qt.Key_Less, Qt.ControlModifier)]


def pause(seconds):
    wait_until(lambda: False, seconds)


def experiment(project, rounds, pad=0):
    """project\\Experiments\\<round>\\Conv_zscan_NNN.dax (.inf, .xml) for {round: [FOV numbers]}:
    hard links of DAX1 (c 3, z 60); pad: that many other files in each round (a cold listing
    on the simulated NAS costs them: 1500 ~ 0.7 s)."""
    exp = project / "Experiments"
    src = project / "_src"
    src.mkdir(parents=True, exist_ok=True)
    for ext in (".dax", ".inf", ".xml"):
        if not (src / ("m" + ext)).exists():
            shutil.copyfile(DAX1 + ext, src / ("m" + ext))
    for name, fovs in rounds.items():
        (exp / name).mkdir(parents=True, exist_ok=True)
        for k in fovs:
            add_fov(exp / name, k, src)
        for k in range(pad):
            (exp / name / f"pad_{k:04d}.off").write_bytes(b"")
    return exp


def add_fov(folder, k, src=None):
    """FOV k (Conv_zscan_00k.dax and its .inf, .xml) in folder, as HAL records it."""
    src = src or folder.parent.parent / "_src"
    base = folder / f"Conv_zscan_{k:03d}"
    for ext in (".dax", ".inf", ".xml"):
        os.link(src / ("m" + ext), str(base) + ext)
    return str(base) + ".dax"


def fov(exp, rnd, k):
    return str(exp / rnd / f"Conv_zscan_{k:03d}.dax")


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
    w.resize(1100, 700)
    w.show()
    yield w
    w.close()


def current(w):
    return w.browser.tree.currentIndex().data(ui_browser.PATH_ROLE)


def expanded(w, folder):
    return w.browser.tree.isExpanded(w.browser.model.find(str(folder)))


def opened(w, path, timeout=3.0):
    return wait_until(lambda: w.doc is not None and w.doc.movie.path == path and settle(w), timeout)


# ---- the keys and the menu ---------------------------------------------------------------------
def test_next_and_previous_round_open_the_same_fov_keeping_the_display_and_skip_rounds_without_it(win, tmp_path):
    """Ctrl+Shift+. opens the same FOV in the next round (natural order: H3U4 before H10U11),
    with the display of the movie shown (as Next Movie: mode, channels drawn, c, z); a round
    without that FOV is skipped and the status bar says which; at the last round it says so
    and nothing opens. The Files dock selects the movie opened, its round expanded and the
    round left collapsed. Previous Round (Ctrl+Shift+, and the File menu) goes back."""
    exp = experiment(tmp_path / PROJECT, {"H0U1": [0, 1, 2], "H1U2": [0, 1, 2], "H2U3": [0, 2],
                                          "H3U4": [1, 2], "H10U11": [1]})
    assert win.open_path(fov(exp, "H0U1", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 1))
    win.set_display(mode=hs.COLOR)
    win.set_position(c=2, z=10)
    assert settle(win)
    win.canvas.setFocus()
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Next Round
    assert opened(win, fov(exp, "H1U2", 1))
    d = win.doc
    assert (d.mode, d.c, d.z, d.shown_channels()) == (hs.COLOR, 2, 10, [2])  # the display kept
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and expanded(win, exp / "H1U2"), 2)
    assert not expanded(win, exp / "H0U1") and win.notes() == []
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # H2U3 has no FOV 1
    assert opened(win, fov(exp, "H3U4", 1))
    assert win.notes() == ["Conv_zscan_001.dax is not in H2U3: skipped."]
    assert wait_until(lambda: current(win) == fov(exp, "H3U4", 1), 2) and (win.doc.c, win.doc.z) == (2, 10)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)
    assert opened(win, fov(exp, "H10U11", 1)) and win.notes() == []
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # the last round
    assert wait_until(lambda: win.notes(), 2)
    pause(0.4)
    assert win.notes() == ["Conv_zscan_001.dax: H10U11 is the last round of its experiment"]
    assert win.doc.movie.path == fov(exp, "H10U11", 1) and win.opens[-1] == fov(exp, "H10U11", 1)
    QTest.keyClick(win.canvas, Qt.Key_Comma, CS)                        # Previous Round
    assert opened(win, fov(exp, "H3U4", 1))
    action = next(a for a in win.menuBar().actions()[0].menu().actions() if a.text() == "Previous Ro&und")
    assert action.shortcut().toString() == "Ctrl+Shift+,"
    action.trigger()                                                    # (the File menu)
    assert opened(win, fov(exp, "H1U2", 1)) and win.notes() == ["Conv_zscan_001.dax is not in H2U3: skipped."]
    action.trigger()
    assert opened(win, fov(exp, "H0U1", 1))
    action.trigger()
    assert wait_until(lambda: win.notes() == ["Conv_zscan_001.dax: H0U1 is the first round of its experiment"], 2)
    assert win.doc.movie.path == fov(exp, "H0U1", 1) and win.errors == []
    assert current(win) == fov(exp, "H0U1", 1) and not expanded(win, exp / "H1U2")


def test_a_press_of_the_round_keys_matches_one_shortcut_only(win):
    """Windows offers a key pressed with Shift to the shortcuts in two forms (Qt's
    QWindowsKeyMapper::possibleKeyCombinations): the key with every modifier held, and the
    shifted character with the modifiers left; so Ctrl+Shift+. comes as Ctrl+Shift+. and as
    Ctrl+> (US keyboard). A press matching two sequences, even of one action, is ambiguous to
    Qt, which then triggers nothing ("Ambiguous shortcut overload"). So each round action has
    one sequence, and no press of the window's step keys matches more than one."""
    actions = [a for a in win.findChildren(QAction) if a.shortcuts()]
    for text, seq in (("Next Roun&d", "Ctrl+Shift+."), ("Previous Ro&und", "Ctrl+Shift+,")):
        assert [s.toString() for s in next(a for a in actions if a.text() == text).shortcuts()] == [seq]
    for offered in (["Ctrl+Shift+.", "Ctrl+>"], ["Ctrl+Shift+,", "Ctrl+<"], ["Ctrl+."], ["Ctrl+,"]):
        hits = [(a.text(), s.toString()) for a in actions for s in a.shortcuts()
                if any(s == QKeySequence(o) for o in offered)]
        assert len(hits) == 1, (offered, hits)


@pytest.mark.parametrize("form", range(3))
def test_both_forms_of_the_keys_step_rounds_and_ctrl_dot_still_steps_movies(win, tmp_path, form):
    """Ctrl+Shift+. may come as Ctrl+Shift+Period or as Ctrl+> (with or without Shift: Windows
    with a US keyboard reports the shifted key); Ctrl+Shift+, as Ctrl+<. Real key events of
    each form step rounds, from the image, the Files dock (docked or floating) or its path
    bar, Qt warning of no ambiguous shortcut; Ctrl+. still steps movies in the folder."""
    exp = experiment(tmp_path / PROJECT, {"H1U2": [0, 1], "H2U3": [0, 1], "H3U4": [0, 1]})
    assert win.open_path(fov(exp, "H2U3", 0))
    assert wait_until(lambda: current(win) == fov(exp, "H2U3", 0))
    messages = []
    previous = qInstallMessageHandler(lambda mode, context, text: messages.append(text))
    try:
        for target in (win.canvas, win.browser.tree, win.browser.path_edit):
            target.setFocus()
            start = win.doc.movie.path
            QTest.keyPress(target, *NEXT_FORMS[form])
            QTest.keyRelease(target, *NEXT_FORMS[form])
            assert opened(win, start.replace("H2U3", "H3U4")), (target, win.doc.movie.path)
            QTest.keyPress(target, *PREV_FORMS[form])
            QTest.keyRelease(target, *PREV_FORMS[form])
            assert opened(win, start)
        if form:                                                        # (Ctrl+>: no shortcut takes it)
            win.files_dock.setFloating(True)                            # a window of its own
            win.browser.tree.setFocus()
            QTest.keyPress(win.browser.tree, *NEXT_FORMS[form])
            QTest.keyRelease(win.browser.tree, *NEXT_FORMS[form])
            assert opened(win, fov(exp, "H3U4", 0)), win.doc.movie.path
            QTest.keyPress(win.browser.tree, *PREV_FORMS[form])
            QTest.keyRelease(win.browser.tree, *PREV_FORMS[form])
            assert opened(win, fov(exp, "H2U3", 0))
            win.files_dock.setFloating(False)
            win.activateWindow()                                        # (the window active again)
            assert wait_until(lambda: QApplication.activeWindow() is win, 2)
        QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)   # Next Movie: in the folder
        assert opened(win, fov(exp, "H2U3", 1))
    finally:
        qInstallMessageHandler(previous)
    assert not [m for m in messages if "mbiguous" in m], messages


def test_quick_presses_go_round_after_round_and_a_held_key_opens_where_it_is_released(win, tmp_path):
    """As Ctrl+.: presses in quick succession open only the round reached last (the rounds in
    between are not opened); a key held down opens nothing until it is released."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 4] for i in range(6)})
    assert win.open_path(fov(exp, "H0U1", 4))
    win.canvas.setFocus()
    for _ in range(3):
        QTest.keyClick(win.canvas, Qt.Key_Period, CS)
        pause(0.05)
    assert wait_until(lambda: len(win.opens) == 2, 2)
    pause(0.4)
    assert win.opens == [fov(exp, "H0U1", 4), fov(exp, "H3U4", 4)] and win.doc.movie.path == fov(exp, "H3U4", 4)
    assert wait_until(lambda: current(win) == fov(exp, "H3U4", 4), 2)
    m = win.browser.model
    for r in ("H4U5", "H5U6"):                                         # (listed: the selection moves at once)
        win.browser.tree.expand(m.find(str(exp / r)))
        assert wait_until(lambda: m.rowCount(m.find(str(exp / r))) == 2, 2)
    win.browser.tree.collapse(m.find(str(exp / "H5U6")))
    win.canvas.setFocus()
    QTest.keyPress(win.canvas, Qt.Key_Greater, CS)                     # held: the repeats ...
    pause(0.5)
    for _ in range(2):
        QTest.keyPress(win.canvas, Qt.Key_Greater, CS)
        pause(0.033)
    pause(0.3)
    assert len(win.opens) == 2 and current(win) == fov(exp, "H5U6", 4)    # ... select, open nothing
    assert expanded(win, exp / "H5U6") and not expanded(win, exp / "H4U5")   # (the round left collapsed)
    QTest.keyRelease(win.canvas, Qt.Key_Period, CS)                    # (released after Shift: '.')
    assert wait_until(lambda: len(win.opens) == 3, 1.0)
    pause(0.3)
    assert win.opens[-1] == fov(exp, "H5U6", 4) and len(win.opens) == 3
    win.browser.tree.setFocus()
    QTest.keyClick(win.browser.tree, Qt.Key_Comma, CS)                 # (H4U5 listed: selected at once)
    assert current(win) == fov(exp, "H4U5", 4)
    QTest.keyClick(win.browser.tree, Qt.Key_Up)                         # the user's move wins
    pause(0.6)
    assert win.opens[-1] == fov(exp, "H4U5", 0) and win.doc.movie.path == fov(exp, "H4U5", 0)
    assert fov(exp, "H4U5", 4) not in win.opens


def test_a_key_held_while_rounds_are_slow_to_look_up_opens_the_last_round_and_says_so(win, tmp_path, monkeypatch):
    """A key held repeats ~30 times a second, faster than rounds not listed are looked up when
    the share is busy (0.1 s each here): each repeat is made from the round found (never from
    one not confirmed yet), and repeats past the last round stay there: the release opens the
    last round, and the status bar says that it is the last."""
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)                   # (nothing read ahead: looked up)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 4] for i in range(6)})
    real = os.stat
    monkeypatch.setattr(win.browser.model._lister, "stat_file", lambda p: (time.sleep(0.1), real(p))[1])
    assert win.open_path(fov(exp, "H0U1", 4))
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 4))
    win.canvas.setFocus()
    for _ in range(8):                                                 # held: 8 repeats, 33 ms apart
        QTest.keyPress(win.canvas, Qt.Key_Greater, CS)
        pause(0.033)
    QTest.keyRelease(win.canvas, Qt.Key_Greater, CS)
    assert wait_until(lambda: len(win.opens) == 2, 3)
    assert opened(win, fov(exp, "H5U6", 4)), win.doc.movie.path
    pause(0.5)
    assert win.opens == [fov(exp, "H0U1", 4), fov(exp, "H5U6", 4)]
    assert win.notes() == ["Conv_zscan_004.dax: H5U6 is the last round of its experiment"]


def test_next_round_keeps_the_contrast_and_next_movie_sets_it_anew(win, tmp_path):
    """The display is kept by Next/Previous Round, the contrast too (ROUND_KEEPS_CONTRAST: the
    same FOV compared across rounds), for as many channels; Next Movie sets each channel's
    range anew (its open-time Auto), and a fixed 16-bit range (B&C Set) wins over both."""
    exp = experiment(tmp_path / PROJECT, {"H0U1": [0, 1], "H1U2": [0, 1]})
    assert win.open_path(fov(exp, "H0U1", 0))
    ranges = lambda: [(ch.lo, ch.hi) for ch in win.doc.channels]       # noqa: E731
    auto = ranges()
    win.doc.set_display_range(100, 200, 1)
    win.show_current()
    kept = ranges()
    assert kept != auto and kept[1] == (100, 200)
    win.canvas.setFocus()
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Next Round
    assert opened(win, fov(exp, "H1U2", 0)) and ranges() == kept
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # Next Movie (the same pixels)
    assert opened(win, fov(exp, "H1U2", 1)) and ranges() == auto
    win.unsigned16 = 12                                                 # (B&C Set: unsigned 12-bit range)
    QTest.keyClick(win.canvas, Qt.Key_Comma, CS)                        # Previous Round
    assert opened(win, fov(exp, "H0U1", 1)) and ranges() == [(0, 4095)] * 3


def test_a_movie_in_a_drive_root_has_no_rounds_and_next_round_says_so_at_once(win, tmp_path, monkeypatch):
    """A movie directly in a drive or share root (here: a folder made one) is in no round of an
    experiment: Next/Previous Round says so at once, in the status bar and to stackctl."""
    from stackview.ui_remote import RemoteServer
    top = tmp_path / "top"
    top.mkdir()
    path = add_fov(top, 3, experiment(tmp_path / PROJECT, {"H0U1": [0]}).parent / "_src")
    real = browse.parent_dir
    monkeypatch.setattr(browse, "parent_dir", lambda p: None if browse.path_key(p) == browse.path_key(str(top))
                        else real(p))
    assert win.open_path(path) and browse.path_key(win.browser.root) == browse.path_key(str(top))
    win.canvas.setFocus()
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)
    assert win.notes() == ["Conv_zscan_003.dax is not in a round of an experiment"]
    win.server = RemoteServer(win)
    t = time.monotonic()
    st = cli("prev", "--round", "--timeout", "10")
    assert st == {"ok": False, "error": "Conv_zscan_003.dax is not in a round of an experiment"}
    assert time.monotonic() - t < 5 and win.doc.movie.path == path and win.opens == [path]


def test_a_fov_and_a_round_recorded_since_they_were_listed_are_found(win, tmp_path):
    """A round being recorded: its listing (current a moment ago) does not show the FOV that
    HAL wrote since, and the file is looked for anyway, so it is not skipped. The rounds come
    from the listing of the experiment: one recorded since the last round shown is found once
    the experiment's folder is listed again, which reaching the last round does."""
    exp = experiment(tmp_path / PROJECT, {"H0U1": [0, 1], "H1U2": [0]})
    assert win.open_path(fov(exp, "H0U1", 1))
    m = win.browser.model
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 1))
    win.browser.tree.expand(m.find(str(exp / "H1U2")))
    assert wait_until(lambda: m.rowCount(m.find(str(exp / "H1U2"))) == 1)  # listed: FOV 0 only
    path = add_fov(exp / "H1U2", 1)                                    # recorded since
    win.browser.step_round(+1)
    assert opened(win, path) and win.notes() == []
    (exp / "H2U3").mkdir()                                             # a new round ...
    add_fov(exp / "H2U3", 1)
    win.browser.step_round(+1)                                         # ... not listed yet: the last round
    assert wait_until(lambda: win.notes() == ["Conv_zscan_001.dax: H1U2 is the last round of its experiment"], 2)
    assert wait_until(lambda: m.find(str(exp / "H2U3")).isValid(), 2)   # (the experiment listed again)
    win.browser.step_round(+1)
    assert opened(win, fov(exp, "H2U3", 1))


# ---- the simulated NAS: nothing waited for ----------------------------------------------------
def nas(win, monkeypatch, **frames):
    return SlowShare(**NAS_SHARE).install(win, frames=lambda m: SlowMovie(m, **(frames or {"latency": 0.01})),
                                          monkeypatch=monkeypatch)


def first_drawn(win, monkeypatch):
    drawn = []
    real = win.canvas.set_image
    monkeypatch.setattr(win.canvas, "set_image", lambda *a, **k: (
        drawn.append((win.doc.movie.path, time.monotonic())), real(*a, **k))[1])
    return drawn


@pytest.mark.async_open
def test_on_the_nas_a_round_not_listed_is_looked_up_by_name_and_one_listed_needs_no_request(win, tmp_path,
                                                                                           monkeypatch):
    """The next round is not listed (a cold listing: 0.7 s, holding the NAS up): Next Round
    does not wait for it, but looks the file up (one request, ~25 ms) and opens it; the round
    is listed after the image (as for any open by path). Back to a round listed in this
    session (current): no request at all before the movie is opened."""
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)                   # (nothing read ahead: looked up)
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)                  # (the rounds are not loaded meanwhile)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)                   # (nor listed ahead)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    share = nas(win, monkeypatch)
    padded(share, exp, 1500)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(fov(exp, "H1U2", 1))
    m = win.browser.model
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and settle(win), 10)
    assert not m.find(fov(exp, "H2U3", 1)).isValid()                   # H2U3: not listed
    pause(0.3)
    stats, listings = len(share.file_stats), len(share.listings)
    t = time.monotonic()
    win.browser.step_round(+1)
    assert wait_until(lambda: drawn[-1][0] == fov(exp, "H2U3", 1), 5)
    took = drawn[-1][1] - t
    looked = share.file_stats[stats:]
    assert [(os.path.basename(os.path.dirname(p)), c) for p, s, e, c in looked] == [("H2U3", True)]  # one request
    assert all(s > drawn[-1][1] for p, s, *_ in share.listings[listings:]), share.listings[listings:]  # none before
    assert took < ui_browser.QUICK_OPEN_MS / 1000 + 0.5, took          # (the pause, the lookup, the movie's reads)
    assert wait_until(lambda: current(win) == fov(exp, "H2U3", 1), 5)  # (its round listed after its image)
    assert settle(win)
    pause(0.3)
    stats, listings, opens = len(share.file_stats), len(share.listings), len(share.opens)
    win.browser.step_round(-1)                                         # H1U2: listed in this session
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", 1) and settle(win), 5)
    assert len(share.file_stats) == stats and len(share.listings) == listings     # no request but the open's
    assert len(share.opens) == opens + 1 and win.errors == []


@pytest.mark.async_open
def test_the_same_fov_in_the_rounds_beside_is_read_ahead_and_the_next_round_shows_at_once(win, tmp_path,
                                                                                        monkeypatch):
    """Once the movie shown is ready, the movies read ahead are, in this order: the next FOV,
    the same FOV in the next round, the previous FOV, the same FOV in the previous round (rounds
    without it passed); so Next Round (and Previous Round) shows its movie at once, its first
    planes in memory, without a request to look it up."""
    exp = experiment(tmp_path / PROJECT, {"H0U1": [0, 1, 2], "H1U2": [0, 1, 2], "H2U3": [0, 2],
                                          "H3U4": [0, 1, 2]})
    asked = []
    real = win.meta.ahead
    monkeypatch.setattr(win.meta, "ahead", lambda paths: (asked.append(list(paths)), real(paths))[1])
    share = nas(win, monkeypatch)
    win.open_path(fov(exp, "H1U2", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and settle(win), 10)
    assert wait_until(lambda: len(win._ahead) == 4 and all(r.done for _, r in win._ahead.values()), 10)
    assert asked[-1] == [fov(exp, "H1U2", 2), fov(exp, "H3U4", 1), fov(exp, "H1U2", 0),
                         fov(exp, "H0U1", 1)]
    stats, opens = len(share.file_stats), len(share.opens)
    t = time.monotonic()
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H3U4", 1), 3)
    assert win._view_req is None and win.shown[0] == movie_key(win.doc.movie)     # drawn at once
    assert time.monotonic() - t < ui_browser.QUICK_OPEN_MS / 1000 + 0.15
    assert fov(exp, "H3U4", 1) not in [p for p, *_ in share.opens[opens:]]     # its metadata at hand, and no lookup
    #                                                                     (H3U4's FOV 0 may be read ahead meanwhile)
    assert [p for p, *_ in share.file_stats[stats:]] == [fov(exp, "H2U3", 1)]   # (H2U3's listing does not
    #                                                                     show it: a round being recorded may)
    assert win.notes() == ["Conv_zscan_001.dax is not in H2U3: skipped."]
    assert wait_until(lambda: settle(win) and asked[-1] == [fov(exp, "H3U4", 2), fov(exp, "H3U4", 0),
                                                            fov(exp, "H1U2", 1)], 5)    # (no round after H3U4)


@pytest.mark.async_open
def test_stepping_through_z_after_next_round_leaves_the_share_to_the_planes_shown(win, tmp_path, monkeypatch):
    """One link for every movie (one NAS), streamed like a .dax: Next Round, then z stepped
    from the first image on. The movies read ahead (the FOVs and the rounds beside) never
    start a read while planes of a step are asked for or read, nor AHEAD_QUIET_S after
    (counted from the open too: the movie landed on may have all its first planes in memory),
    rather than taking the link from them: no step is slower for them. (A step whose planes
    are all in memory, the prefetch having read them, asks for nothing: a read ahead may start
    then, as the user waits for nothing.) A read counts from when the loader chose it, not when
    the share began it: the movie a press more that way is read eagerly (not held back by the
    open) until the first step takes that back (calm_ahead), so one chosen just before that
    step may begin a few ms after it."""
    from stackview import loader as loader_mod
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    link, made = Link(4), []
    share = SlowShare(**{**NAS_SHARE, "scale": 0.2}).install(
        win, frames=lambda m: made.append(SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.12, link=link))
        or made[-1], monkeypatch=monkeypatch)
    target = fov(exp, "H2U3", 1)
    asked = []                                                 # [queued, delivered] of the requests of planes
    real = win.loader.request                                  # of the movie landed on not in memory

    def request(movie, frames, callback, priority=loader_mod.VIEW, **k):
        frames, rec = list(frames), None
        if priority < AHEAD and getattr(movie, "path", None) == target and any(
                win.cache.get((movie_key(movie), f)) is None for f in frames):
            rec = [time.perf_counter(), None]
            asked.append(rec)

        def done(r):
            if rec is not None:
                rec[1] = time.perf_counter()
            return callback(r)
        return real(movie, frames, done, priority, **k)
    monkeypatch.setattr(win.loader, "request", request)
    held = []                                                  # (when an open held the reads ahead)
    hold = win.loader.hold_ahead
    monkeypatch.setattr(win.loader, "hold_ahead", lambda: (held.append(time.perf_counter()), hold())[1])
    calmed = []                                                # (when a step had made the reads ahead wait)
    calm = win.loader.calm_ahead
    monkeypatch.setattr(win.loader, "calm_ahead", lambda: (calm(), calmed.append(time.perf_counter()))[0])
    chosen = []                                                # (movie, frame, when the loader chose its read)
    pick = win.loader._next_job                                # of the movies other than the one landed on

    def next_job():                                            # (under the loader's lock)
        job, wake = pick()
        if job is not None and job[0] == "read" and getattr(job[1], "path", None) != target:
            chosen.append((job[1].path, job[3], time.perf_counter()))
        return job, wake
    monkeypatch.setattr(win.loader, "_next_job", next_job)
    win.open_path(fov(exp, "H1U2", 1))
    assert wait_until(lambda: settle(win) and len(win._ahead) == 4 and all(r.done for _, r in win._ahead.values()),
                      20)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == target and win._view_req is None, 3)
    t_land = held[-1]
    steps = []
    calmed.clear()
    for z in range(29, 21, -1):
        t = time.perf_counter()
        win.dims.sliders["z"].setValue(z)
        win.flush()
        assert wait_until(lambda: win.shown[2] == z and win._view_req is None, 10)
        steps.append(time.perf_counter() - t)
    t_end = time.perf_counter()
    quiet = loader_mod.AHEAD_QUIET_S - 0.03
    t_walk = calmed[0]                                         # (the first step taken: the reads ahead wait)
    others = [(p, f, at) for p, f, at in chosen if t_walk < at < t_end]
    late = [o for o in others if o[2] < t_land + quiet
            or any(a <= o[2] <= (d or t_end) + quiet for a, d in asked)]
    assert late == [], (late, asked)                           # nothing read ahead then ...
    assert asked and sum(steps) / len(steps) < 2 * 3 * 0.12, steps     # ... (3 planes a step, the prefetch beside)
    assert share.opens and len(made) > 2                        # (the movies read ahead were read: after the steps)


def padded(share, exp, pad):
    """The rounds of `exp` list (on the simulated share) their files and `pad` others, as a
    round of the NAS does (its cold listing then costs them: 500 ~ 0.46 s), without writing them."""
    for r in os.listdir(exp):
        share.add_folder(str(exp / r), [n + ("\\" if (exp / r / n).is_dir() else "") for n in os.listdir(exp / r)]
                         + [f"pad_{k:04d}.power" for k in range(pad)])


def drawn_after(drawn, path, t):
    return next((s for p, s in drawn if p == path and s > t), None)


@pytest.mark.async_open
def test_next_round_pressed_every_second_through_rounds_not_listed_never_meets_their_listing(win, tmp_path,
                                                                                         monkeypatch):
    """The user compares one FOV across the rounds of an experiment, a press about every second,
    through rounds not listed yet (their experiment's load waits for the presses to stop). The
    round reached is left to that load, not listed for the reveal of its movie (a cold listing
    right after its image would hold up the next press): every press shows its movie (read
    ahead) as quickly as the first; the selection follows once the load lists its round."""
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 5.0)                    # (the load waits for the presses to stop)
    n = 7
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(n)})
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.03, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 500)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(fov(exp, "H0U1", 1))
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc and win._ahead
                      and all(r.done for _, r in win._ahead.values()), 20)     # (H1U2's FOV read ahead)
    lats, t0 = [], time.monotonic()
    for i in range(1, n):
        t = time.monotonic()
        win.browser.step_round(+1)
        target = fov(exp, f"H{i}U{i + 1}", 1)
        assert wait_until(lambda: drawn_after(drawn, target, t), 5), win.doc.movie.path
        lats.append(round(drawn_after(drawn, target, t) - t, 3))
        pause(max(0.0, 1.0 - (time.monotonic() - t)))
    rounds = [(os.path.basename(p), round(s - t0, 2)) for p, s, e, c in share.listings
              if c and e > t0 and os.path.basename(p).startswith("H")]
    assert rounds == [], rounds                                         # no round listed meanwhile
    assert max(lats) < ui_browser.QUICK_OPEN_MS / 1000 + 0.2, lats
    last = fov(exp, f"H{n - 1}U{n}", 1)
    assert wait_until(lambda: current(win) == last, 10)                  # (listed by the load: selected)
    assert [os.path.basename(p) for p, s, e, c in share.listings if c and e > t0][:1] == [f"H{n - 1}U{n}"]


@pytest.mark.async_open
def test_steps_through_z_right_after_next_round_are_as_quick_into_a_round_not_listed_as_into_one_listed(
        win, tmp_path, monkeypatch):
    """z stepped at once after Next Round: into a round listed by the user before, and into
    one not listed. The second round's listing is left to its experiment's load (which waits
    for the steps to stop), not made for the reveal of its movie after its image: so its first
    step is not slower (a cold listing then would hold every read up)."""
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 5.0)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.12, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 500)
    win.open_path(fov(exp, "H0U1", 1))
    m = win.browser.model

    def ready():
        return (win.doc is not None and win._ready_doc is win.doc and win._view_req is None and win._ahead
                and all(r.done for _, r in win._ahead.values()))
    assert wait_until(ready, 20)
    win.browser.tree.expand(m.find(str(exp / "H1U2")))                  # listed by the user
    assert wait_until(lambda: m.rowCount(m.find(str(exp / "H1U2"))) == 3, 5)
    walks = {}
    for listed, rnd in ((True, "H1U2"), (False, "H2U3")):
        assert wait_until(ready, 20)
        pause(0.5)
        win.browser.step_round(+1)                                       # then z at once, from its image
        assert wait_until(lambda: win.doc.movie.path == fov(exp, rnd, 1) and win._ready_doc is win.doc
                          and win._view_req is None, 10)
        t_walk, steps = time.monotonic(), []
        z0 = win.doc.z                                                   # (kept from the movie before)
        way = -1 if z0 >= win.doc.nz // 2 else 1
        for k in range(1, 7):
            z = z0 + 3 * k * way                                         # (planes not prefetched yet)
            t = time.perf_counter()
            win.dims.sliders["z"].setValue(z)
            win.flush()
            assert wait_until(lambda: win.shown[2] == z and win._view_req is None, 10)
            steps.append(round(time.perf_counter() - t, 3))
        walks[listed] = steps
        cold = [os.path.basename(p) for p, s, e, c in share.listings if c and e > t_walk]
        assert cold == [], (listed, cold)                                # no listing meanwhile
    assert sum(walks[False][:3]) <= sum(walks[True][:3]) + 0.25, walks   # (a cold listing: 0.46 s; the first
    assert max(walks[False]) < 2 * max(walks[True]) + 0.1, walks         # steps, not the first alone: it varies)


@pytest.mark.async_open
@pytest.mark.parametrize("gap", [0.35, 0.6])
def test_a_press_while_a_round_step_opens_its_movie_goes_on_from_that_movie(win, tmp_path, monkeypatch, gap):
    """Next Round into a round not listed: the dock cannot select its movie before it opens
    (its metadata: 0.6 s here) and its round is listed. A second Next Round meanwhile goes on
    from that movie (two rounds on), and Next Movie (Ctrl+.) from it opens the next FOV of
    its round, not of the round left."""
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)                   # (rounds not loaded meanwhile)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)                    # (nor listed ahead)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    SlowShare(**{**NAS_SHARE, "movie": (0.6, 0.6)}).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01), monkeypatch=monkeypatch)
    win.open_path(fov(exp, "H0U1", 1))
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc, 10)
    pause(0.5)
    win.canvas.setFocus()
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Next Round: H1U2, opening
    pause(gap)
    assert win.opening_name == "Conv_zscan_001.dax" and win.doc.movie.path == fov(exp, "H0U1", 1)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # again meanwhile: H2U3
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 1) and settle(win), 5), win.doc.movie.path
    pause(1.0)
    assert win.doc.movie.path == fov(exp, "H2U3", 1) and win.notes() == []
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Next Round: H3U4, opening
    pause(gap)
    assert win.opening_name == "Conv_zscan_001.dax" and win.doc.movie.path == fov(exp, "H2U3", 1)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # Next Movie meanwhile
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H3U4", 2) and settle(win), 5), win.doc.movie.path
    pause(1.0)
    assert win.doc.movie.path == fov(exp, "H3U4", 2) and win.errors == []


@pytest.mark.parametrize("gap", [0.06, 0.15])
@pytest.mark.parametrize("where", ["local", "nas"])
def test_next_movie_pressed_in_the_pause_after_next_round_goes_on_from_the_round_reached(win, tmp_path, monkeypatch,
                                                                                         where, gap):
    """Ctrl+Shift+. then Ctrl+. within the pause after the key (before the round's movie
    opens), into a round the dock does not list (a local disk: not expanded; the NAS: not
    listed): the next FOV of the round reached opens, not that of the round left, and no
    press is lost."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2, 3] for i in range(4)})
    if where == "nas":
        monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)              # (no load: the round stays not listed)
        monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
        padded(nas(win, monkeypatch), exp, 1500)
    win.open_path(fov(exp, "H1U2", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H2U3", 1)).isValid()
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Next Round
    pause(gap)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # Next Movie, in the pause
    assert opened(win, fov(exp, "H2U3", 2), 5), win.opens[n:]
    pause(0.5)
    assert win.opens[n:] == [fov(exp, "H2U3", 2)] and win.errors == []


@pytest.mark.async_open
@pytest.mark.parametrize("gap", [0.06, 0.2])
def test_next_round_pressed_while_next_movie_looks_its_fov_up_goes_on_from_that_fov(win, tmp_path, monkeypatch, gap):
    """Ctrl+. from a movie whose round the dock does not list goes by name (the next FOV's file
    looked up: slow when the NAS is busy); Ctrl+Shift+. meanwhile is made from the FOV it finds:
    that FOV in the next round."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2, 3] for i in range(4)})
    share = nas(win, monkeypatch)
    padded(share, exp, 1500)
    win.open_path(fov(exp, "H1U2", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and settle(win), 10)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 1) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H2U3", 1)).isValid()
    slow = share.stat_file
    monkeypatch.setattr(win.browser.model._lister, "stat_file", lambda p: (time.sleep(0.3), slow(p))[1])
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # by name: its lookup takes 0.3 s
    pause(gap)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Next Round meanwhile
    assert opened(win, fov(exp, "H3U4", 2), 5), win.opens[n:]
    pause(0.5)
    assert win.opens[n:] == [fov(exp, "H3U4", 2)] and win.errors == []


def by_name_gap(win, tmp_path, monkeypatch):
    """H0U1 and H1U2 hold FOVs 0-4, H2U3 FOVs 0, 1, 2, 4 (no 3); the dock lists H2U3, not H1U2;
    the movie shown: H1U2's FOV 2 (by Next Round)."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)                   # (no load: H1U2 stays not listed)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    exp = experiment(tmp_path / PROJECT, {"H0U1": [0, 1, 2, 3, 4], "H1U2": [0, 1, 2, 3, 4],
                                          "H2U3": [0, 1, 2, 4]})
    padded(nas(win, monkeypatch), exp, 1500)
    win.open_path(fov(exp, "H0U1", 2))
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 2) and settle(win), 10)
    m = win.browser.model
    win.browser.tree.expand(m.find(str(exp / "H2U3")))
    assert wait_until(lambda: m.rowCount(m.find(str(exp / "H2U3"))) == 4, 5)
    return exp


@pytest.mark.async_open
@pytest.mark.parametrize("ahead", [0, 6])
def test_next_movie_by_name_never_skips_a_fov_the_round_beside_lacks(win, tmp_path, monkeypatch, ahead):
    """Ctrl+. from a movie whose round the dock does not list goes by name: the next number
    first (FOV 3 after FOV 2), not the movie after it in a round beside that lacks FOV 3 (which
    would skip it, silently); read ahead or looked up alike."""
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", ahead)
    exp = by_name_gap(win, tmp_path, monkeypatch)
    assert win.browser.by_name(fov(exp, "H1U2", 2)) == (fov(exp, "H1U2", 1), fov(exp, "H1U2", 3))
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", 2) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H1U2", 2)).isValid()
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    assert opened(win, fov(exp, "H1U2", 3), 5), win.opens[n:]
    assert win.opens[n:] == [fov(exp, "H1U2", 3)] and win.errors == []


# ---- stackctl ----------------------------------------------------------------------------------
@pytest.fixture
def served(win):
    from stackview.ui_remote import RemoteServer
    win.server = RemoteServer(win)
    assert win.server.serving
    return win


def cli(*argv):
    from test_remote import cli as run
    return run(*argv)


def test_stackctl_next_and_prev_round(served, tmp_path):
    """stackctl next --round / prev --round: the same FOV in the next / previous round, the
    reply shaped as next's (the status), the rounds skipped in its notes (the status bar's); at
    the last round an error saying so, after the experiment's folder is listed again (a round
    recorded since is found); a movie that cannot be opened is reported, and the next step goes
    on from it, as with next."""
    win = served
    exp = experiment(tmp_path / PROJECT, {"H1U2": [0, 3], "H2U3": [0], "H3U4": [3], "H4U5": [3]})
    os.remove(fov(exp, "H4U5", 3)[:-4] + ".inf")                       # a .dax without its .inf
    assert cli("open", fov(exp, "H1U2", 3), "--mode", "grayscale", "--z", 7)["ok"]
    st = cli("next", "--round")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H3U4", 3), st
    assert st["layout"]["mode"] == "Grayscale" and st["position"]["z"] == 7
    assert st["notes"] == ["Conv_zscan_003.dax is not in H2U3: skipped."]
    st = cli("next", "--round")
    assert not st["ok"] and "Conv_zscan_003.dax" in st["error"]
    assert st["error"].endswith("; Conv_zscan_003.dax of H3U4 is still shown; `next --round` again goes on from H4U5")
    (exp / "H5U6").mkdir()                                             # a round recorded since
    add_fov(exp / "H5U6", 3)
    st = cli("next", "--round")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H5U6", 3)
    st = cli("next", "--round")
    assert not st["ok"] and st["error"] == "Conv_zscan_003.dax: H5U6 is the last round of its experiment"
    assert st.keys() == {"ok", "error"}
    st = cli("prev", "--round")
    assert not st["ok"] and win.doc.movie.path == fov(exp, "H5U6", 3)   # (H4U5's cannot be opened)
    st = cli("prev", "--round")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H3U4", 3) and st["notes"] == []
    st = cli("prev", "--round")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H1U2", 3)
    st = cli("prev", "--round")
    assert st["error"] == "Conv_zscan_003.dax: H1U2 is the first round of its experiment"
    st = cli("next")                                                   # next: still in the folder
    assert not st["ok"] and st["error"] == "Conv_zscan_003.dax is the last image stack in its folder"
    help_text = remote.parser()._subparsers._group_actions[0].choices["next"].format_help()
    assert "--round" in help_text


@pytest.mark.async_open
def test_stackctl_next_by_name_never_skips_a_fov_the_round_beside_lacks(served, tmp_path, monkeypatch):
    """stackctl next from a movie whose round the dock does not list: as Ctrl+., the next
    number first, not the movie after it in a round beside that lacks it."""
    win = served
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    exp = by_name_gap(win, tmp_path, monkeypatch)
    st = cli("next", "--round")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H1U2", 2), st
    assert not win.browser.model.find(fov(exp, "H1U2", 2)).isValid()
    st = cli("next")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H1U2", 3), st


def test_stackctl_next_round_shows_the_experiment_when_the_files_dock_shows_another_folder(served, tmp_path):
    win = served
    exp = experiment(tmp_path / PROJECT, {"H1U2": [5], "H2U3": [5]})
    assert cli("open", fov(exp, "H1U2", 5))["ok"]
    win.browser.set_root(str(exp / "H1U2"))                           # the dock shows the round only
    st = cli("next", "--round")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H2U3", 5) and st["files_root"] == str(exp)
    st = cli("prev", "--round", "--no-raise")
    assert st["ok"] and st["movie"]["path"] == fov(exp, "H1U2", 5)
    win.close_document()
    assert cli("next", "--round") == {"ok": False, "error": "no image stack is open"}


# ---- review round 2 ---------------------------------------------------------------------------
@pytest.mark.async_open
@pytest.mark.parametrize("delay", [1.0, 2.0])
def test_next_movie_soon_after_an_open_by_path_into_a_round_not_listed_goes_by_name(win, tmp_path, monkeypatch,
                                                                                    delay):
    """A movie opened by its path (stackctl open, File > Open) in a round not listed, its
    experiment loading (the round left to the load, listed between the reads the user waits
    for): its next FOV is read ahead by name at once, and Ctrl+. 1 or 2 s after its image
    shows it as quickly as when the round is listed (the old dock: ~0.4 s and ~0.2 s, listing
    the round after the image), never listing the round cold for the user first (~1.4 s)."""
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.5)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": list(range(5)) for i in range(6)})
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.115, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 1500)                                            # (a cold round: 0.68 s)
    drawn = first_drawn(win, monkeypatch)
    target, nxt = fov(exp, "H2U3", 1), fov(exp, "H2U3", 2)
    t0 = time.monotonic()
    win.open_path(target)
    assert wait_until(lambda: drawn_after(drawn, target, t0), 10)
    pause(max(0.0, drawn_after(drawn, target, t0) + delay - time.monotonic()))
    win.canvas.setFocus()
    t = time.monotonic()
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # Ctrl+.
    assert wait_until(lambda: drawn_after(drawn, nxt, t), 10)
    took = drawn_after(drawn, nxt, t) - t
    for_user = [(os.path.basename(p), round(s - t, 3)) for p, s, e, c in share.listings
                if c and os.path.basename(p) == "H2U3" and t <= s < drawn_after(drawn, nxt, t)]
    assert took < ui_browser.QUICK_OPEN_MS / 1000 + 0.27, (took, for_user, share.listings)
    assert wait_until(lambda: current(win) == nxt, 10)                  # (selected once its round is listed)


@pytest.mark.async_open
def test_next_movie_after_next_round_into_a_round_not_listed_lists_nothing_for_it(win, tmp_path, monkeypatch):
    """Next Round into a round not listed (its experiment's load waits for the user to pause),
    then Ctrl+.: the next FOV of that round goes by name (read ahead, or one quick request to
    look its file up), its round is not listed for it (a cold listing: ~0.7 s)."""
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 5.0)                    # (the load waits for the presses to stop)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(5)})
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.03, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 1500)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(fov(exp, "H0U1", 1))
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc and win._ahead
                      and all(r.done for _, r in win._ahead.values()), 20)
    t0 = time.monotonic()
    win.browser.step_round(+1)
    assert wait_until(lambda: drawn_after(drawn, fov(exp, "H1U2", 1), t0), 5)
    for k, gap in ((2, 0.0), (1, 1.0)):                               # Ctrl+. at once, and after a second
        pause(gap)
        t = time.monotonic()
        win.browser.step_movie(+1 if k == 2 else -1)
        assert wait_until(lambda: drawn_after(drawn, fov(exp, "H1U2", k), t), 5), win.doc.movie.path
        assert drawn_after(drawn, fov(exp, "H1U2", k), t) - t < ui_browser.QUICK_OPEN_MS / 1000 + 0.3
    cold = [(os.path.basename(p), round(s - t0, 2)) for p, s, e, c in share.listings if c and s > t0]
    assert cold == [], cold                                            # (H1U2: never listed for them)
    assert win.errors == [] and win.notes() == []


@pytest.mark.parametrize("listed", [False, True])
def test_next_round_goes_on_past_a_fov_that_cannot_be_opened(win, tmp_path, listed):
    """Next Round to a FOV that cannot be opened (a .dax without its .inf, as an interrupted
    acquisition leaves it): the status bar says so and the movie shown stays; the next press
    goes on from that round to the one after it, whether the dock lists the round (it selects
    the movie that failed) or not (a local disk: nothing expanded it)."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    os.remove(fov(exp, "H1U2", 1)[:-4] + ".inf")
    assert win.open_path(fov(exp, "H0U1", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 1))
    m = win.browser.model
    if listed:
        win.browser.tree.expand(m.find(str(exp / "H1U2")))
        assert wait_until(lambda: m.find(fov(exp, "H1U2", 1)).isValid(), 3)
    else:
        assert not m.find(fov(exp, "H1U2", 1)).isValid()
    win.browser.step_round(+1)
    assert wait_until(lambda: win.opens and win.opens[-1] == fov(exp, "H1U2", 1) and win._opening is None, 3)
    assert wait_until(lambda: win.notes(), 2) and "Conv_zscan_001.dax" in win.notes()[0]
    assert win.doc.movie.path == fov(exp, "H0U1", 1)
    win.browser.step_round(+1)                                          # past it
    assert opened(win, fov(exp, "H2U3", 1)), win.opens
    win.browser.step_round(-1)                                          # back: it fails again ...
    assert wait_until(lambda: win.opens[-1] == fov(exp, "H1U2", 1) and win._opening is None, 3)
    win.browser.step_round(-1)                                          # ... and on past it
    assert opened(win, fov(exp, "H0U1", 1)), win.opens


@pytest.mark.async_open
def test_after_next_round_the_same_fov_a_round_further_is_read_ahead_first(win, tmp_path, monkeypatch):
    """A movie opened by Next Round (Previous Round): the user goes on that way, so the same FOV
    a round further that way is read ahead first, alone until the movie has been shown
    AHEAD_OTHERS_S (pressed every ~0.7 s, the next round then shows at once: the share reads one
    movie after the other), then the next FOV, then the others; after Next Movie, the next FOV
    first, then the usual order."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    asked = []
    real = win.meta.ahead
    monkeypatch.setattr(win.meta, "ahead", lambda paths: (asked.append(list(paths)), real(paths))[1])
    nas(win, monkeypatch)

    def ready(path):
        return wait_until(lambda: win.doc is not None and win.doc.movie.path == path and win._ready_doc is win.doc
                          and settle(win), 10)
    win.open_path(fov(exp, "H1U2", 1))
    assert ready(fov(exp, "H1U2", 1))
    win.browser.step_round(+1)
    assert ready(fov(exp, "H2U3", 1))
    n = len(asked)
    assert asked[-1] == [fov(exp, "H3U4", 1)]                  # (pressing on: that one only, for now)
    assert wait_until(lambda: asked[-1] == [fov(exp, "H3U4", 1), fov(exp, "H2U3", 2), fov(exp, "H2U3", 0),
                                            fov(exp, "H1U2", 1)], 5), asked[-1]
    assert all(a == [fov(exp, "H3U4", 1)] for a in asked[n:-1]), asked[n:]
    win.browser.step_round(-1)
    assert ready(fov(exp, "H1U2", 1))
    assert wait_until(lambda: asked[-1] == [fov(exp, "H0U1", 1), fov(exp, "H1U2", 2), fov(exp, "H2U3", 1),
                                            fov(exp, "H1U2", 0)], 5), asked[-1]
    win.browser.step_movie(+1)
    assert ready(fov(exp, "H1U2", 2))
    assert wait_until(lambda: asked[-1] == [fov(exp, "H2U3", 2), fov(exp, "H1U2", 1),
                                            fov(exp, "H0U1", 2)], 5), asked[-1]


# ---- presses that went nowhere, or back ---------------------------------------------------------
def test_after_a_fov_failed_to_open_a_step_back_to_the_movie_shown_goes_on_from_it(win, tmp_path):
    """Next Round onto a FOV that cannot be opened (a .dax without its .inf), then Previous
    Round (back to the movie shown, which stays), Previous Round, Previous Movie: the movie
    shown is the current movie again once a press came back to it, not the FOV that failed:
    the last press opens the FOV before, two rounds back from the one that failed."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2] for i in range(4)})
    os.remove(fov(exp, "H3U4", 1)[:-4] + ".inf")
    m = win.browser.model
    assert win.open_path(fov(exp, "H2U3", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H2U3", 1))
    win.browser.tree.expand(m.find(str(exp / "H3U4")))
    assert wait_until(lambda: m.find(fov(exp, "H3U4", 1)).isValid(), 3)
    win.browser.step_round(+1)                                          # fails: the movie shown stays
    assert wait_until(lambda: win.opens[-1] == fov(exp, "H3U4", 1) and win._opening is None, 3)
    assert win.doc.movie.path == fov(exp, "H2U3", 1)
    n = len(win.opens)
    win.browser.step_round(-1)                                          # back to the movie shown
    pause(0.6)
    assert win.opens[n:] == [] and win.doc.movie.path == fov(exp, "H2U3", 1)
    win.browser.step_round(-1)
    assert opened(win, fov(exp, "H1U2", 1)), win.opens[n:]
    win.browser.step_movie(-1)
    assert opened(win, fov(exp, "H1U2", 0)), win.opens[n:]
    assert win.opens[n:] == [fov(exp, "H1U2", 1), fov(exp, "H1U2", 0)]


@pytest.mark.async_open
def test_after_a_fov_failed_to_open_by_name_a_step_back_to_the_movie_shown_goes_on_from_it(win, tmp_path,
                                                                                          monkeypatch):
    """The same by name: Ctrl+. to a FOV without its .inf in a round the dock does not list,
    Ctrl+, (back to the movie shown, which stays), Ctrl+, again: the FOV before the movie shown
    opens, and Next Round from it the same FOV a round further."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)                   # (no load: the round stays not listed)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2, 3] for i in range(4)})
    os.remove(fov(exp, "H2U3", 2)[:-4] + ".inf")
    padded(nas(win, monkeypatch), exp, 1500)
    win.open_path(fov(exp, "H1U2", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and settle(win), 10)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 1) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H2U3", 1)).isValid()
    n = len(win.opens)
    win.browser.step_movie(+1)                                          # fails: the movie shown stays
    assert wait_until(lambda: win.opens[n:] == [fov(exp, "H2U3", 2)] and win._opening is None, 5), win.opens[n:]
    assert wait_until(lambda: win.open_failure, 2) and win.doc.movie.path == fov(exp, "H2U3", 1)
    win.browser.step_movie(-1)                                          # back to the movie shown
    pause(0.8)
    assert win.opens[n:] == [fov(exp, "H2U3", 2)] and win.doc.movie.path == fov(exp, "H2U3", 1)
    win.browser.step_movie(-1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 0) and settle(win), 5), win.opens[n:]
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H3U4", 0) and settle(win), 5), win.opens[n:]
    assert win.opens[n:] == [fov(exp, "H2U3", 2), fov(exp, "H2U3", 0), fov(exp, "H3U4", 0)]


@pytest.mark.async_open
def test_a_press_back_made_while_next_movie_by_name_finds_nothing_is_made(win, tmp_path, monkeypatch):
    """Ctrl+. from the last FOV of a round the dock does not list looks the next number up (slow
    while the NAS lists a folder: 0.3 s here); a second Ctrl+. and then Ctrl+, meanwhile: the
    first finds nothing (the end of the round), the second stays there, and Ctrl+, opens the
    FOV before the movie shown."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)                    # (nothing read ahead: looked up)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2, 3] for i in range(4)})
    share = nas(win, monkeypatch)
    padded(share, exp, 1500)
    win.open_path(fov(exp, "H1U2", 3))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 3) and settle(win), 10)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 3) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H2U3", 3)).isValid()
    slow = share.stat_file
    monkeypatch.setattr(win.browser.model._lister, "stat_file", lambda p: (time.sleep(0.3), slow(p))[1])
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # Conv_zscan_004: not there
    pause(0.05)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    pause(0.05)
    QTest.keyClick(win.canvas, Qt.Key_Comma, Qt.ControlModifier)        # back, while it is looked up
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 2) and settle(win), 5), win.opens[n:]
    pause(0.5)
    assert win.opens[n:] == [fov(exp, "H2U3", 2)] and win.errors == []


@pytest.mark.async_open
def test_next_movie_pressed_while_next_round_finds_no_round_further_is_made(win, tmp_path, monkeypatch):
    """Ctrl+Shift+. from a FOV no round after it has (its lookup slow while the NAS lists a
    folder: 0.3 s here), Ctrl+. meanwhile: the status bar says so, and the next FOV of the
    round of the movie shown opens."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    exp = experiment(tmp_path / PROJECT, {"H0U1": [0, 1, 2, 3], "H1U2": [0, 1, 2, 3], "H2U3": [0, 2, 3]})
    share = nas(win, monkeypatch)
    padded(share, exp, 1500)
    win.open_path(fov(exp, "H1U2", 1))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 1) and settle(win), 10)
    slow = share.stat_file
    monkeypatch.setattr(win.browser.model._lister, "stat_file", lambda p: (time.sleep(0.3), slow(p))[1])
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # H2U3 lacks FOV 1: no round further
    pause(0.1)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # Next Movie meanwhile
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", 2) and settle(win), 5), win.opens[n:]
    pause(0.5)
    assert win.opens[n:] == [fov(exp, "H1U2", 2)] and win.errors == []


@pytest.mark.async_open
def test_a_press_made_while_the_movie_of_the_press_before_opens_is_not_undone_when_it_is_shown(win, tmp_path,
                                                                                              monkeypatch):
    """Ctrl+. (its movie's metadata slow: 0.4 s here, as behind a listing), and a second Ctrl+.
    while that movie opens, held until it is shown: its selection does not undo the second
    press, whose movie opens once the key is released."""
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [0, 1, 2, 3] for i in range(2)})
    SlowShare(**{**NAS_SHARE, "movie": (0.4, 0.4)}).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01), monkeypatch=monkeypatch)
    win.open_path(fov(exp, "H1U2", 0))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 0) and settle(win), 10)
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # FOV 1: opening ~0.2-0.6 s
    pause(0.3)
    QTest.keyPress(win.canvas, Qt.Key_Period, Qt.ControlModifier)       # FOV 2, held while FOV 1 is shown
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", 1), 3), win.opens[n:]
    pause(0.3)
    assert current(win) == fov(exp, "H1U2", 2)
    QTest.keyRelease(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", 2) and settle(win), 5), win.opens[n:]
    assert win.opens[n:] == [fov(exp, "H1U2", 1), fov(exp, "H1U2", 2)]


def test_after_next_round_into_a_round_without_rows_its_movie_is_in_view(win, tmp_path):
    """Rounds of real size (210 FOVs): Next Round into a round the dock has no rows of (not
    expanded: listed once the movie opened in it is revealed) collapses the round left first,
    then selects the movie: it is in view (scrolled to before 210 rows above it went, it would
    be far out of view)."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [9] for i in range(3)})
    for i in range(3):
        for k in range(210):
            if k != 9:
                (exp / f"H{i}U{i + 1}" / f"Conv_zscan_{k:03d}.dax").write_bytes(b"")
    assert win.open_path(fov(exp, "H0U1", 9))
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 9))
    assert not win.browser.model.find(fov(exp, "H1U2", 9)).isValid()
    win.browser.step_round(+1)
    assert opened(win, fov(exp, "H1U2", 9))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 9), 3)
    pause(0.3)
    tree = win.browser.tree
    assert tree.viewport().rect().contains(tree.visualRect(tree.currentIndex())), tree.visualRect(tree.currentIndex())
    assert not expanded(win, exp / "H0U1") and expanded(win, exp / "H1U2")


def rows_in_view(w):
    """The names of the Files dock's rows in view, top to bottom."""
    from PySide6.QtCore import QPoint
    tree, out, y = w.browser.tree, [], 1
    while y < tree.viewport().height():
        idx = tree.indexAt(QPoint(1, y))
        if idx.isValid():
            out.append(idx.data(ui_browser.PATH_ROLE))
        y += max(tree.sizeHintForRow(0), 10)
    return out


def test_a_reveal_after_next_round_and_the_user_scrolled_the_list_leaves_it_where_it_is(win, tmp_path):
    """Next Round into a round listed later (e.g. by its experiment's load): meanwhile the user
    scrolls the list and aims at a row. The reveal selects the movie without moving the rows in
    view: the round left stays expanded (collapsed, its rows above would go), so the click
    lands on the row aimed at and opens it."""
    from PySide6.QtWidgets import QAbstractSlider
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": [30] for i in range(3)})
    for i in range(3):
        for k in range(60):
            if k != 30:
                (exp / f"H{i}U{i + 1}" / f"Conv_zscan_{k:03d}.dax").write_bytes(b"")
    assert win.open_path(fov(exp, "H0U1", 30))
    assert wait_until(lambda: current(win) == fov(exp, "H0U1", 30))
    pause(0.5)
    lister = win.browser.model._lister
    real, slow = lister.list_folder, str(exp / "H1U2")
    lister.list_folder = lambda path: (time.sleep(1.5) if browse.path_key(path) == browse.path_key(slow)
                                       else None, real(path))[1]      # (listed later)
    win.browser.step_round(+1)
    assert opened(win, fov(exp, "H1U2", 30), 5)
    pause(0.2)
    tree = win.browser.tree
    tree.verticalScrollBar().triggerAction(QAbstractSlider.SliderSingleStepAdd)   # the user scrolls (one step)
    pause(0.1)
    before = rows_in_view(win)
    aim = tree.indexAt(tree.viewport().rect().center())                  # ... and aims at a movie
    aimed, pos = aim.data(ui_browser.PATH_ROLE), tree.visualRect(aim).center()
    assert aimed.endswith(".dax")
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 30), 5)     # the reveal arrives
    pause(0.3)
    assert rows_in_view(win) == before
    n = len(win.opens)
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, pos)   # the click aimed before
    assert wait_until(lambda: win.opens[n:] == [aimed], 2), win.opens[n:]


# ---- review round 5: a round press from a FOV found by name, presses during a listing for the user -----
def last_round_by_name(win, tmp_path, monkeypatch, rounds=None):
    """No experiment load (its rounds stay not listed), nothing read ahead (looked up by name);
    the movie shown: FOV 3 of H3U4, the last round, opened by Next Round (H3U4 not listed)."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    exp = experiment(tmp_path / PROJECT, rounds or {f"H{i}U{i + 1}": [0, 1, 2, 3, 4] for i in range(4)})
    share = nas(win, monkeypatch)
    padded(share, exp, 1500)
    win.open_path(fov(exp, "H2U3", 3))
    assert wait_until(lambda: current(win) == fov(exp, "H2U3", 3) and settle(win), 10)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H3U4", 3) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H3U4", 3)).isValid()
    return exp, share


@pytest.mark.async_open
@pytest.mark.parametrize("slow", [False, True])
def test_next_round_from_a_fov_found_by_name_at_the_last_round_opens_that_fov(win, tmp_path, monkeypatch, slow):
    """Ctrl+, by name (FOV 2 of the last round, not listed), then Ctrl+Shift+. within the pause:
    no round further has it, so the FOV found opens (presses past the last round stay at the
    movie reached), the status bar saying it is the last round. slow: the lookups take 0.4 s
    (the NAS busy listing), Ctrl+, Ctrl+, Ctrl+Shift+. 0.1 s apart: FOV 1 opens, never the row
    the Files dock still selects (the movie of before)."""
    exp, share = last_round_by_name(win, tmp_path, monkeypatch)
    if slow:
        stat = share.stat_file
        monkeypatch.setattr(win.browser.model._lister, "stat_file", lambda p: (time.sleep(0.4), stat(p))[1])
    win.canvas.setFocus()
    n = len(win.opens)
    for key in ([Qt.Key_Comma] * (2 if slow else 1)):
        QTest.keyClick(win.canvas, key, Qt.ControlModifier)             # Ctrl+, by name
        pause(0.1)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Ctrl+Shift+.: no round after H3U4
    want = fov(exp, "H3U4", 1 if slow else 2)
    assert wait_until(lambda: win.doc.movie.path == want and settle(win), 5), win.opens[n:]
    pause(0.5)
    assert win.opens[n:] == [want] and win.errors == []
    assert "Conv_zscan_00%d.dax: H3U4 is the last round of its experiment" % (1 if slow else 2) in win.notes(), \
        win.notes()


@pytest.mark.async_open
def test_next_round_from_a_fov_found_by_name_that_no_round_further_has_opens_that_fov(win, tmp_path, monkeypatch):
    """Ctrl+. by name (FOV 4 of H2U3, not listed), then Ctrl+Shift+. within the pause: H3U4
    lacks FOV 4, so no round further has it: the FOV found opens, the status bar saying so."""
    rounds = {f"H{i}U{i + 1}": [0, 1, 2, 3, 4] for i in range(3)}
    rounds["H3U4"] = [0, 1, 2, 3]
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    exp = experiment(tmp_path / PROJECT, rounds)
    padded(nas(win, monkeypatch), exp, 1500)
    win.open_path(fov(exp, "H1U2", 3))
    assert wait_until(lambda: current(win) == fov(exp, "H1U2", 3) and settle(win), 10)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 3) and settle(win), 10)
    assert not win.browser.model.find(fov(exp, "H2U3", 3)).isValid()
    win.canvas.setFocus()
    n = len(win.opens)
    QTest.keyClick(win.canvas, Qt.Key_Period, Qt.ControlModifier)      # Ctrl+. by name: FOV 4
    pause(0.1)
    QTest.keyClick(win.canvas, Qt.Key_Period, CS)                       # Ctrl+Shift+.: not in H3U4
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H2U3", 4) and settle(win), 5), win.opens[n:]
    pause(0.5)
    assert win.opens[n:] == [fov(exp, "H2U3", 4)] and win.errors == []
    assert any("no round after H2U3 has it" in note for note in win.notes()), win.notes()


@pytest.mark.async_open
@pytest.mark.parametrize("then", ["round", "back"])
def test_a_press_made_while_next_movie_lists_its_round_past_its_end_goes_on_from_the_fov_reached(
        win, tmp_path, monkeypatch, then):
    """Ctrl+. by name from FOV 0 of a round not listed: FOVs 1, 2, 3 are found, the fourth press
    finds nothing (the end of the round): the round is listed for the user (cold: 1.9 s). A
    press made 0.5 s later goes on from FOV 3, the movie the presses reached: Ctrl+Shift+. opens
    FOV 3 of the next round, Ctrl+, FOV 2; and nothing opens over it once the listing ends."""
    rounds = {f"H{i}U{i + 1}": [0, 1, 2, 3] for i in range(4)}
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 30.0)                    # (the rounds left to the load: not listed)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(ui_main, "AHEAD_MOVIES", 0)
    exp = experiment(tmp_path / PROJECT, rounds)
    padded(nas(win, monkeypatch), exp, 1500)
    win.open_path(fov(exp, "H0U1", 0))
    assert wait_until(lambda: win.doc is not None and win.doc.movie.path == fov(exp, "H0U1", 0) and settle(win), 10)
    win.browser.step_round(+1)
    assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", 0) and settle(win), 10)
    lister = win.browser.model._lister
    real, slow = lister.list_folder, str(exp / "H1U2")
    lister.list_folder = lambda path: (time.sleep(1.9) if browse.path_key(path) == browse.path_key(slow)
                                       else None, real(path))[1]      # (a zarr round of today's NAS, cold)
    assert not win.browser.model.find(fov(exp, "H1U2", 0)).isValid()
    n = len(win.opens)
    for _ in range(4):                                                  # Ctrl+. held: FOVs 1, 2, 3, then the end
        win.browser.step_movie(+1, Qt.Key_Period)
        pause(0.08)
    QTest.keyRelease(win.canvas, Qt.Key_Period, Qt.ControlModifier)
    assert wait_until(lambda: win.browser._step_after_reveal is not None, 3)    # (its round listed for the user)
    pause(0.5)
    if then == "round":
        win.browser.step_round(+1)
        want = fov(exp, "H2U3", 3)
    else:
        win.browser.step_movie(-1)
        want = fov(exp, "H1U2", 2)
    assert wait_until(lambda: win.doc.movie.path == want and settle(win), 5), win.opens[n:]
    pause(2.5)                                                          # (the listing ends meanwhile)
    assert win.opens[n:] == [want] and win.doc.movie.path == want and win.errors == []


@pytest.mark.async_open
def test_z_jumps_right_after_next_movie_are_not_slowed_by_the_planes_beside_the_position_it_opened_at(
        win, tmp_path, monkeypatch):
    """Ctrl+., then at once six z jumps of 3 planes (the slider dragged): the planes one z step
    from where the movie opened (ui_main._request_near, NEAR_AFTER_S after the open) are no
    longer beside the position: they are not read (nor those asked for and not read yet) once
    the user steps through z, so the jumps are as quick as with those reads off."""
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": list(range(6)) for i in range(3)})
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.12, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 500)

    def ready():
        return (win.doc is not None and win._ready_doc is win.doc and win._view_req is None and win._ahead
                and all(r.done for _, r in win._ahead.values()))
    win.open_path(fov(exp, "H1U2", 0))
    near = win._request_near
    walks = {}
    for k, on in ((1, False), (2, True), (3, False), (4, True)):
        win._request_near = near if on else (lambda: None)
        win._near_timer.timeout.disconnect()
        win._near_timer.timeout.connect(win._request_near)
        assert wait_until(ready, 30)
        pause(2.0)
        win.browser.step_movie(+1)                                       # Ctrl+.
        assert wait_until(lambda: win.doc.movie.path == fov(exp, "H1U2", k) and win._ready_doc is win.doc
                          and win._view_req is None, 10)
        z0 = win.doc.z
        way = -1 if z0 >= win.doc.nz // 2 else 1
        for j in range(1, 7):
            z = z0 + 3 * j * way
            t = time.perf_counter()
            win.dims.sliders["z"].setValue(z)
            win.flush()
            assert wait_until(lambda: win.shown[2] == z and win._view_req is None, 10)
            walks.setdefault(on, []).append(round(time.perf_counter() - t, 3))
        win.set_position(z=z0)                                           # (back to the z read ahead)
        win.flush()
    with_near = sorted(walks[True][1:6] + walks[True][7:12])            # (steps 2-6: the near reads begun)
    without = sorted(walks[False][1:6] + walks[False][7:12])
    assert with_near[len(with_near) // 2] <= without[len(without) // 2] + 0.05, walks
