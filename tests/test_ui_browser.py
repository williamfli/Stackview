"""The Files dock widget on its own (offscreen): async listing, leaves, reveal, debounce,
refresh merges, slow-share simulation."""
import ctypes
import os
import random
import sys
import time

import pytest
from PySide6.QtCore import QModelIndex, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from stackview import browse
from stackview.browse import DAX, DIR, natural_key
from stackview.ui_browser import FAILED, KIND_ROLE, LISTED, PATH_ROLE, UNLISTED, FileBrowser


@pytest.fixture(scope="session")
def exp(tmp_path_factory):
    """A HAL-like Experiments folder: H0C1 = 250 .dax + 4 sidecars each + Insight3.ini
    (1251 entries), H1C2 = 200 .zarr stores + 4 sidecar files each, small rounds for order."""
    root = tmp_path_factory.mktemp("browse") / "Experiments"
    dax = root / "H0C1"
    dax.mkdir(parents=True)
    for i in range(250):
        for ext in (".dax", ".inf", ".xml", ".off", ".power"):
            (dax / f"Conv_zscan_{i:03d}{ext}").write_bytes(b"")
    (dax / "Insight3.ini").write_bytes(b"")
    zr = root / "H1C2"
    for i in range(200):
        (zr / f"Conv_zscan_{i:03d}.zarr" / "data").mkdir(parents=True)
        (zr / f"Conv_zscan_{i:03d}.zarr" / ".zgroup").write_bytes(b"{}")
        for ext in (".inf", ".xml", ".off", ".power"):
            (zr / f"Conv_zscan_{i:03d}{ext}").write_bytes(b"")
    for k in (2, 10):
        d = root / f"H{k}C{k + 1}"
        d.mkdir()
        for i in (2, 10, 1):
            (d / f"Conv_zscan_{i}.dax").write_bytes(b"")
    (root / "desktop.ini").write_bytes(b"")
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetFileAttributesW(str(root / "desktop.ini"), 0x2 | 0x4)
    return str(root)


class Stalls:
    """Longest gap between 2 ms timer ticks = longest time the event loop was blocked."""

    def __init__(self):
        self.ticks = []
        self.timer = QTimer()
        self.timer.setInterval(2)
        self.timer.timeout.connect(lambda: self.ticks.append(time.perf_counter()))
        self.timer.start()

    def max_ms(self):
        gaps = [b - a for a, b in zip(self.ticks, self.ticks[1:])]
        return max(gaps) * 1e3 if gaps else 0.0


def wait_until(cond, timeout=5.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.001)
    return False


def pause(seconds):
    wait_until(lambda: False, seconds)


def slow(delay, calls=None):
    """browse.list_folder with simulated share latency."""
    def lister(path):
        if calls is not None:
            calls.append(path)
        time.sleep(delay)
        return browse.list_folder(path)
    return lister


@pytest.fixture
def browser(qapp):
    b = FileBrowser()
    b.opened = []
    b.open_requested.connect(b.opened.append)
    b.resize(280, 700)
    b.show()
    yield b
    b.close()


def names(model, parent=QModelIndex()):
    return [model.index(r, 0, parent).data() for r in range(model.rowCount(parent))]


@pytest.mark.parametrize("folder,delay", [("H0C1", 0), ("H1C2", 0), ("H0C1", 0.3)])
def test_listing_is_asynchronous(qapp, exp, folder, delay):
    b = FileBrowser(lister=slow(delay))
    b.resize(280, 700)
    b.show()
    pause(0.05)
    s = Stalls()
    t0 = time.perf_counter()
    b.set_root(os.path.join(exp, folder))
    assert time.perf_counter() - t0 < 0.05            # returns at once, lists in the background
    assert wait_until(lambda: b.model.rowCount() > 0)
    pause(0.2)
    assert b.model.rowCount() in (250, 200) and s.max_ms() < 100
    b.close()


def test_zarr_is_a_leaf_and_folders_expand(browser, exp):
    browser.set_root(exp)
    m = browser.model
    assert wait_until(lambda: m.rowCount() == 4)
    assert names(m) == ["H0C1", "H1C2", "H2C3", "H10C11"]
    h1 = m.index(1, 0)
    assert m.hasChildren(h1) and m.canFetchMore(h1)
    browser.tree.expand(h1)
    assert wait_until(lambda: m.rowCount(h1) == 200)
    z = m.index(0, 0, h1)
    assert z.data() == "Conv_zscan_000.zarr" and z.data(KIND_ROLE) == "zarr"
    assert not m.hasChildren(z) and not m.canFetchMore(z) and m.flags(z) & Qt.ItemNeverHasChildren
    assert browser.opened == []


def test_reveal_selects_without_opening(browser, exp):
    movie = os.path.join(exp, "H1C2", "Conv_zscan_150.zarr")
    browser.show_movie(movie)                 # no root yet: the movie's grandparent
    assert browser.root == exp
    assert wait_until(lambda: browser.tree.currentIndex().data(PATH_ROLE) == movie)
    pause(0.4)                                # longer than the keyboard open delay
    cur = browser.tree.currentIndex()
    assert browser.tree.isExpanded(cur.parent()) and browser.opened == []
    assert browser.tree.viewport().rect().contains(browser.tree.visualRect(cur).center())
    browser.show_movie(os.path.join(exp, "H0C1", "Conv_zscan_007.dax"))   # inside: same root
    assert browser.root == exp
    assert wait_until(lambda: browser.tree.currentIndex().data() == "Conv_zscan_007.dax")
    assert browser.opened == []


def test_movie_outside_the_root_moves_it(browser, exp, tmp_path):
    other = tmp_path / "E" / "R1"
    other.mkdir(parents=True)
    (other / "m.dax").write_bytes(b"")
    browser.set_root(exp)
    browser.show_movie(str(other / "m.dax"))
    assert browser.root == str(tmp_path / "E")
    assert wait_until(lambda: browser.tree.currentIndex().data() == "m.dax")


def test_reveal_lists_a_folder_again_for_a_new_movie(browser, tmp_path):
    r = tmp_path / "E" / "R1"
    r.mkdir(parents=True)
    (r / "a.dax").write_bytes(b"")
    browser.show_movie(str(r / "a.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "a.dax")
    (r / "b.dax").write_bytes(b"")            # recorded after the folder was listed
    browser.show_movie(str(r / "b.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "b.dax")
    assert browser.opened == []


def test_click_opens_at_once_keys_after_a_pause(browser, exp):
    folder = os.path.join(exp, "H0C1")
    browser.show_movie(os.path.join(folder, "Conv_zscan_000.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "Conv_zscan_000.dax")
    browser.tree.setFocus()
    nxt = browser.tree.currentIndex().siblingAtRow(1)
    QTest.mouseClick(browser.tree.viewport(), Qt.LeftButton, Qt.NoModifier,
                     browser.tree.visualRect(nxt).center())
    assert browser.opened == [os.path.join(folder, "Conv_zscan_001.dax")]    # no waiting
    browser.shown_path = browser.opened[-1]
    QTest.mouseClick(browser.tree.viewport(), Qt.LeftButton, Qt.NoModifier,
                     browser.tree.visualRect(nxt).center())
    assert len(browser.opened) == 1                                           # already shown
    browser.opened.clear()
    for _ in range(10):                       # a held arrow key (autorepeat ~30/s)
        QTest.keyClick(browser.tree, Qt.Key_Down)
        pause(0.03)
    assert browser.opened == []
    assert wait_until(lambda: browser.opened, 1.0)
    pause(0.3)
    assert browser.opened == [os.path.join(folder, "Conv_zscan_011.dax")]
    browser.opened.clear()
    browser.shown_path = None
    QTest.keyClick(browser.tree, Qt.Key_Return)                               # Enter: at once
    assert browser.opened == [os.path.join(folder, "Conv_zscan_011.dax")]


def test_a_held_arrow_key_opens_only_where_it_is_released(browser, exp):
    """Windows repeats a held key only after its repeat delay (0.5 s by default), longer than
    the pause before a keyboard move opens: the movies passed on the way are never opened."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    folder = os.path.join(exp, "H0C1")
    browser.show_movie(os.path.join(folder, "Conv_zscan_000.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "Conv_zscan_000.dax")
    browser.tree.setFocus()
    QTest.keyPress(browser.tree, Qt.Key_Down)
    pause(0.5)                                # the first repeat comes after the repeat delay
    assert browser.opened == [] and browser.tree.currentIndex().data() == "Conv_zscan_001.dax"
    for _ in range(10):                       # then ~30 repeats a second
        QApplication.sendEvent(browser.tree, QKeyEvent(QEvent.KeyPress, Qt.Key_Down, Qt.NoModifier, "", True))
        pause(0.033)
    pause(0.3)                                # still held
    assert browser.opened == []
    QTest.keyRelease(browser.tree, Qt.Key_Down)
    assert wait_until(lambda: browser.opened, 1.0)
    pause(0.3)
    assert browser.opened == [os.path.join(folder, "Conv_zscan_011.dax")]


def test_step_movie(browser, exp):
    folder = os.path.join(exp, "H2C3")
    browser.show_movie(os.path.join(folder, "Conv_zscan_2.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "Conv_zscan_2.dax")
    assert browser.step_movie(+1) and browser.opened == []
    assert wait_until(lambda: browser.opened == [os.path.join(folder, "Conv_zscan_10.dax")], 1.0)
    browser.shown_path = browser.opened[-1]
    assert not browser.step_movie(+1)         # the last one: no wrap
    assert browser.step_movie(-1) and browser.step_movie(-1)
    assert wait_until(lambda: browser.opened[-1] == os.path.join(folder, "Conv_zscan_1.dax"), 1.0)
    assert len(browser.opened) == 2           # the movie passed over was never opened


def test_step_movie_after_the_root_moved(browser, exp, tmp_path):
    """Next/previous steps through the folder of the movie shown, whatever the tree shows."""
    folder = os.path.join(exp, "H2C3")
    browser.show_movie(os.path.join(folder, "Conv_zscan_1.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "Conv_zscan_1.dax")
    browser.go_up()                           # the folders below are not listed yet
    assert browser.root == os.path.dirname(exp)
    assert browser.step_movie(+1)
    assert wait_until(lambda: browser.opened == [os.path.join(folder, "Conv_zscan_2.dax")], 2.0)
    browser.shown_path = browser.opened[-1]
    browser.set_root(str(tmp_path))           # a folder typed elsewhere
    assert browser.step_movie(+1)
    assert wait_until(lambda: browser.opened[-1] == os.path.join(folder, "Conv_zscan_10.dax"), 2.0)
    assert browser.root == exp and len(browser.opened) == 2


def test_a_late_reveal_leaves_the_users_choice(qapp, tmp_path):
    root = tmp_path / "E"
    for r in ("R1", "R2"):
        (root / r).mkdir(parents=True)
        for i in range(3):
            (root / r / f"m{i}.dax").write_bytes(b"")
    slow_dirs = {str(root / "R2")}

    def lister(path):
        if path in slow_dirs:
            time.sleep(0.5)                   # a round of 1271 entries on the NAS
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.opened = []
    b.open_requested.connect(b.opened.append)
    b.resize(280, 500)
    b.show()
    try:
        b.show_movie(str(root / "R1" / "m0.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m0.dax")
        b.tree.setFocus()
        b.show_movie(str(root / "R2" / "m1.dax"))     # opened from the menu: R2 lists slowly
        pause(0.1)
        m1 = b.model.find(str(root / "R1" / "m1.dax"))
        QTest.mouseClick(b.tree.viewport(), Qt.LeftButton, Qt.NoModifier,
                         b.tree.visualRect(m1).center())    # meanwhile the user picks R1\m1
        pause(1.0)
        assert b.tree.currentIndex().data(PATH_ROLE) == str(root / "R1" / "m1.dax")
        assert b.opened == [str(root / "R1" / "m1.dax")]
    finally:
        b.close()


def test_up_and_down_go_from_the_movie_shown_while_the_list_cannot_select_it(qapp, tmp_path):
    """The movie shown opened another way into a folder the dock does not list yet (a round
    left to its experiment's load, listed seconds later): Down in the list goes from it (by
    name, as Ctrl+. does), not from the row still selected, the movie of before."""
    root = tmp_path / "E"
    for r in ("R1", "R2"):
        (root / r).mkdir(parents=True)
        for i in range(3):
            (root / r / f"m{i}.dax").write_bytes(b"")
    slow_dirs = {str(root / "R2")}

    def lister(path):
        if path in slow_dirs:
            time.sleep(1.0)                   # a round of the NAS listed cold
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.opened = []
    b.open_requested.connect(b.opened.append)
    b.resize(280, 500)
    b.show()
    try:
        b.show_movie(str(root / "R1" / "m0.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m0.dax")
        b.tree.setFocus()
        b.show_movie(str(root / "R2" / "m1.dax"))     # opened from the menu: R2 lists slowly
        pause(0.1)
        QTest.keyClick(b.tree, Qt.Key_Down)           # the user goes on from the movie shown: R2\m2
        assert wait_until(lambda: b.opened, 3)
        assert b.opened == [str(root / "R2" / "m2.dax")]
    finally:
        b.close()


@pytest.mark.parametrize("how", ["go up", "typed folder", "folder row", "no row"])
def test_up_and_down_move_the_selection_unless_the_row_selected_is_the_movie_of_before(qapp, tmp_path, how):
    """As above, the movie shown opened into a folder the dock does not list yet, but the row
    selected is not the movie of before: another folder is shown (Up, or one typed in the path
    bar), a folder row is current (made so not by a move: e.g. clicked again), or no row is
    (e.g. after a click on an expand arrow). Down then moves the selection, as in any list: it
    never opens the movie after the movie shown, nor shows its folder again."""
    root = tmp_path / "E"
    for r in ("R1", "R2"):
        (root / r).mkdir(parents=True)
        for i in range(3):
            (root / r / f"m{i}.dax").write_bytes(b"")
    slow_dirs = {str(root / "R2")}

    def lister(path):
        if path in slow_dirs:
            time.sleep(1.0)                   # a round of the NAS listed cold
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.opened = []
    b.open_requested.connect(b.opened.append)
    b.resize(280, 500)
    b.show()
    try:
        b.show_movie(str(root / "R1" / "m0.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m0.dax")
        b.tree.setFocus()
        b.show_movie(str(root / "R2" / "m1.dax"))     # opened from the menu: R2 lists slowly
        pause(0.1)
        if how == "go up":
            b.go_up()
            assert wait_until(lambda: b.model.rowCount() >= 1)
        elif how == "typed folder":
            b.path_edit.setText(str(root / "R1"))
            QTest.keyClick(b.path_edit, Qt.Key_Return)
            assert wait_until(lambda: b.model.rowCount() == 3)
            b.tree.setFocus()
        elif how == "folder row":
            b.tree.setCurrentIndex(b.model.find(str(root / "R1")))
        else:
            b.tree.setCurrentIndex(QModelIndex())
        QTest.keyClick(b.tree, Qt.Key_Down)
        pause(1.5)
        assert str(root / "R2" / "m2.dax") not in b.opened, b.opened
        assert b.root == {"go up": str(tmp_path), "typed folder": str(root / "R1")}.get(how, str(root))
    finally:
        b.close()


def test_a_folder_whose_listing_failed_is_listed_again(qapp, tmp_path):
    root = tmp_path / "E"
    (root / "R1").mkdir(parents=True)
    (root / "R1" / "a.dax").write_bytes(b"")
    fail = set()

    def lister(path):
        if path in fail:
            fail.discard(path)                # a network blip: fails once
            raise OSError(64, "The specified network name is no longer available")
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.show()
    try:
        gone = tmp_path / "S" / "gone"
        b.set_root(str(gone))                 # the remembered root while the share is down
        assert wait_until(lambda: "Cannot list" in b.note.text())
        (gone / "R").mkdir(parents=True)
        (gone / "R" / "m.dax").write_bytes(b"")
        b.show_movie(str(gone / "R" / "m.dax"))           # the share is back: opened from the menu
        assert wait_until(lambda: b.tree.currentIndex().data(PATH_ROLE) == str(gone / "R" / "m.dax"))
        assert b.note.isHidden() and b.root == str(gone)
        b.set_root(str(root))
        m = b.model
        assert wait_until(lambda: m.rowCount() == 1)
        fail.add(str(root / "R1"))
        r1 = m.index(0, 0)
        b.tree.expand(r1)
        assert wait_until(lambda: m.node(r1).state == FAILED)
        assert m.hasChildren(r1) and m.rowCount(r1) == 0  # the expander stays: expanding again retries
        b.tree.collapse(r1)
        b.tree.expand(r1)
        assert wait_until(lambda: m.rowCount(r1) == 1)
        fail.add(str(root / "R1"))
        b.refresh()                            # the listing fails again (its entries stay) ...
        assert wait_until(lambda: m.node(r1).state == FAILED)
        (root / "R1" / "b.dax").write_bytes(b"")
        b.show_movie(str(root / "R1" / "b.dax"))          # ... and a new movie in it is found
        assert wait_until(lambda: b.tree.currentIndex().data() == "b.dax")
    finally:
        b.close()


def test_a_share_that_stops_answering_does_not_hold_up_other_folders(qapp, tmp_path):
    """Listings on shares that hang (until the SMB timeout) leave threads for the others."""
    import threading
    release = threading.Event()
    local = tmp_path / "local"
    (local / "R1").mkdir(parents=True)
    (local / "R1" / "m.dax").write_bytes(b"")

    def lister(path):                          # Y: and W: are simulated: nothing is accessed
        if path[:2].upper() in ("Y:", "W:"):
            if path.rstrip("\\")[3:] == "Exp":
                return [(f"H{i}C{i + 1}", DIR) for i in range(4)]
            release.wait(20)
            raise OSError(64, "The specified network name is no longer available")
        return browse.list_folder(path)
    browsers = [FileBrowser(lister=lister) for _ in range(3)]
    try:
        for b, share in zip(browsers, ("Y:\\Exp", "W:\\Exp")):
            b.set_root(share)
            assert wait_until(lambda: b.model.rowCount() == 4)
            for r in range(4):
                b.model.fetchMore(b.model.index(r, 0))     # expanding rounds of a share that dropped
        pause(0.2)
        b = browsers[2]
        t0 = time.perf_counter()
        b.set_root(str(local))
        assert wait_until(lambda: b.model.rowCount() == 1, 3.0)
        b.show_movie(str(local / "R1" / "m.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m.dax", 3.0)
        assert time.perf_counter() - t0 < 1.5
    finally:
        release.set()
        for b in browsers:
            b.close()


def test_a_listing_error_of_any_kind_is_reported_and_threads_stay(qapp):
    from stackview import ui_browser

    def lister(path):
        raise ValueError("scandir: embedded null character in path")
    for _ in range(ui_browser.MAX_LIST_THREADS + 1):
        b = FileBrowser(lister=lister)
        b.set_root("X:\\user")
        assert wait_until(lambda: "Cannot list this folder: scandir: embedded null character" in b.note.text())
    assert ui_browser._threads and all(t.is_alive() for t in ui_browser._threads)
    assert browse.norm_path("D:\\user\0x") is None


def test_refresh_keeps_expansion_and_selection(browser, tmp_path):
    root = tmp_path / "E"
    for r in ("R1", "R2"):
        (root / r).mkdir(parents=True)
        for i in range(3):
            (root / r / f"m{i}.dax").write_bytes(b"")
    browser.set_root(str(root))
    m = browser.model
    assert wait_until(lambda: m.rowCount() == 2)
    r1 = m.index(0, 0)
    browser.tree.expand(r1)
    assert wait_until(lambda: m.rowCount(r1) == 3)
    browser.tree.setCurrentIndex(m.index(2, 0, r1))
    (root / "R1" / "m0.dax").unlink()
    (root / "R1" / "m10.dax").write_bytes(b"")
    (root / "R0").mkdir()
    browser.refresh()
    assert wait_until(lambda: m.rowCount() == 3)
    r1 = m.index(1, 0)
    assert wait_until(lambda: names(m, r1) == ["m1.dax", "m2.dax", "m10.dax"])
    assert browser.tree.isExpanded(r1) and browser.tree.currentIndex().data() == "m2.dax"
    assert browser.opened == []


@pytest.mark.parametrize("seed", range(10))
def test_refresh_merge_random(qapp, seed):
    """Random listings before/after refreshes (in memory): rows, parents, expansion and the
    current item stay consistent."""
    rng = random.Random(seed)
    fs = {}

    def listing():
        picks = rng.sample(range(40), rng.randint(0, 25))
        items = [(f"d{n}", DIR) if n % 3 == 0 else (f"m{n}.dax", DAX) for n in picks]
        return sorted(items, key=lambda it: (it[1] != DIR, natural_key(it[0])))

    def lister(path):
        return list(fs.setdefault(path, listing()))

    def check(model, parent=QModelIndex()):
        node = model.node(parent)
        for r, child in enumerate(node.children):
            assert child.row == r and child.parent is node
            idx = model.index(r, 0, parent)
            assert model.parent(idx) == parent
            if child.kind == DIR:
                check(model, idx)

    b = FileBrowser(lister=lister)
    b.show()
    root = "X:\\root"
    b.set_root(root)
    m = b.model
    assert wait_until(lambda: m.root.state == LISTED)
    for _ in range(5):
        opened = []
        for r in range(m.rowCount()):
            idx = m.index(r, 0)
            if m.node(idx).kind == DIR and rng.random() < 0.5:
                b.tree.expand(idx)
                opened.append(m.node(idx))
        assert wait_until(lambda: all(n.state == LISTED for n in opened), 2)
        current = None
        if m.rowCount():
            idx = m.index(rng.randrange(m.rowCount()), 0)
            b.tree.setCurrentIndex(idx)
            current = idx.data()
        expanded = {m.index(r, 0).data() for r in range(m.rowCount()) if b.tree.isExpanded(m.index(r, 0))}
        for path in list(fs):
            if rng.random() < 0.7:
                fs[path] = listing()
        b.refresh()
        assert wait_until(lambda: all(n.state != 1 for n in m._listed_nodes()), 2)   # 1 = LISTING
        check(m)
        assert [(m.index(r, 0).data(), m.node(m.index(r, 0)).kind) for r in range(m.rowCount())] == fs[root]
        shown = names(m)
        if current in shown:
            assert b.tree.currentIndex().data() == current
        for r, name in enumerate(shown):
            idx = m.index(r, 0)
            if name in expanded:
                assert b.tree.isExpanded(idx)
                assert names(m, idx) == [n for n, _ in fs[root + "\\" + name]]
            elif m.node(idx).kind == DIR and m.node(idx).children:
                assert m.node(idx).state == UNLISTED      # listed again when next expanded
    b.close()


def test_root_change_drops_stale_listings(qapp, exp):
    b = FileBrowser(lister=slow(0.3))
    b.set_root(os.path.join(exp, "H0C1"))
    b.set_root(os.path.join(exp, "H2C3"))
    assert wait_until(lambda: b.model.rowCount() == 3)
    pause(0.5)
    assert names(b.model) == ["Conv_zscan_1.dax", "Conv_zscan_2.dax", "Conv_zscan_10.dax"]


def test_missing_root_is_quiet(browser, exp, tmp_path):
    browser.set_root(str(tmp_path / "gone"))
    assert wait_until(lambda: "Cannot list" in browser.note.text())
    assert browser.model.rowCount() == 0 and browser.opened == []
    browser.set_root(exp)
    assert wait_until(lambda: browser.model.rowCount() == 4) and browser.note.isHidden()


def test_path_bar(browser, exp):
    browser.path_edit.setText(f'  "{os.path.join(exp, "H2C3")}\\"  ')
    QTest.keyClick(browser.path_edit, Qt.Key_Return)
    assert browser.root == os.path.join(exp, "H2C3") and browser.path_edit.text() == browser.root
    assert wait_until(lambda: browser.model.rowCount() == 3)
    browser.go_up()
    assert browser.root == exp
    browser.path_edit.setText("relative\\folder")
    QTest.keyClick(browser.path_edit, Qt.Key_Return)
    assert browser.root == exp and "full folder path" in browser.note.text()
    movie = os.path.join(exp, "H1C2", "Conv_zscan_003.zarr")
    browser.path_edit.setText(movie)
    QTest.keyClick(browser.path_edit, Qt.Key_Return)
    assert browser.opened == [movie]


# ---- round-2 fixes ---------------------------------------------------------------------------
def opening_browser(lister=browse.list_folder, height=400):
    """A browser wired like the main window: an opened movie is revealed (show_movie)."""
    b = FileBrowser(lister=lister)
    b.opened = []

    def opened(path):
        b.opened.append(path)
        b.show_movie(path)
    b.open_requested.connect(opened)
    b.resize(280, height)
    b.show()
    return b


def test_a_click_on_a_movie_in_view_does_not_move_the_list(qapp, exp):
    """A row clicked stays under the mouse, so the second click of a double-click opens
    nothing else."""
    from PySide6.QtCore import QPoint
    b = opening_browser()
    try:
        folder = os.path.join(exp, "H0C1")
        b.show_movie(os.path.join(folder, "Conv_zscan_000.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_000.dax")
        vp = b.tree.viewport()
        idx = b.tree.indexAt(QPoint(20, vp.height() - 30))       # a row near the bottom of the view
        assert idx.isValid() and idx.row() > 5
        where = b.tree.visualRect(idx).center()
        QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, where)
        assert b.opened == [idx.data(PATH_ROLE)] and b.tree.visualRect(idx).center() == where
        QTest.mouseDClick(vp, Qt.LeftButton, Qt.NoModifier, where)
        pause(0.4)
        assert b.opened == [idx.data(PATH_ROLE)]
    finally:
        b.close()


def test_refresh_after_the_movie_shown_was_renamed_opens_nothing(browser, tmp_path):
    r = tmp_path / "E" / "R1"
    r.mkdir(parents=True)
    for i in range(4):
        (r / f"m{i}.dax").write_bytes(b"")
    browser.show_movie(str(r / "m1.dax"))
    assert wait_until(lambda: browser.tree.currentIndex().data() == "m1.dax")
    (r / "m1.dax").rename(r / "m1.renamed")                        # by another program
    browser.refresh()
    assert wait_until(lambda: names(browser.model, browser.model.index(0, 0)) == ["m0.dax", "m2.dax", "m3.dax"])
    pause(0.4)
    assert browser.opened == []


@pytest.mark.parametrize("then", ["another root", "another movie"])
def test_a_next_movie_step_waiting_for_its_reveal_is_cancelled(qapp, exp, then):
    b = opening_browser(lister=slow(0.3))
    try:
        b.show_movie(os.path.join(exp, "H2C3", "Conv_zscan_1.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_1.dax", 3)
        b.go_up()                                                  # the folders below: not listed yet
        assert b.step_movie(+1)                                    # waits for the movie's reveal
        if then == "another root":
            b.set_root(exp)                                        # typed in the path bar
        other = os.path.join(exp, "H10C11", "Conv_zscan_2.dax")
        b.show_movie(other)                                        # opened from the menu or a drop
        assert wait_until(lambda: b.tree.currentIndex().data(PATH_ROLE) == other, 3)
        pause(0.6)
        assert b.opened == [] and b.shown_path == other
    finally:
        b.close()


def test_focus_moving_into_the_tree_opens_nothing(qapp, exp):
    b = opening_browser()
    try:
        b.activateWindow()
        assert wait_until(lambda: QApplication.activeWindow() is b, 2)
        b.set_root(os.path.join(exp, "H2C3"))
        assert wait_until(lambda: b.model.rowCount() == 3)
        b.path_edit.setFocus()
        assert wait_until(lambda: b.path_edit.hasFocus(), 1)
        b.tree.setFocus(Qt.TabFocusReason)                         # Tab, or back to the window
        assert wait_until(lambda: b.tree.currentIndex().isValid(), 1)   # Qt makes the first row current
        pause(0.4)
        assert b.opened == []
    finally:
        b.close()


def test_a_movie_typed_in_the_path_bar_leaves_the_folder_in_the_bar(browser, exp):
    browser.set_root(exp)
    movie = os.path.join(exp, "H1C2", "Conv_zscan_003.zarr")
    browser.path_edit.setText(movie)
    QTest.keyClick(browser.path_edit, Qt.Key_Return)
    assert browser.opened == [movie] and browser.path_edit.text() == exp
    browser.shown_path = movie                                     # the main window opened it
    browser.path_edit.setText(movie.lower())
    QTest.keyClick(browser.path_edit, Qt.Key_Return)
    assert browser.opened == [movie] and browser.path_edit.text() == exp   # not opened again


def test_a_reveal_after_the_user_scrolled_the_list_leaves_it_where_it_is(qapp, tmp_path):
    """The movie shown opened another way into a folder listed slowly (a round left to its
    experiment's load is listed seconds later): meanwhile the user scrolls the list and aims at
    a row. The reveal selects the movie without moving the list, so the click lands on the row
    aimed at and opens it."""
    from PySide6.QtWidgets import QAbstractSlider
    root = tmp_path / "E"
    for r in ("R1", "R2", "R3"):
        (root / r).mkdir(parents=True)
        for i in range(60):
            (root / r / f"m{i:02d}.dax").write_bytes(b"")
    slow_dirs = {str(root / "R3")}

    def lister(path):
        if path in slow_dirs:
            time.sleep(1.0)                   # a round of the NAS listed cold
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.opened = []
    b.open_requested.connect(b.opened.append)
    b.resize(280, 500)
    b.show()
    try:
        b.show_movie(str(root / "R1" / "m00.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m00.dax")
        b.tree.expand(b.model.find(str(root / "R2")))
        assert wait_until(lambda: b.model.rowCount(b.model.find(str(root / "R2"))) == 60)
        b.show_movie(str(root / "R3" / "m30.dax"))    # opened from the menu: R3 lists slowly
        pause(0.1)
        bar = b.tree.verticalScrollBar()
        for _ in range(3):                    # the user scrolls (the scroll bar's arrow) ...
            bar.triggerAction(QAbstractSlider.SliderSingleStepAdd)
        value = bar.value()
        assert value > 0
        aim = b.tree.indexAt(b.tree.viewport().rect().center())     # ... and aims at a movie
        assert aim.data(KIND_ROLE) == DAX
        path, pos = aim.data(PATH_ROLE), b.tree.visualRect(aim).center()
        assert wait_until(lambda: b.tree.currentIndex().data() == "m30.dax", 3)    # the reveal arrives
        pause(0.1)
        assert bar.value() == value
        QTest.mouseClick(b.tree.viewport(), Qt.LeftButton, Qt.NoModifier, pos)
        assert b.opened == [path]
    finally:
        b.close()
