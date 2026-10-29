"""Browsing and switching movies on a slow share (the lab NAS), simulated by SlowShare:
folders listed ahead, listings kept across sessions, movies opened without freezing the
window, and the next and previous movies read ahead."""
import gc
import json
import os
import shutil
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import QModelIndex, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView

import slow_movie
from helpers import FakeMovie, data, settle, wait_until
from slow_movie import NAS_DAX, NAS_SHARE, Link, SlowMovie, SlowShare, round_entries
from stackview import browse, jobs, listing_cache, ui_browser, ui_main
from stackview import hyperstack as hs
from stackview.browse import DIR
from stackview.frame_cache import FrameCache, movie_key
from stackview.listing_cache import ListingCache
from stackview.loader import AHEAD, AHEAD_READS, VIEW, FrameLoader
from stackview.presets import Settings
from stackview.ui_browser import FAILED, LISTED, LISTING, UNLISTED, FileBrowser
from stackview.ui_main import MainWindow

DAX1 = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007")
RANGES = [(1671, 2292), (1248, 2568), (860, 3447)]       # ImageJ's Auto at open of DAX1's channels
SIDECARS = (".inf", ".xml", ".off", ".power")


def pause(seconds):
    wait_until(lambda: False, seconds)


def names(model, parent=QModelIndex()):
    return [model.index(r, 0, parent).data() for r in range(model.rowCount(parent))]


def child(model, name, parent=QModelIndex()):
    return next(model.index(r, 0, parent) for r in range(model.rowCount(parent))
                if model.index(r, 0, parent).data() == name)


class Heartbeat:
    """Longest gap between 2 ms timer ticks: how long the event loop was blocked."""

    def __init__(self):
        self.ticks = []
        self.timer = QTimer()
        self.timer.setInterval(2)
        self.timer.timeout.connect(lambda: self.ticks.append(time.perf_counter()))
        self.timer.start()

    def max_gap(self, until=None):
        """until (time.perf_counter): only the gaps that began before then."""
        ticks = self.ticks if until is None else [t for t in self.ticks if t <= until] + \
            [t for t in self.ticks if t > until][:1]
        return max(np.diff(ticks)) if len(ticks) > 1 else 0.0

    def stop(self):
        self.timer.stop()


@pytest.fixture
def share_folders(monkeypatch):
    """Folders of tmp_path count as on a share: listed ahead, kept in the listing cache."""
    monkeypatch.setattr(ui_browser, "is_slow", lambda path: True)


@pytest.fixture
def not_experiments(monkeypatch):
    """The folders shown are not experiments (as a share root's projects or a project's own
    folders are not: browse.is_experiment), whatever their names: only the folders beside the
    focus are listed ahead, as listings nobody waits for."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)


def rounds(root, n=8, files=0, sub=()):
    """root\\H{i}C{i+1} for i < n, each with `files` empty .dax files and the sub-folders `sub`."""
    for i in range(n):
        d = root / f"H{i}C{i + 1}"
        d.mkdir(parents=True)
        for k in range(files):
            (d / f"Conv_zscan_{k:03d}.dax").write_bytes(b"")
        for s in sub:
            (d / s).mkdir()
    return root


def fovs(folder, count, first=0, sidecars=SIDECARS):
    """count copies of the DAX1 movie (c 3, z 60) as Conv_zscan_NNN in folder (hard links)."""
    folder.mkdir(parents=True, exist_ok=True)
    src = folder.parent / "_src"
    if not src.exists():
        src.mkdir()
        for ext in (".dax",) + SIDECARS:
            shutil.copyfile(DAX1 + ext, src / ("m" + ext))
    out = []
    for k in range(first, first + count):
        base = folder / f"Conv_zscan_{k:03d}"
        for ext in (".dax",) + tuple(sidecars):
            os.link(src / ("m" + ext), str(base) + ext)
        out.append(str(base) + ".dax")
    return out


# ---- the simulation ----------------------------------------------------------------------------
def test_slow_share_is_cold_then_warm(tmp_path):
    """As measured on the lab NAS (2026-10-26): a round folder listed cold takes 0.4-1.0 s (a
    dax round of 1270 entries: ~0.63 s), then ~45 ms; a small folder ~4 ms; a folder's
    modification time 2-3 ms; a file in a round never listed ~25 ms to stat."""
    big = tmp_path / "big"
    big.mkdir()
    for k in range(200):
        (big / f"f{k}.dax").write_bytes(b"")
    share = SlowShare(scale=0.2)
    assert share.cold_delay(str(big)) == pytest.approx(0.35 + 0.22 * 0.2)
    t = time.perf_counter()
    assert len(share.list_folder(str(big))) == 200
    cold = time.perf_counter() - t
    t = time.perf_counter()
    share.list_folder(str(big))
    warm = time.perf_counter() - t
    assert cold >= 0.2 * 0.394 and warm < 0.2 * 0.045 + 0.05
    assert [c for *_, c in share.listings] == [True, False]
    t = time.perf_counter()
    share.wrap_open(lambda p: p)(str(big))
    assert 0.2 * 0.06 <= time.perf_counter() - t and len(share.opens) == 1
    nas = SlowShare(**NAS_SHARE)
    dax, zarr = round_entries(300, "dax"), round_entries(210, "zarr")
    assert len(dax) == 1270 and sum(n.endswith(".dax") for n in dax) == 300 and len(zarr) == 420
    nas.add_folder(str(tmp_path / "r"), dax)
    assert 0.6 <= nas.cold_delay(str(tmp_path / "r")) <= 0.65 and 0.4 <= nas.cold_base + 0.22 * 0.42 <= 1.0
    small = tmp_path / "small"
    small.mkdir()
    assert nas.cold_delay(str(small)) == 0.004 and nas.warm == 0.045
    assert slow_movie.FOLDER_STAT_S == 0.0025 and slow_movie.COLD_STAT_S == 0.025


def test_simulated_experiments_list_as_folders_of_the_nas(tmp_path):
    """SlowShare.experiment: an Experiments folder of real-sized rounds that is not on disk
    (91 dax rounds would be 115 000 files), listed and stat'ed as on the NAS; a round being
    acquired changes its modification time; a round on disk is listed from disk."""
    share = SlowShare(scale=0.05)
    exp = tmp_path / "Experiments"
    (exp / "H2U3").mkdir(parents=True)
    (exp / "H2U3" / "Conv_zscan_000.dax").write_bytes(b"")
    rounds = share.experiment(exp, 91, 300, kind="dax")
    assert [os.path.basename(p) for p in rounds[:3]] == ["H0U1", "H1U2", "H2U3"] and len(rounds) == 91
    assert [n for n, _ in share.list_folder(str(exp))][:3] == ["H0U1", "H1U2", "H2U3"]
    assert len(share.list_folder(str(exp))) == 91 and share.entries(rounds[0]) == 1270
    items = share.list_folder(rounds[0])
    assert len(items) == 300 and items[0] == ("Conv_zscan_000.dax", "dax") == browse.list_folder(str(exp / "H2U3"))[0]
    assert share.list_folder(rounds[2]) == [("Conv_zscan_000.dax", "dax")]          # (on disk)
    assert [c for p, *_, c in share.listings if p == rounds[0]] == [True]
    stamp = share.stamp_folder(rounds[5])
    share.add_entries(rounds[5], ["Conv_zscan_300.dax", "Conv_zscan_300.inf"])     # acquired meanwhile
    assert share.stamp_folder(rounds[5]) != stamp and len(share.list_folder(rounds[5])) == 301
    t = time.perf_counter()
    assert share.stat_file(os.path.join(rounds[7], "Conv_zscan_009.dax")).st_mtime_ns >= 0   # never listed: cold
    with pytest.raises(FileNotFoundError):
        share.stat_file(os.path.join(rounds[7], "Conv_zscan_400.dax"))
    share.stat_file(os.path.join(rounds[0], "Conv_zscan_009.dax"))                  # listed: warm
    assert [c for *_, c in share.file_stats] == [True, True, False] and time.perf_counter() - t >= 0.05 * 0.05


class Checked(FakeMovie):
    """A FakeMovie with a file on the share (path) that can be checked for a change on disk."""

    def __init__(self, frames, path):
        super().__init__(frames, os.path.basename(path))
        self.path = path

    def check_changed(self):
        return False


def test_a_cold_listing_holds_up_every_other_request_to_the_server(tmp_path):
    """As measured on the lab NAS: while a cold listing runs, the server answers nothing
    else from this PC; requests are answered in the order they come; two cold listings at
    once take as long as one after the other."""
    folders = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        for k in range(400):                                   # cold: 1 s, scaled to 0.4 s
            (d / f"f{k}.dax").write_bytes(b"")
        folders.append(str(d))
    share = SlowShare(cold_base=0.0, cold_per_1000=2.5, scale=0.4)
    movie = SlowMovie(Checked([np.zeros((4, 4), np.uint16)] * 4, str(tmp_path / "m.dax")), latency=0.1,
                      link=Link(4, share.server))
    done = {}

    def run(name, fn, delay=0.0):
        time.sleep(delay)
        fn()
        done[name] = time.perf_counter() - t0
    jobs_ = [("read before", movie.frame, 0.0, 0), ("listing a", share.list_folder, 0.02, folders[0]),
             ("listing b", share.list_folder, 0.04, folders[1]), ("read after", movie.frame, 0.06, 1),
             ("stat after", movie.check_changed, 0.06, None),
             ("metadata after", share.wrap_open(lambda p: p), 0.06, "m.dax")]
    t0 = time.perf_counter()
    threads = [threading.Thread(target=run, args=(name, (lambda f=fn, a=arg: f() if a is None else f(a)), d))
               for name, fn, d, arg in jobs_]
    for th in threads:
        th.start()
    for th in threads:
        th.join(10)
    assert 0.09 <= done["read before"] < 0.2                   # came first: answered first
    assert 0.5 <= done["listing a"] < 0.65                     # after it, alone: 0.4 s
    assert 0.9 <= done["listing b"] < 1.1                      # one after the other
    for name in ("read after", "stat after", "metadata after"):
        assert done[name] >= done["listing b"], (name, done)   # held up until both ended
    assert 1.0 <= done["read after"] < 1.2 and len(share.server.blocks) == 2


# ---- listing ahead -----------------------------------------------------------------------------
def test_the_rounds_beside_the_one_shown_are_listed_ahead_one_at_a_time_the_next_first(qapp, tmp_path, share_folders, not_experiments):
    """Only the rounds beside the focus (a cold listing holds the NAS up for seconds and
    cannot be stopped): the next one first, then the one before; more as the focus moves."""
    exp = rounds(tmp_path / "Exp", 8, files=120)       # cold: 0.3 s each, scaled
    share = SlowShare(scale=0.5)
    b = FileBrowser(lister=share.list_folder)
    b.show()

    def listed():
        return [os.path.basename(p) for p, *_ in sorted(share.listings, key=lambda x: x[1])]
    try:
        b.show_movie(str(exp / "H3C4" / "Conv_zscan_007.dax"))     # the movie shown: in round 4
        assert wait_until(lambda: len(share.listings) == 4, 10)
        pause(0.5)
        assert listed() == ["Exp", "H3C4", "H4C5", "H2C3"]   # nearest first, and no further
        assert max(share.peak.values()) == 1                   # one at a time (two are no faster on the NAS)
        m = b.model
        h4 = child(m, "H4C5")
        assert m.node(h4).state == LISTED and m.rowCount(h4) == 120    # listed ahead, not shown
        b.tree.expand(h4)
        assert m.rowCount(h4) == 120 and b.tree.isExpanded(h4)       # at once
        assert wait_until(lambda: m.node(h4).fresh, 2)        # and listed again (warm) for the user
        assert wait_until(lambda: "H5C6" in listed(), 5)      # the focus moved on: the next round ahead
        b.tree.setCurrentIndex(m.index(3, 0, h4))
        pause(0.5)
        assert sorted(listed()) == ["Exp", "H2C3", "H3C4", "H4C5", "H4C5", "H5C6"]
        assert all(m.node(child(m, f"H{i}C{i + 1}")).state == UNLISTED for i in (0, 1, 6, 7))
    finally:
        b.close()


def test_a_listing_asked_for_never_waits_for_listings_ahead(qapp, tmp_path, share_folders, not_experiments):
    exp = rounds(tmp_path / "Exp", 6, files=2)
    gate = threading.Event()
    calls = []

    def lister(path):
        calls.append(os.path.basename(path))
        if os.path.basename(path) == "H0C1":
            gate.wait(10)                                      # a cold listing still running
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.show()
    try:
        b.set_root(str(exp))
        m = b.model
        assert wait_until(lambda: m.rowCount() == 6 and calls[1:] == ["H0C1"])
        pause(0.2)
        assert len(calls) == 2                                # one ahead at a time per server: the other waits
        assert m.node(child(m, "H1C2")).state == LISTING
        h4 = child(m, "H4C5")
        b.tree.expand(h4)                                     # the user's: goes at once
        assert wait_until(lambda: m.rowCount(h4) == 2, 2)
        assert m.node(h4).fresh and calls[2] == "H4C5"
        h5 = child(m, "H5C6")                                 # the rounds beside it are listed ahead now,
        assert m.node(h5).state == LISTING and m.node(child(m, "H3C4")).state == LISTING
        assert m.node(child(m, "H1C2")).state == UNLISTED    # not those beside the top any more
        b.tree.expand(h5)                                     # waiting to be listed ahead: the user's now, at once
        assert wait_until(lambda: m.node(h5).state == LISTED, 2) and m.node(h5).fresh
        assert m.node(child(m, "H0C1")).state == LISTING     # (the listing ahead still runs)
        gate.set()
        assert wait_until(lambda: m.node(child(m, "H3C4")).state == LISTED, 5)
        pause(0.2)
        assert calls.count("H5C6") == 1 and "H1C2" not in calls and "H2C3" not in calls
    finally:
        gate.set()
        b.close()


def test_listing_ahead_goes_one_level_down_only(qapp, tmp_path, share_folders, not_experiments):
    exp = rounds(tmp_path / "Exp", 3, sub=("deeper",))
    calls = []
    b = FileBrowser(lister=lambda p: calls.append(p) or browse.list_folder(p))
    b.show()
    try:
        b.set_root(str(exp))
        assert wait_until(lambda: len(calls) == 3)            # the root and its first 2 rounds (no focus)
        pause(0.2)
        assert not any(p.endswith("deeper") for p in calls)   # the rounds' sub-folders: not listed
        m = b.model
        b.tree.expand(child(m, "H1C2"))                      # expanded: its sub-folders are listed ahead
        assert wait_until(lambda: any(p.endswith(os.path.join("H1C2", "deeper")) for p in calls), 2)
        pause(0.2)
        assert sum(p.endswith("deeper") for p in calls) == 1
    finally:
        b.close()


def test_a_local_disk_is_not_listed_ahead(qapp, tmp_path):
    exp = rounds(tmp_path / "Exp", 3)
    calls = []
    b = FileBrowser(lister=lambda p: calls.append(p) or browse.list_folder(p))
    try:
        b.set_root(str(exp))
        assert wait_until(lambda: b.model.rowCount() == 3)
        pause(0.2)
        assert calls == [str(exp)] and b.model.canFetchMore(b.model.index(0, 0))
        assert not os.path.exists(ListingCache().path) or ListingCache().get(str(exp)) is None
    finally:
        b.close()


def test_listings_ahead_wait_until_the_user_pauses(qapp, tmp_path, share_folders, not_experiments, monkeypatch):
    """A listing ahead that began cannot be stopped, and the share answers nothing else
    meanwhile: none begins until USER_QUIET_S after the user did something (here: a listing
    of theirs ended, an expand, a key in the tree), when a click of theirs may come next."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 0.6)
    exp = rounds(tmp_path / "Exp", 6, files=2)
    log = []

    def lister(path):
        start = time.perf_counter()
        try:
            return browse.list_folder(path)
        finally:
            log.append((os.path.basename(path), start, time.perf_counter()))
    b = FileBrowser(lister=lister)
    b.show()
    try:
        b.set_root(str(exp))                                   # the user's listing: then a pause
        assert wait_until(lambda: len(log) == 3, 5)
        assert [n for n, *_ in log] == ["Exp", "H0C1", "H1C2"] and log[1][1] - log[0][2] >= 0.55
        m = b.model
        b.tree.expand(child(m, "H4C5"))                        # the user's again: the rounds beside it
        assert wait_until(lambda: len(log) == 6, 5)            # are listed ahead only after a pause
        assert [n for n, *_ in log[3:]] == ["H4C5", "H5C6", "H3C4"] and log[4][1] - log[3][2] >= 0.55
        pause(0.7)
        here = jobs.server(str(exp))
        assert jobs.gate.wait(here) < 0.5
        b.tree.setFocus()
        QTest.keyClick(b.tree, Qt.Key_Down)                    # a key in the tree, a click: the same
        assert jobs.gate.wait(here) > 0.5
        pause(0.7)
        QTest.mouseClick(b.tree.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
        assert jobs.gate.wait(here) > 0.5
    finally:
        b.close()


def shipped(module):
    """A fresh copy of a module without relative imports (jobs), with the app's own times
    (conftest sets them to 0 for the tests)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"shipped_{module.__name__.rsplit('.', 1)[-1]}", module.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    return fresh


def test_with_the_apps_own_times_no_listing_nobody_waits_for_starts_soon_after_the_user_or_the_reads():
    """A cold round listing holds the NAS up for 0.4-1 s and cannot be stopped. With the app's
    own times none starts 6 s after the last read of the movie shown (the movie in memory, the
    user looking at it: with 5 s, a click 5-10 s after it was read waited 2-3 s), nor 6 s after
    the user did something or the window opened, nor within a minute of a stackctl command
    (the next one comes typed to Claude, idle in the window meanwhile)."""
    import ast
    app = shipped(jobs)
    gate = app.Gate()

    class Reads:
        when = time.monotonic() - 6.0

        def servers(self):
            return ["\\\\nas"]

        def activity(self, server):
            return False, self.when
    reads = Reads()
    gate.add(reads)
    assert gate.wait("\\\\nas") > 20
    reads.when = time.monotonic() - 3600
    assert gate.wait("\\\\nas") == 0                            # (long after: one may start)
    gate.user_active()
    assert gate.wait("\\\\nas") > 20
    gate.user_active(remote=True)
    assert gate.wait("\\\\nas") > 50
    tree = ast.parse(open(ui_main.__file__, encoding="utf-8").read())
    times = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
             for t in n.targets if isinstance(t, ast.Name)}
    assert times["START_QUIET_S"] >= app.USER_QUIET_S


def test_rounds_whose_listing_is_kept_are_not_listed_ahead(qapp, tmp_path, share_folders, not_experiments, monkeypatch):
    """A round whose last listing is in listings3.json shows it at once when expanded (and is
    checked then: unchanged since, it is not listed at all): listing it ahead would only hold
    the share up once more."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 0.5)
    exp = rounds(tmp_path / "Exp", 6, files=3)
    cache = ListingCache()
    for name in ("H2C3", "H3C4"):                               # listed in an earlier session
        cache.put(str(exp / name), browse.list_folder(str(exp / name)), browse.folder_stamp(str(exp / name)))
    calls = []
    b = FileBrowser(lister=lambda p: calls.append(os.path.basename(p)) or browse.list_folder(p), cache=cache)
    b.show()
    try:
        b.set_root(str(exp))
        m = b.model
        assert wait_until(lambda: m.root.fresh)
        b.show_movie(str(exp / "H2C3" / "Conv_zscan_001.dax"), hold=True)    # opened: H3C4 next, H1C2 before
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_001.dax", 1)   # from the cache
        assert wait_until(lambda: "H1C2" in calls, 3)
        pause(0.5)
        assert sorted(calls) == ["Exp", "H1C2"]                 # (H2C3: checked, unchanged)
        assert m.node(child(m, "H2C3")).state == LISTED and m.node(child(m, "H2C3")).fresh
        h3 = child(m, "H3C4")
        assert m.node(h3).state == UNLISTED
        b.tree.expand(h3)
        assert m.rowCount(h3) == 3 and m.node(h3).state == LISTING     # at once, from the cache,
        assert wait_until(lambda: m.node(h3).state == LISTED, 3) and m.node(h3).fresh   # then checked: unchanged
        pause(0.3)
        assert calls.count("H3C4") == 0
    finally:
        b.close()


@pytest.mark.parametrize("changed", [False, True])
def test_a_folder_a_reveal_shows_is_checked_and_not_listed_when_the_focus_moves_away(
        qapp, tmp_path, share_folders, not_experiments, monkeypatch, changed):
    """A folder waiting to be listed ahead (here: marked by F5) that a reveal then shows is
    checked (its modification time): unchanged, its rows are its entries; changed, it is
    listed once the movie's image is drawn (here: REVEAL_HOLD_S), also with the focus away (it
    holds the movie shown), once. Nor is it listed at once, cold, when rows come in another
    folder (the view asks every folder expanded for its rows again), holding the share up for
    the next click."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 2.0)
    monkeypatch.setattr(ui_browser, "REVEAL_HOLD_S", 1.0)
    exp = rounds(tmp_path / "Exp", 8, files=3)
    calls = []
    b = FileBrowser(lister=lambda p: calls.append(os.path.basename(p)) or browse.list_folder(p))
    b.show()
    try:
        b.set_root(str(exp))
        m = b.model
        assert wait_until(lambda: m.root.fresh)
        h1 = child(m, "H1C2")
        b.tree.expand(h1)
        assert wait_until(lambda: m.node(h1).fresh)
        b.tree.collapse(h1)
        b.refresh()                                             # closed: listed again when needed (ahead)
        assert wait_until(lambda: m.node(h1).state == LISTING and m.node(h1).job.ahead, 2)
        if changed:
            time.sleep(0.02)
            (exp / "H1C2" / "Conv_zscan_003.dax").write_bytes(b"")     # recorded since
        b.show_movie(str(exp / "H1C2" / "Conv_zscan_001.dax"), hold=True)
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_001.dax", 2) and b.tree.isExpanded(h1)
        n = len(calls)
        if not changed:
            assert wait_until(lambda: m.node(h1).state == LISTED and m.node(h1).fresh, 2)   # checked: no listing
        else:
            assert wait_until(lambda: m.node(h1).job is not None and m.node(h1).job.relist, 2)   # held
        h6 = child(m, "H6C7")
        b.tree.expand(h6)                                       # the user looks far away: its rows come ...
        assert wait_until(lambda: m.rowCount(h6) == 3, 2)
        pause(1.5)
        if not changed:
            assert calls[n:] == ["H6C7"]                        # ... and H1C2 is not listed for that
            assert m.node(h1).state == LISTED and m.rowCount(h1) == 3
        else:                                                   # (once, REVEAL_HOLD_S after the reveal)
            assert sorted(calls[n:]) == ["H1C2", "H6C7"] and m.rowCount(h1) == 4 and m.node(h1).fresh
    finally:
        b.close()


def test_rounds_out_of_date_that_the_focus_left_are_not_listed_later(qapp, tmp_path, share_folders, not_experiments, monkeypatch):
    """Rounds expanded from the listing cache and found changed since (or kept by an older
    StackView, without their modification time) are listed while the focus is in them, once
    REVEAL_HOLD_S passed (or the image of a movie opened there is drawn): expanding eight one
    after the other lists only the last one, and none is left to be listed when the user goes
    idle (each cold round holds the NAS up for seconds). The focus coming back lists one."""
    monkeypatch.setattr(ui_browser, "REVEAL_HOLD_S", 0.6)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 0.3)
    exp = rounds(tmp_path / "Exp", 8, files=3)
    cache = ListingCache(str(tmp_path / "cache"))
    for i in range(8):                                          # kept without their modification time
        d = str(exp / f"H{i}C{i + 1}")
        cache.put(d, browse.list_folder(d))
    calls = []
    b = FileBrowser(lister=lambda p: calls.append(os.path.basename(p)) or browse.list_folder(p), cache=cache)
    b.show()
    try:
        b.set_root(str(exp))
        m = b.model
        assert wait_until(lambda: m.root.fresh)
        for i in range(8):
            b.tree.expand(child(m, f"H{i}C{i + 1}"))
            pause(0.15)
        pause(2.5)                                              # then idle
        assert calls == ["Exp", "H7C8"], calls
        assert all(m.node(child(m, f"H{i}C{i + 1}")).unsure for i in range(7)) and m.node(child(m, "H7C8")).fresh
        h2 = child(m, "H2C3")
        b.tree.setCurrentIndex(m.index(0, 0, h2))               # the focus comes back to one
        assert wait_until(lambda: "H2C3" in calls, 2) and wait_until(lambda: m.node(h2).fresh, 2)
        pause(0.3)
        assert calls == ["Exp", "H7C8", "H2C3"]
    finally:
        b.close()


def test_an_idle_window_does_not_rewrite_its_gate_file(tmp_path, monkeypatch):
    """A process's gate file holds wall-clock times (when its calm and the quiet after its
    reads end): it holds by itself, so it is written when it changes, not rewritten while the
    user only looks at a movie in memory (4-5 writes a second cost an idle window ~2% CPU).
    While reads run, it is rewritten every HEARTBEAT_S: the others take such a state not
    rewritten for STALE_S as left by a process that ended, but one of times only as it says."""
    writes = []
    real = jobs._write
    cfg = str(tmp_path / "cfg")
    mine = os.path.join(cfg, "gate", f"{os.getpid()}.json")

    def write(path, obj):                                       # (this gate's: not the app's of earlier tests)
        if os.path.normcase(path) == os.path.normcase(mine):
            writes.append(dict(obj))
        real(path, obj)
    monkeypatch.setattr(jobs, "_write", write)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)

    class Reads:
        busy, when = False, 0.0

        def servers(self):
            return ["\\\\nas"]

        def activity(self, server):
            return self.busy, self.when
    reads = Reads()
    g = jobs.Gate()
    g.add(reads)
    assert g.share(cfg)
    try:
        g.user_active()                                         # a click: a calm of 30 s
        time.sleep(1.5)
        assert len(writes) == 1 and os.path.exists(mine)
        reads.busy, reads.when = True, time.monotonic()        # reads run: rewritten (heartbeat)
        g.poke()
        time.sleep(2.6)
        n = len(writes)
        assert 3 <= n <= 6, writes
        reads.busy, reads.when = False, time.monotonic()       # they end: once more, then nothing
        g.poke()
        time.sleep(1.5)
        assert len(writes) == n + 1
        os.utime(mine, (time.time() - 10, time.time() - 10))
        other = jobs.Gate()
        assert other._read_others(os.path.dirname(mine), "") != []      # times only: still counts
        with open(mine, "w") as f:
            json.dump({**writes[-2], "servers": {"\\\\nas": [True, time.time()]}}, f)
        os.utime(mine, (time.time() - 10, time.time() - 10))
        assert other._read_others(os.path.dirname(mine), "") == []      # reads that ended with their process
    finally:
        g.unshare(every=True)


def test_a_closed_browser_lists_nothing_more(qapp, tmp_path, share_folders):
    exp = rounds(tmp_path / "Exp", 6)
    stuck = threading.Event()
    calls = []

    def lister(path):
        calls.append(os.path.basename(path))
        if os.path.basename(path) == "H0C1":
            stuck.wait(10)                                     # a listing ahead running when it closes
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.show()
    try:
        b.set_root(str(exp))
        m = b.model
        assert wait_until(lambda: calls == ["Exp", "H0C1"] and m.node(child(m, "H1C2")).state == LISTING)
    finally:
        b.close()                                              # H1C2 waits to be listed ahead: dropped
        stuck.set()
    pause(0.5)
    assert calls == ["Exp", "H0C1"]


def test_another_root_or_a_failing_share_stops_listing_ahead(qapp, tmp_path, share_folders):
    a, other = rounds(tmp_path / "A", 6), rounds(tmp_path / "B", 2)
    gate = threading.Event()
    calls = []

    def lister(path):
        calls.append(path)
        if os.path.dirname(path) == str(a):
            gate.wait(10)
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    try:
        b.set_root(str(a))
        assert wait_until(lambda: len(calls) == 2)            # the root, then one ahead (stuck)
        threads = len(ui_browser._pool.threads)
        b.set_root(str(other))                                 # the 5 waiting are dropped
        assert wait_until(lambda: b.model.rowCount() == 2)
        gate.set()
        assert wait_until(lambda: b.model.node(b.model.index(1, 0)).state == LISTED, 3)
        pause(0.3)
        assert not any(os.path.dirname(p) == str(a) for p in calls[2:])
        assert len(ui_browser._pool.threads) <= max(threads, ui_browser.LIST_THREADS) + 1
    finally:
        gate.set()
        b.close()
    c = rounds(tmp_path / "C", 6)
    calls.clear()
    down = threading.Event()
    down.set()

    def failing(path):
        calls.append(os.path.basename(path))
        if path != str(c) and down.is_set():                   # the share stops answering after its root
            time.sleep(0.05)
            raise OSError(64, "The specified network name is no longer available")
        if path != str(c):
            time.sleep(0.1)
        return browse.list_folder(path)
    b = FileBrowser(lister=failing)
    b.show()
    try:
        b.set_root(str(c))
        assert wait_until(lambda: "H1C2" in calls)
        pause(0.4)
        m = b.model
        assert calls[0] == "C" and set(calls[1:3]) == {"H0C1", "H1C2"}
        assert len(calls) <= 5                                # two failed in a row: stopped (2 more may have begun)
        n = len(calls)
        pause(0.3)
        assert len(calls) == n
        rows = [child(m, f"H{i}C{i + 1}") for i in range(6)]
        assert all(m.node(r).state == UNLISTED for r in rows) and b.note.isHidden()   # quietly: listed when expanded
        down.clear()
        b.tree.expand(rows[5])                                 # the user's listings still go, and once one
        assert wait_until(lambda: m.node(rows[5]).state == LISTED, 2)     # works there, so do listings ahead
        assert wait_until(lambda: all(m.node(r).state == LISTED for r in rows[3:]), 3)    # (beside it)
    finally:
        b.close()


def test_one_folder_that_fails_to_list_ahead_does_not_stop_the_others(qapp, tmp_path, share_folders, not_experiments, monkeypatch):
    monkeypatch.setattr(ui_browser, "AHEAD_FOLDERS", 8)      # (every round, to see the order)
    c = rounds(tmp_path / "C", 8)
    calls, once = [], {"H2C3"}

    def lister(path):
        name = os.path.basename(path)
        calls.append(name)
        if name == "H1C2":
            raise PermissionError(13, "Access is denied")      # that folder only
        if name in once:                                       # one transient error of the share
            once.discard(name)
            raise OSError(64, "The specified network name is no longer available")
        if path != str(c):
            time.sleep(0.05)
        return browse.list_folder(path)
    b = FileBrowser(lister=lister)
    b.show()
    try:
        b.set_root(str(c))
        m = b.model
        rows = [child(m, f"H{i}C{i + 1}") for i in range(8)] if wait_until(lambda: m.rowCount() == 8) else []
        assert wait_until(lambda: all(m.node(r).state == LISTED for k, r in enumerate(rows) if k != 1), 5)
        assert m.node(rows[1]).state == UNLISTED and calls.count("H1C2") == 1     # skipped, not tried again
        assert calls.count("H2C3") == 2 and calls.index("H7C8") < len(calls) - 1 - calls[::-1].index("H2C3")
        b.tree.expand(rows[1])                                 # (tried again after the others) ...
        assert wait_until(lambda: m.node(rows[1]).state == FAILED, 2)             # the user's listing says why
        assert m.data(rows[1], int(Qt.ToolTipRole)) == "Access is denied"
    finally:
        b.close()


# ---- the user's reads first: listings nobody waits for wait for a server without reads ------------
def test_servers():
    assert jobs.server("\\\\192.0.2.10\\Lab_NAS_8\\x\\y.zarr") == "\\\\192.0.2.10"
    assert jobs.server("\\\\192.0.2.10\\Lab_NAS_6") == jobs.server("//192.0.2.10/lab_nas_8/x")
    assert jobs.server("\\\\?\\UNC\\Server\\share\\x") == "\\\\server"
    assert jobs.server("D:\\data\\x.dax") == "d:" and jobs.server("") == "" and jobs.server("\\\\?\\C:\\x") == "\\\\?\\c:"


def test_listings_nobody_waits_for_start_only_when_the_server_has_no_reads(qapp, tmp_path, share_folders, monkeypatch):
    """... nor for a while after (the movie shown is in memory: the user may move on now)."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 0.8)
    exp = rounds(tmp_path / "Exp", 4)
    (exp / "Conv_zscan_000.dax").write_bytes(b"")             # (movies: a folder slow to list on the NAS)
    cached = ListingCache()                                    # the root, listed in an earlier session
    cached.put(str(exp), browse.list_folder(str(exp)))
    calls = []

    def lister(path):
        calls.append((os.path.basename(path), time.perf_counter()))
        time.sleep(0.05)
        return browse.list_folder(path)
    shown = SlowMovie(Checked([np.zeros((8, 8), np.uint16)] * 40, str(tmp_path / "m.dax")), latency=0.05)
    loader = FrameLoader(FrameCache(budget=2**30), workers=4)
    b = FileBrowser(lister=lister, cache=cached)
    b.show()
    try:
        loader.prefetch(shown, range(40))                      # the movie shown is read (3 at a time: ~0.7 s)
        b.restore_root(str(exp))                               # the root remembered: shown from the cache ...
        m = b.model
        assert names(m)[:4] == ["H0C1", "H1C2", "H2C3", "H3C4"] and calls == []    # ... not listed meanwhile
        b.tree.expand(child(m, "H2C3"))                        # the user's own listings go at once
        assert wait_until(lambda: [n for n, _ in calls] == ["H2C3"], 1)
        assert wait_until(lambda: not loader.busy(), 5)
        last_read = max(end for _, _, end in shown.log)
        assert wait_until(lambda: len(calls) == 4, 5)          # then the root, then the rounds beside H2C3
        assert [n for n, _ in calls] == ["H2C3", "Exp", "H3C4", "H1C2"]
        assert calls[1][1] >= last_read + 0.8 - 0.02           # once the server had no reads for USER_QUIET_S
        assert all(t1 - t0 >= 0.05 for (_, t0), (_, t1) in zip(calls[1:], calls[2:]))   # one at a time
    finally:
        b.close()
        loader.shutdown()


def test_no_listing_nobody_waits_for_just_after_the_window_opens(qapp, tmp_path, share_folders, not_experiments, monkeypatch):
    """The first movie (clicked, or sent by stackctl right after it started StackView) gets
    the share first: the root remembered is shown from the listing cache once the window is
    drawn (and listed again at once: a few folders list in ms), its folders are listed ahead
    only START_QUIET_S after the window opened."""
    monkeypatch.setattr(ui_main, "START_QUIET_S", 1.0)
    exp = rounds(tmp_path / "Exp", 3)
    cache = ListingCache()
    cache.put(str(exp), browse.list_folder(str(exp)))
    assert cache.save()
    settings = Settings()
    settings.set_browser_root(str(exp))
    calls = []
    monkeypatch.setattr(ui_main, "FileBrowser", lambda *a, **k: FileBrowser(
        lister=lambda p: calls.append((os.path.basename(p), time.perf_counter())) or browse.list_folder(p)))
    t = time.perf_counter()
    w = MainWindow(settings)
    cached = []
    w.browser.model.rowsInserted.connect(lambda *a: cached.append(w.browser.model.root.state))
    try:
        assert names(w.browser.model) == [] and w.browser.path_edit.text() == str(exp)  # (the cache: once drawn)
        w.show()
        assert wait_until(lambda: names(w.browser.model) == ["H0C1", "H1C2", "H2C3"], 1)
        assert cached[:1] == [LISTING]                              # from the cache (its listing to come)
        assert wait_until(lambda: len(calls) == 3, 5)
        assert calls[0][0] == "Exp" and calls[0][1] - t < 0.5
        assert all(c[1] - t >= 0.95 for c in calls[1:])
    finally:
        w.close()


def test_the_root_remembered_is_listed_again_at_once_when_it_is_a_few_folders(qapp, tmp_path, share_folders, not_experiments):
    """A share root, a project, Experiments: a few folders, listed in ms even cold. The one
    remembered from the last session is listed again at once (a round recorded since shows),
    not once nothing is read (as a folder of movies is: see above)."""
    exp = rounds(tmp_path / "Exp", 3)
    cached = ListingCache()
    cached.put(str(exp), browse.list_folder(str(exp)))
    (exp / "H3C4").mkdir()                                     # recorded since the last session
    shown = SlowMovie(Checked([np.zeros((8, 8), np.uint16)] * 60, str(tmp_path / "m.dax")), latency=0.05)
    loader = FrameLoader(FrameCache(budget=2**30), workers=4)
    b = FileBrowser(cache=cached)
    b.show()
    try:
        loader.prefetch(shown, range(60))                      # the movie shown is read (~0.8 s) ...
        jobs.gate.calm(5.0)                                    # ... in the calm after the window opened
        b.restore_root(str(exp))
        m = b.model
        assert names(m) == ["H0C1", "H1C2", "H2C3"]            # from the cache, then at once:
        assert wait_until(lambda: names(m) == ["H0C1", "H1C2", "H2C3", "H3C4"], 1)
        assert loader.busy()
        assert all(m.node(child(m, f"H{i}C{i + 1}")).state != LISTED for i in range(4))     # (not ahead yet)
    finally:
        b.close()
        loader.shutdown()


GATE_CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from stackview import jobs
busy_s, listing_s = float(sys.argv[3]), float(sys.argv[4])


class Reads:
    until = time.monotonic() + busy_s
    def servers(self):
        return ["\\nas"]
    def activity(self, server):
        now = time.monotonic()
        return now < self.until, min(now, self.until)


reads = Reads()
jobs.gate.add(reads)
jobs.gate.share(sys.argv[2])
jobs.gate.poke()
print("reading", flush=True)
time.sleep(busy_s + jobs.QUIET_S)
assert jobs.gate._begin_listing("\\nas")                    # a listing ahead of its own
print("listing", flush=True)
time.sleep(listing_s)
jobs.gate._end_listing("\\nas")
print("done", flush=True)
time.sleep(2.0)
"""


def test_the_gate_covers_the_users_other_windows(tmp_path):
    """Another StackView process of the user (the same settings folder: one NAS connection
    for both) reading from a server holds this one's listings nobody waits for back there,
    and while it lists there itself, this one does not: its listing waits for the other's to
    end (LOCK_WAIT_S at most, then it is asked again later)."""
    import subprocess
    import sys
    cfg = str(tmp_path / "cfg")
    here = jobs.Gate()
    here.share(cfg)
    app = os.path.dirname(os.path.dirname(os.path.abspath(jobs.__file__)))
    other = subprocess.Popen([sys.executable, "-B", "-c", GATE_CHILD, app, cfg, "1.5", str(jobs.LOCK_WAIT_S + 1.0)],
                             stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "reading"
        pause(0.4)
        assert wait_until(lambda: here.wait("\\nas") > 0 and here._others[1], 2)     # its reads hold it back
        assert here.wait("\\elsewhere") == 0                 # (only there)
        t = time.monotonic()
        assert other.stdout.readline().strip() == "listing"
        assert time.monotonic() - t > 0.8 and here.wait("\\nas") > 0
        t = time.monotonic()
        assert not here._begin_listing("\\nas")              # one listing nobody waits for at a time:
        assert time.monotonic() - t >= jobs.LOCK_WAIT_S - 0.05  # (waited for the other's to end, in vain)
        assert other.stdout.readline().strip() == "done"
        assert wait_until(lambda: here.wait("\\nas") == 0, 3)
        assert here._begin_listing("\\nas")
        here._end_listing("\\nas")
    finally:
        other.kill()
        other.wait(5)
    unrelated = jobs.Gate()                                     # another settings folder (a test): not shared
    unrelated.share(str(tmp_path / "cfg2"))
    assert unrelated.wait("\\nas") in (0, jobs.POLL_S) and wait_until(lambda: unrelated.wait("\\nas") == 0, 2)


def test_a_window_closed_leaves_no_file_in_the_gate_folder(qapp, monkeypatch):
    """A window's process keeps a small file in gate\\ beside settings.json while it reads or
    the user acts in it; StackView ends (os._exit) right after its window closes, so closing
    the process's last window removes it. One left by a process that was killed is removed by
    the next window, once a minute old."""
    monkeypatch.setattr(jobs.gate, "_users", 0, raising=False)    # (windows earlier tests left open)
    settings = Settings()
    folder = os.path.join(os.path.dirname(settings.path), "gate")
    os.makedirs(folder, exist_ok=True)
    killed, running = os.path.join(folder, "999999.json"), os.path.join(folder, "999998.json")
    for path in (killed, running):
        with open(path, "w") as f:
            f.write("{}")
    os.utime(killed, (time.time() - 120, time.time() - 120))
    mine = os.path.join(folder, f"{os.getpid()}.json")
    w = MainWindow(settings)
    try:
        w.show()
        jobs.gate.calm(5.0)                                     # (the user did something)
        assert wait_until(lambda: os.path.exists(mine), 3)
    finally:
        w.close()
    assert not os.path.exists(mine)
    pause(0.5)
    assert not os.path.exists(mine)                             # nor written again
    assert not os.path.exists(killed) and os.path.exists(running)


def test_the_loader_says_where_it_reads(qapp, tmp_path):
    here, other = jobs.server(str(tmp_path)), "\\\\elsewhere"
    gate = threading.Event()

    class Held(Checked):
        def frame(self, i):
            gate.wait(5)
            return super().frame(i)
    movie = Held([np.zeros((8, 8), np.uint16)] * 6, str(tmp_path / "m.dax"))
    loader = FrameLoader(FrameCache(budget=2**30), workers=4)
    try:
        assert loader.activity(here) == (False, 0.0, 0.0)
        t = time.monotonic()
        req = loader.request(movie, [0, 1], lambda r: None)    # asked for and being read
        busy, when, light = loader.activity(here)
        assert busy and when >= t - 0.02 and light == 0.0 and loader.activity(other)[0] is False
        gate.set()
        assert wait_until(lambda: (loader.deliver(), req.done)[1], 5)
        assert loader.activity(here)[0] is False
        loader.prefetch(movie, range(6))                       # a prefetch still to read: reads to come
        assert loader.activity(here)[0] is True
        assert wait_until(lambda: not loader.busy(), 5) and loader.activity(here)[0] is False
        assert loader.activity(here)[1] >= time.monotonic() - 1
    finally:
        gate.set()
        loader.shutdown()
    assert loader.activity(here) == (False, 0.0, 0.0) and loader not in jobs.gate._sources


def test_reads_ahead_and_checks_say_nothing_of_what_the_user_does_next(qapp, tmp_path, monkeypatch):
    """The planes of a neighbour read ahead, a check of the movie shown for a change on disk
    (made at every step through z) and a prefetch plan of frames all in memory: only the
    gate's light time (QUIET_S after them), not the one it waits USER_QUIET_S after."""
    here = jobs.server(str(tmp_path))
    movie = Checked([np.zeros((8, 8), np.uint16)] * 6, str(tmp_path / "m.dax"))
    loader = FrameLoader(FrameCache(budget=2**30), workers=4)
    try:
        req = loader.request(movie, [0, 1, 2, 3, 4, 5], lambda r: None)
        assert wait_until(lambda: (loader.deliver(), req.done)[1], 5) and wait_until(lambda: not loader.busy(), 5)
        when = loader.activity(here)[1]
        pause(0.05)
        t = time.monotonic()
        loader.check(movie)
        loader.prefetch(movie, range(6))                       # (all in memory: nothing to read)
        other = Checked([np.ones((8, 8), np.uint16)] * 6, str(tmp_path / "n.dax"))
        ahead = loader.request(other, [0, 1], lambda r: None, AHEAD)
        assert wait_until(lambda: (loader.deliver(), ahead.done)[1], 5) and wait_until(lambda: not loader.busy(), 5)
        busy, when2, light = loader.activity(here)
        assert not busy and when2 == when and light >= t
        gate = jobs.Gate()
        gate.add(loader)
        monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
        assert gate.wait(here) > 20                            # (the movie's own reads: 30 s)
        loader._touched[here] -= 60                            # long ago: the light reads only count
        assert gate.wait(here) <= jobs.QUIET_S and wait_until(lambda: gate.wait(here) == 0, 2)
    finally:
        loader.shutdown()



def test_listings_are_kept_across_sessions_and_updated_in_place(qapp, tmp_path, share_folders):
    exp = rounds(tmp_path / "Exp", 2, files=40)
    b = FileBrowser()
    b.set_root(str(exp))
    m = b.model
    assert wait_until(lambda: m.rowCount() == 2 and all(m.rowCount(m.index(i, 0)) == 40 for i in range(2)))
    b.save_listings()
    b.close()
    # the next session, on a share slow to answer: what was listed last shows at once
    (exp / "H1C2" / "Conv_zscan_001.dax").unlink()
    (exp / "H1C2" / "Conv_zscan_100.dax").write_bytes(b"")
    (exp / "H0C0").mkdir()                                      # a new round, listed first
    gate = threading.Event()
    b = FileBrowser(lister=lambda p: gate.wait(10) and browse.list_folder(p))
    b.opened = []
    b.open_requested.connect(b.opened.append)
    b.resize(280, 300)
    b.show()
    try:
        b.set_root(str(exp))
        m = b.model
        assert names(m) == ["H0C1", "H1C2"]                    # from the cache, nothing listed yet
        h1 = child(m, "H1C2")
        b.tree.expand(h1)
        assert m.rowCount(h1) == 40 and m.node(h1).state == LISTING
        b.tree.setCurrentIndex(m.index(20, 0, h1))
        b.tree.scrollTo(m.index(10, 0, h1), QAbstractItemView.PositionAtTop)
        top = b.tree.indexAt(QPoint(1, 1)).data()
        assert top == "Conv_zscan_010.dax"
        gate.set()                                             # the new listings come in
        assert wait_until(lambda: names(m) == ["H0C0", "H0C1", "H1C2"] and m.node(child(m, "H1C2")).state == LISTED, 5)
        h1 = child(m, "H1C2")
        assert wait_until(lambda: "Conv_zscan_100.dax" in names(m, h1), 5)
        assert len(names(m, h1)) == 40 and "Conv_zscan_001.dax" not in names(m, h1)
        assert b.tree.isExpanded(h1) and b.tree.currentIndex().data() == "Conv_zscan_020.dax"
        assert b.tree.indexAt(QPoint(1, 1)).data() == top    # the list did not move
        pause(0.3)
        assert b.opened == []
    finally:
        gate.set()
        b.close()


def test_the_listing_cache_is_bounded_merged_and_ignores_bad_files(tmp_path, monkeypatch):
    monkeypatch.setattr(listing_cache, "MAX_FOLDERS", 3)
    d = tmp_path / "cfg"
    one, two = ListingCache(str(d)), ListingCache(str(d))     # two windows
    one.put("X:\\a", [("r1", DIR), ("m.dax", "dax")])
    assert one.save()
    two.put("X:\\b", [("m.zarr", "zarr")])
    assert two.save()                                          # merged, not replaced
    fresh = ListingCache(str(d))
    assert fresh.get("x:\\A") == [("r1", DIR), ("m.dax", "dax")] and fresh.get("X:\\b") == [("m.zarr", "zarr")]
    for k in range(4):
        time.sleep(0.01)
        one.put(f"X:\\c{k}", [])
        assert one.save()
    kept = ListingCache(str(d))
    assert [kept.get(f"X:\\c{k}") for k in range(4)] == [None, [], [], []] and kept.get("X:\\a") is None
    assert [f for f in os.listdir(d)] == ["listings3.json"]    # written atomically
    path = d / "listings3.json"
    for bad in ("{not json", json.dumps({"format": "something else", "version": 1, "folders": {}}),
                json.dumps([1, 2]), json.dumps({"format": "stackview-listings", "version": 1,
                                               "folders": {"x:\\q": {"path": "X:\\q", "time": 1, "items": [["a", "exe"]]}}})):
        path.write_text(bad)
        c = ListingCache(str(d))
        assert c.get("X:\\q") is None and c.get("X:\\c3") is None
        c.put("X:\\q", [("a", DIR)])
        assert c.save() and ListingCache(str(d)).get("X:\\q") == [("a", DIR)]


def test_the_listing_cache_keeps_whole_experiments_compactly_and_reads_the_file_of_before(tmp_path):
    """2000 folders are kept (whole experiments: 20 of 100 rounds). A run of names numbered one
    after the other (a round's FOVs) is one item, so 2000 rounds of 210-300 FOVs take < 1.5 MB
    (~11 MB as one name each), read in a few ms after the window's first paint. The file of
    the StackView before (VERSION 2: no runs, listings.json) is read while listings3.json does
    not exist, and its listings saved into listings3.json as they are (a VERSION 2 listing is a
    VERSION 3 one without runs: not packed anew, which would hold the window up at the first
    save), until the folder is listed again; never into listings.json, which that StackView,
    still running beside this one, writes and reads."""
    import random
    assert listing_cache.MAX_FOLDERS >= 2000
    fovs_ = [(f"Conv_zscan_{k:03d}.dax", "dax") for k in range(300)]
    assert listing_cache.pack(fovs_) == "xConv_zscan_*000*299*.dax" and listing_cache.unpack("xConv_zscan_*000*299*.dax") == fovs_
    odd = ([("H1C2", DIR), ("H2C3", DIR), ("H3C4", DIR)] + fovs_[:7] + fovs_[9:150] + [("Conv_zscan_150_b.dax", "dax")]
           + fovs_[150:] + [("Conv_zscan_1000.dax", "dax"), ("m8.dax", "dax"), ("m9.dax", "dax"), ("m10.dax", "dax"),
                            ("m11.dax", "dax"), ("m12.dax", "dax"), ("x.zarr", "zarr")])
    assert listing_cache.unpack(listing_cache.pack(odd)) == odd and listing_cache.pack([("a*b.dax", "dax")]) is None
    rng = random.Random(5)
    for _ in range(300):
        names = sorted({f"{rng.choice(['a', 'Conv_zscan_', ''])}{rng.randint(0, 40):0{rng.randint(1, 3)}d}"
                        f"{rng.choice(['', '.dax', 'b'])}" for _ in range(rng.randint(0, 30))}, key=browse.natural_key)
        items = [(n, rng.choice([DIR, "dax", "zarr"])) for n in names]
        assert listing_cache.unpack(listing_cache.pack(items)) == items
    d = tmp_path / "cfg"
    c = ListingCache(str(d))
    zarr = [(f"Conv_zscan_{k:03d}.zarr", "zarr") for k in range(210)]
    paths = [f"\\\\nas\\share\\p{e}\\Experiments\\H{r}C{r + 1}" for e in range(20) for r in range(100)]
    for k, p in enumerate(["\\\\nas\\share\\first"] + paths):
        c.put(p, fovs_ if k % 2 else zarr, 1000 + k)
        if k == 0:
            time.sleep(0.02)                                   # (the oldest: dropped)
    assert c.save()
    data = json.loads((d / "listings3.json").read_text())
    assert data["version"] == listing_cache.VERSION == 3 and len(data["folders"]) == 2000
    assert os.path.getsize(d / "listings3.json") < 1.5e6
    t = time.perf_counter()
    fresh = ListingCache(str(d))
    took = time.perf_counter() - t
    assert fresh.get(paths[0]) == fovs_ and fresh.get(paths[1]) == zarr and fresh.stamp(paths[1]) == 1002
    assert fresh.get("\\\\nas\\share\\first") is None and not fresh.has("\\\\nas\\share\\first") and fresh.has(paths[5])
    assert fresh.kinds(paths[3]) & {browse.DAX, browse.ZARR} and took < 0.5
    old = tmp_path / "old"                                     # the file of the StackView before
    old.mkdir()
    key = browse.path_key(paths[0])
    (old / "listings.json").write_text(json.dumps({"format": "stackview-listings", "version": 2, "folders": {
        key: {"path": paths[0], "time": time.time(), "items": "/".join("x" + n for n, _ in fovs_), "stamp": 7}}}))
    c2 = ListingCache(str(old))
    assert c2.get(paths[0]) == fovs_ and c2.stamp(paths[0]) == 7
    c2.put(paths[1], [("H0C1", DIR)])
    assert c2.save()
    data = json.loads((old / "listings3.json").read_text())
    v2 = "/".join("x" + n for n, _ in fovs_)
    assert data["version"] == 3 and data["folders"][key]["items"] == v2      # (as it was: not packed anew)
    again = ListingCache(str(old))
    assert again.get(paths[0]) == fovs_ and again.stamp(paths[0]) == 7 and again.get(paths[1]) == [("H0C1", DIR)]
    again.put(paths[0], fovs_, 8)                              # listed again: with runs
    assert again.save()
    assert json.loads((old / "listings3.json").read_text())["folders"][key]["items"] == "xConv_zscan_*000*299*.dax"
    assert json.loads((old / "listings.json").read_text())["version"] == 2     # (left as it was)


def test_the_listing_cache_is_read_when_asked_for_or_on_a_thread(tmp_path, monkeypatch):
    """The window reads listings3.json on a thread once it is drawn (the file grows with the
    folders listed: reading it must not delay the first paint). Until it is read, a question
    to the cache reads it first, or waits for the thread reading it."""
    d = str(tmp_path / "cfg")
    first = ListingCache(d)
    first.put("X:\\a", [("r1", DIR)], 5)
    assert first.save()
    reads = []
    real = ListingCache._read

    def slow_read(self):
        reads.append(threading.current_thread())
        time.sleep(0.3)
        return real(self)
    monkeypatch.setattr(ListingCache, "_read", slow_read)
    later = ListingCache(d, load=False)
    assert reads == []                                         # not read when made
    done = []
    later.load_soon(lambda: done.append(threading.current_thread()))
    assert wait_until(lambda: reads, 2)                        # (the thread is reading it)
    t = time.perf_counter()
    assert later.get("x:\\A") == [("r1", DIR)] and later.stamp("X:\\a") == 5   # waits for the thread
    assert time.perf_counter() - t > 0.1 and len(reads) == 1 and reads[0] is not threading.main_thread()
    assert wait_until(lambda: done == reads, 2)                # done() on that thread, once read
    asked = ListingCache(d, load=False)
    asked.put("X:\\b", [("m.dax", "dax")])                     # read first: nothing it held is lost
    assert len(reads) == 2 and asked.save() and ListingCache(d).get("X:\\a") == [("r1", DIR)]
    assert ListingCache(d).get("X:\\b") == [("m.dax", "dax")]


def test_a_save_reads_the_listing_cache_again_only_after_another_window_wrote_it(tmp_path, monkeypatch):
    d = str(tmp_path / "cfg")                                  # (a full file takes ~60 ms to parse,
    one, two = ListingCache(d), ListingCache(d)                # holding the window's Python lock)
    reads = []
    real = ListingCache._read
    monkeypatch.setattr(ListingCache, "_read", lambda self: reads.append(self) or real(self))
    for k in range(3):
        one.put(f"X:\\r{k}", [("Conv_zscan_000.dax", "dax"), ("sub", DIR)])
        assert one.save()
    assert reads == []                                         # what it wrote itself: not read again
    two.put("X:\\other", [("H0C1", DIR)])
    assert two.save() and reads == [two]
    one.put("X:\\r9", [])
    assert one.save() and reads == [two, one]                  # another window wrote it: merged
    fresh = ListingCache(d)
    assert fresh.get("X:\\other") == [("H0C1", DIR)] and fresh.get("X:\\r9") == []
    assert fresh.get("x:\\R0") == [("Conv_zscan_000.dax", "dax"), ("sub", DIR)]


def test_two_windows_saving_the_listing_cache_at_once_lose_none_of_each_others_listings(tmp_path, monkeypatch):
    """Two windows save the listing cache at the same moments, over and over (each save reads
    the file the other wrote, merges and replaces it: slowed here to 20 ms from the read to the
    write). One waits for the other's save (the file's mutex), so none of either's listings is
    lost: not from the file, nor from either window's memory."""
    d = str(tmp_path / "cfg")
    windows = [ListingCache(d), ListingCache(d)]
    real = ListingCache._read

    def slow_read(self):
        out = real(self)
        time.sleep(0.02)
        return out
    monkeypatch.setattr(ListingCache, "_read", slow_read)
    start = threading.Barrier(2)

    def saves(w, tag):
        for k in range(15):
            w.put(f"X:\\{tag}{k}", [("Conv_zscan_000.dax", "dax")])
            start.wait(5)
            assert w.save()
    threads = [threading.Thread(target=saves, args=(w, tag)) for w, tag in zip(windows, "ab")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    keys = [f"X:\\{tag}{k}" for tag in "ab" for k in range(15)]
    fresh = ListingCache(d)
    assert [k for k in keys if fresh.get(k) is None] == []
    for w, tag in zip(windows, "ab"):
        assert [k for k in keys if k[3] == tag and w.get(k) is None] == []


def test_the_stackview_of_before_running_beside_never_wipes_the_listings_kept(tmp_path):
    """The StackView before this one (VERSION 2 in listings.json) may run beside it (the user's
    window opened before the update): it takes any other version for a foreign file and saves
    its own folders only. This one keeps its listings in listings3.json, so what that window
    saves changes neither this one's file nor what it holds."""
    d = tmp_path / "cfg"
    c = ListingCache(str(d))
    rounds = [f"X:\\exp\\H{k}C{k + 1}" for k in range(500)]
    for k, r in enumerate(rounds):
        c.put(r, [("Conv_zscan_000.zarr", "zarr")], k)
    assert c.save()
    (d / "listings.json").write_text(json.dumps({"format": "stackview-listings", "version": 2, "folders": {
        "x:\\v4": {"path": "X:\\v4", "time": time.time(), "items": "dH0C1"}}}))   # the window of before saves
    c.put("X:\\new", [("H0C1", DIR)])
    assert c.save()
    fresh = ListingCache(str(d))
    assert all(c.has(r) and fresh.has(r) for r in rounds) and fresh.stamp(rounds[7]) == 7
    assert fresh.get("X:\\new") == [("H0C1", DIR)] and not fresh.has("X:\\v4")
    assert json.loads((d / "listings.json").read_text())["folders"].keys() == {"x:\\v4"}   # (its own: as it wrote it)


def test_before_a_listing_only_the_movies_read_ahead_now_are_checked(monkeypatch):
    """Before each background listing (an experiment's load lists 40-91 rounds one after the
    other) the movies read ahead on that share are checked against their files (two requests
    each on the NAS): only those of the last plan, not those of the plans before (kept a
    while); an open during that listing uses that check (no request). The modification times
    of a pass (a few ms a round, holding nothing up) run no check."""
    from stackview import metadata
    checks = []

    class Movie:
        def __init__(self, path):
            self.path = path

        def check_changed(self):
            checks.append(self.path)
            return False
    reader = metadata.MetaReader(lambda path, array_path, choose: (Movie(path), None), lambda: None)
    monkeypatch.setattr(os.path, "exists", lambda p: True)        # (the share: one request)
    root = "\\\\nas\\share\\P\\Experiments"

    def fov(r, k):
        return f"{root}\\H{r}C{r + 1}\\Conv_zscan_{k:03d}.zarr"
    try:
        for k in range(1, 7):                                      # Next FOV six times: each movie shown
            metas = reader.ahead([fov(20, k + 1), fov(21, k), fov(20, k - 1), fov(19, k)])   # plans its own
            assert all(m.event.wait(5) for m in metas)
        assert len(reader._entries) == metadata.KEPT
        jobs.gate._begin_listing(jobs.server(root))                # (the hooks run: this reader's)
        jobs.gate._end_listing(jobs.server(root))
        assert sorted(checks) == sorted([fov(20, 7), fov(21, 6), fov(20, 5), fov(19, 6)])   # (12 kept)
        assert len(checks) <= ui_main.AHEAD_MOVIES
        checks.clear()
        jobs.gate._begin_listing(jobs.server(root), hooks=False)   # (an experiment's modification times)
        jobs.gate._end_listing(jobs.server(root))
        assert checks == []
        monkeypatch.setattr(jobs.gate, "listing", lambda server: time.monotonic() - 0.5)    # (one runs since)
        reader._before_listing(jobs.server(root))
        checks.clear()
        m = reader.get(fov(21, 6))                                 # opened during it: as checked then
        assert m.done and m.movie.path == fov(21, 6) and checks == []
    finally:
        reader.close()


def test_network_paths():
    assert browse.is_network("\\\\192.0.2.10\\Lab_NAS_8\\x")
    assert browse.is_network("\\\\?\\UNC\\server\\share\\x") and not browse.is_network("\\\\?\\C:\\x")
    assert not browse.is_network(os.path.abspath(__file__))


# ---- opening without freezing ------------------------------------------------------------------
@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1000, 750)
    w.show()
    yield w
    w.close()


def nas(win, monkeypatch, frames=None, **params):
    """The window on a simulated NAS: listings and metadata as measured, frames as `frames`."""
    return SlowShare(**{**NAS_SHARE, **params}).install(win, frames=frames, monkeypatch=monkeypatch)


@pytest.mark.async_open
def test_an_open_on_a_slow_share_never_freezes_the_window(win, tmp_path, monkeypatch):
    movie = fovs(tmp_path / "Exp" / "H1U2", 1)[0]
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, **NAS_DAX))
    beat = Heartbeat()
    t = time.perf_counter()
    assert win.open_path(movie) is None                       # its metadata are being read
    assert time.perf_counter() - t < ui_main.OPEN_WAIT_S + 0.05
    assert win.doc is None and "opening Conv_zscan_000.dax..." in win.position_label.text()
    assert settle(win)
    assert (win.doc.nc, win.doc.nz, win.doc.z) == (3, 60, 30)
    assert [win.doc.display_range(c) for c in range(3)] == RANGES and win.errors == []
    assert "opening" not in win.position_label.text()
    assert beat.max_gap() < 0.1
    assert share.opens and all(name != "MainThread" for *_, name in share.opens + share.xmls)


@pytest.mark.async_open
def test_a_newer_open_supersedes_an_older_one(win, tmp_path, monkeypatch):
    a, b, c = (fovs(tmp_path / "Exp" / f"H{i}U{i + 1}", 1, first=i)[0] for i in range(3))    # no neighbours (nor the
    #                                                                                       same FOV in another round)
    nas(win, monkeypatch)
    results = []
    drawn = []
    win.canvas.set_image = (lambda f: lambda *x, **k: (drawn.append(win.doc.movie.path), f(*x, **k)))(
        win.canvas.set_image)
    assert win.open_path(a, done=lambda r: results.append(("a", r))) is None
    assert win.open_path(b, done=lambda r: results.append(("b", r))) is None
    assert results == [("a", None)]
    assert settle(win) and win.doc.movie.path == b and results == [("a", None), ("b", True)]
    assert set(drawn) == {b}
    assert win.open_path(c, done=lambda r: results.append(("c", r))) is None
    win.close_document()                                       # Close drops it too
    pause(0.4)
    assert win.doc is None and results[-1] == ("c", None)


@pytest.mark.async_open
def test_clicking_back_on_the_movie_shown_drops_an_open_still_coming(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 8)
    nas(win, monkeypatch, frames=lambda m: SlowMovie(m, **NAS_DAX))
    win.open_path(movies[0])
    b = win.browser
    assert settle(win) and wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_000.dax", 5)

    def click(path):
        idx = b.model.find(path)
        b.tree.scrollTo(idx)
        QTest.mouseClick(b.tree.viewport(), Qt.LeftButton, Qt.NoModifier, b.tree.visualRect(idx).center())
    click(movies[5])                                           # not read ahead: its metadata take 0.1-0.2 s
    assert win.opening_name == "Conv_zscan_005.dax"
    click(movies[0])                                           # back on the movie shown before they come
    assert win.opening_name is None and "opening" not in win.position_label.text()
    pause(0.5)
    assert settle(win) and win.doc.movie.path == movies[0] and b.shown_path == movies[0]
    assert b.tree.currentIndex().data() == "Conv_zscan_000.dax" and win.errors == []


@pytest.mark.async_open
def test_a_slow_open_that_fails_is_reported_as_before(win, tmp_path, monkeypatch):
    good = fovs(tmp_path / "Exp" / "H1U2", 1)[0]
    (tmp_path / "Exp" / "H2U3").mkdir()
    broken = tmp_path / "Exp" / "H2U3" / "broken.dax"         # (not read ahead: no neighbour)
    broken.write_bytes(b"\0" * 10)                              # no .inf
    nas(win, monkeypatch)
    win.open_path(good)
    assert settle(win)
    assert win.open_path(str(broken), from_browser=True) is None
    assert wait_until(lambda: "No .inf file" in win.note_label.toolTip(), 3)
    assert win.errors == [] and win.doc.movie.path == good and "opening" not in win.position_label.text()
    assert win.open_path(str(broken)) is None
    assert wait_until(lambda: win.errors, 3) and "No .inf file" in win.errors[0][1]
    assert win.doc.movie.path == good


@pytest.mark.async_open
def test_a_slow_open_keeps_the_display_and_view_of_the_image_shown_when_it_comes(win, tmp_path, monkeypatch):
    a, b = (fovs(tmp_path / "Exp" / f"H{i}U{i + 1}", 1, first=i)[0] for i in range(2))   # not read ahead (another FOV)
    nas(win, monkeypatch)
    win.open_path(a)
    assert settle(win)
    win.set_display(mode="Color")
    win.dims.sliders["c"].setValue(2)
    win.dims.sliders["z"].setValue(10)
    win.flush()
    assert settle(win)
    assert win.open_path(b) is None
    win.dims.sliders["z"].setValue(12)                         # moved while the metadata come
    win.flush()
    assert settle(win) and win.doc.movie.path == b
    d = win.doc
    assert (d.mode, d.c, d.z, d.shown_channels()) == (hs.COLOR, 2, 12, [2])
    assert [b.isChecked() for b in win.channels.boxes] == [False, False, True]   # the channel drawn


@pytest.mark.async_open
def test_a_slow_open_waits_for_a_dialog_to_close(win, tmp_path, monkeypatch):
    """A dialog opened meanwhile (here Stack to Hyperstack) acts on the movie shown: the new
    movie opens once it is closed."""
    from PySide6.QtWidgets import QApplication
    a, b = (fovs(tmp_path / "Exp" / f"H{i}U{i + 1}", 1, first=i)[0] for i in range(2))   # (b: not read ahead)
    nas(win, monkeypatch)
    win.open_path(a)
    assert settle(win)
    assert win.open_path(b) is None
    seen = []

    def close_dialog():
        seen.append(win.doc.movie.path)
        QApplication.activeModalWidget().reject()
    QTimer.singleShot(500, close_dialog)                      # its metadata came meanwhile
    win.stack_to_hyperstack()
    assert seen == [a] and "opening" in win.position_label.text()
    assert settle(win) and win.doc.movie.path == b


@pytest.mark.async_open
def test_a_store_with_several_arrays_asks_after_a_slow_open(win, gen, monkeypatch):
    nas(win, monkeypatch)
    asked = []
    monkeypatch.setattr(win, "choose_array", lambda cands, default: asked.append(default) or "thumb")
    assert win.open_path(gen["candidates"]) is None
    assert settle(win) and len(asked) == 1 and win.doc.movie.array_path == "thumb"


# ---- the next and previous movies, read ahead -----------------------------------------------------
def ahead_done(win, count):
    """count movies read ahead: metadata at hand and their planes in the frame cache."""
    reqs = [r for _, r in win._ahead.values()]
    return len(reqs) == count and all(r.done for r in reqs)


@pytest.mark.async_open
def test_the_next_movie_is_read_ahead_and_shows_at_once(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 4)
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, **NAS_DAX))
    win.open_path(movies[1])
    assert settle(win) and wait_until(lambda: ahead_done(win, 2), 10)   # movies 0 and 2
    opens = len(share.opens)
    beat = Heartbeat()
    t = time.perf_counter()
    assert win.open_path(movies[2]) is True                   # metadata at hand
    assert win._view_req is None and win.shown[0] == movie_key(win.doc.movie)   # drawn: planes at hand
    assert time.perf_counter() - t < 0.3 and beat.max_gap() < 0.1
    assert [win.doc.display_range(c) for c in range(3)] == RANGES and win.doc.z == 30
    assert len(share.opens) == opens                          # its metadata were not read again
    assert wait_until(lambda: any(os.path.basename(p) == "Conv_zscan_003.dax" for p, *_ in share.opens), 5)


@pytest.mark.async_open
def test_the_movie_selected_by_keyboard_is_read_ahead_before_it_opens(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 6)
    share = nas(win, monkeypatch)
    win.open_path(movies[0])
    assert settle(win) and wait_until(lambda: ahead_done(win, 1), 10)
    called = {}
    real = win.open_path
    win.open_path = lambda p, *a, **k: (called.setdefault(p, time.monotonic()), real(p, *a, **k))[1]
    win.browser.step_movie(+1)
    win.browser.step_movie(+1)                                 # quickly: opens after the longer pause
    assert wait_until(lambda: win.browser.pending_path == movies[2], 0.2)    # (its round not listed yet:
    #                                                            by name, the second one looked up)
    assert wait_until(lambda: win.doc.movie.path == movies[2], 3)
    start = min(s for p, s, *_ in share.opens if os.path.basename(p) == "Conv_zscan_002.dax")
    assert start < called[movies[2]] - 0.1                     # read while the pause ran


@pytest.mark.async_open
def test_reads_ahead_follow_the_display_and_view_the_next_movie_would_keep(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 3)
    nas(win, monkeypatch, scale=0.2)
    requests = []
    real = win.loader.request
    monkeypatch.setattr(win.loader, "request", lambda mv, frames, cb, priority=VIEW, **k: (
        requests.append((getattr(mv, "path", None), list(frames), priority)), real(mv, frames, cb, priority, **k))[1])
    win.open_path(movies[1])
    assert settle(win)
    win.set_display(mode="Color")
    win.dims.sliders["c"].setValue(1)
    win.dims.sliders["z"].setValue(5)
    win.flush()
    assert settle(win)
    want = sorted({3 * 5 + 1} | {3 * 30 + c for c in range(3)})       # drawn at z 6, and the Auto planes

    def last_ahead():
        return next((sorted(f) for p, f, pr in reversed(requests) if p == movies[2] and pr == AHEAD), None)
    assert wait_until(lambda: last_ahead() == want, 3)
    assert win._ahead[movie_key(win.meta.get(movies[2], ahead=True).movie)][0] == [16, 90, 91, 92]
    win.open_path(movies[2])
    assert settle(win) and (win.doc.mode, win.doc.c, win.doc.z) == (hs.COLOR, 1, 5)


@pytest.mark.async_open
def test_reads_ahead_stop_when_the_movie_shown_or_the_root_changes(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 3)
    nas(win, monkeypatch, scale=0.2)
    win.open_path(movies[1])
    assert settle(win) and wait_until(lambda: len(win._ahead) == 2, 5)
    old = [r for _, r in win._ahead.values()]
    win.browser.set_root(str(tmp_path))                        # the folder is no longer in the tree
    assert win._ahead == {} and all(r.cancelled or r.done for r in old)
    assert not any(r.priority == AHEAD for r, _ in win.loader._urgent)
    win.close_document()
    assert win._ahead == {}


@pytest.mark.async_open
def test_a_neighbour_without_settings_is_guessed_ahead(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 3, sidecars=(".inf",))     # no HAL .xml: guessed
    nas(win, monkeypatch, scale=0.2)
    win.open_path(movies[1])
    assert settle(win) and win.doc.nc == 3
    assert wait_until(lambda: ahead_done(win, 2) and len(win._guesses) == 3, 10)
    win.open_path(movies[2])
    assert win._guess is None and (win.doc.nc, win.doc.nz) == (3, 60)       # no "Detecting channels..."
    assert win.layout_label.text() == "Guessed from pixel values: 3 channels, 60 z"
    assert settle(win) and [win.doc.display_range(c) for c in range(3)] == RANGES


@pytest.mark.async_open
def test_a_movie_read_ahead_then_recorded_again_opens_as_recorded(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 3)
    nas(win, monkeypatch, scale=0.2)
    win.open_path(movies[1])
    assert settle(win) and wait_until(lambda: ahead_done(win, 2), 10)
    nxt = movies[2]
    os.remove(nxt)                                              # HAL records it again: 120 frames
    with open(DAX1 + ".dax", "rb") as f, open(nxt, "wb") as out:
        out.write(f.read(120 * 128 * 128 * 2))
    inf = open(DAX1 + ".inf").read().replace("number of frames = 180", "number of frames = 120")
    os.remove(nxt[:-4] + ".inf")
    open(nxt[:-4] + ".inf", "w").write(inf)
    win.open_path(nxt)
    assert wait_until(lambda: win.doc.movie.n_frames == 120 and settle(win), 10)
    assert win.doc.nz == 40 and win.frame_error is None


@pytest.mark.async_open
def test_a_movie_read_ahead_never_shows_frames_of_before_it_was_recorded_again_or_deleted(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 3)
    nas(win, monkeypatch, scale=0.2)
    win.open_path(movies[1])
    assert settle(win) and wait_until(lambda: ahead_done(win, 2), 10)
    for ext in (".dax", ".inf"):                                # deleted since it was read ahead
        os.remove(movies[0][:-4] + ext)
    assert win.open_path(movies[0]) in (None, False) and wait_until(lambda: win.errors, 3)
    assert "Could not open Conv_zscan_000.dax" in win.errors[0][1] and win.doc.movie.path == movies[1]
    nxt = movies[2]                                             # recorded again: the same size, new pixels
    new = 255 - np.fromfile(nxt, np.uint8)                      # (every uint16 value v becomes 65535 - v)
    os.remove(nxt)
    new.tofile(nxt)
    drawn = []
    win.canvas.set_image = (lambda f: lambda *x, **k: (
        drawn.append((win.doc.movie.path, [float(np.median(p)) for p in win.planes.values()])), f(*x, **k)))(
        win.canvas.set_image)
    win.open_path(nxt)
    assert wait_until(lambda: win.doc.movie.path == nxt and settle(win), 10)
    assert drawn and all(path == nxt and min(medians) > 32768 for path, medians in drawn), drawn
    assert all(win.doc.display_range(c)[0] > 32768 for c in range(3)) and win.errors[1:] == []


@pytest.mark.async_open
@pytest.mark.parametrize("key", [Qt.Key_Period, Qt.Key_Comma])
def test_next_movie_pressed_every_0_7_s_shows_each_fov_at_once_after_a_press_that_met_a_listing_too(
        win, tmp_path, monkeypatch, key):
    """The user goes through the FOVs of a round with Ctrl+. (or Ctrl+,) about every 0.7 s, on
    the simulated NAS (dax planes read as 2048x2048 ones: 0.115 s each, one link; rounds of
    ~1270 entries), with the app's own quiet times. Each FOV shows ~0.2 s after its key (the
    pause after it), as with the StackView before: the movie a press more that way opens is
    read between two presses, first (before the FOVs on the other side and the rounds beside,
    one movie after the other), and from the press on (eagerly: not held back by the quiet time
    after the planes of the movie opened). A cold listing that began just before the first press
    (e.g. an experiment's, after the user looked at the first movie for 3 s) holds the reads up
    once; the presses after it catch up (the StackView before never did: ~0.6 s each)."""
    from test_rounds import drawn_after, experiment, fov, padded
    from test_rounds import first_drawn as drawn_at
    monkeypatch.setattr(ui_main, "START_QUIET_S", 30.0)            # (the app's own times)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(jobs, "REMOTE_QUIET_S", 60.0)
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.5)
    exp = experiment(tmp_path / "20261022_RPE1_hrct_full_3nM", {f"H{i}U{i + 1}": list(range(14)) for i in range(12)})
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.115, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 1270 - 3 * 14)
    drawn = drawn_at(win, monkeypatch)
    step = 1 if key == Qt.Key_Period else -1
    k = 1 if step > 0 else 12
    win.open_path(fov(exp, "H5U6", k))
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc, 20)
    pause(3.0)
    threading.Thread(target=share.list_folder, args=(str(exp / "H11U12"),), daemon=True).start()   # (cold: 0.63 s)
    pause(0.1)
    win.canvas.setFocus()
    took = []
    for _ in range(10):
        k += step
        t = time.monotonic()
        QTest.keyClick(win.canvas, key, Qt.ControlModifier)
        assert wait_until(lambda: drawn_after(drawn, fov(exp, "H5U6", k), t), 10), took
        took.append(round(drawn_after(drawn, fov(exp, "H5U6", k), t) - t, 3))
        pause(max(0.0, 0.7 - (time.monotonic() - t)))
    assert np.median(took[-5:]) < ui_browser.QUICK_OPEN_MS / 1000 + 0.09 and max(took[-5:]) < 0.45, took
    assert win.errors == []


@pytest.mark.async_open
def test_stepping_through_z_after_next_movie_leaves_the_share_to_the_planes_shown(win, tmp_path, monkeypatch):
    """One link for every movie (one NAS), streamed like a .dax (0.12 s a frame): Next, then z
    stepped from the first image on, each step asked once the previous one is drawn (an arrow
    key held). Reads ahead wait for the steps to stop, rather than taking the link from them."""
    movies = fovs(tmp_path / "Exp" / "H1U2", 4)
    link = Link(4)
    nas(win, monkeypatch, scale=0.2,
        frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.12, link=link))
    win.open_path(movies[1])
    assert settle(win) and wait_until(lambda: ahead_done(win, 2), 10)
    assert win.open_path(movies[2]) is True and win._view_req is None        # read ahead: drawn at once
    steps, t_walk = [], time.perf_counter()
    for z in range(29, 21, -1):
        t = time.perf_counter()
        win.dims.sliders["z"].setValue(z)
        win.flush()
        assert wait_until(lambda: win.shown[2] == z and win._view_req is None, 10)
        steps.append(time.perf_counter() - t)
    others = [(name, f) for name, f, start, _ in link.log if start > t_walk and name != "Conv_zscan_002.dax"]
    assert others == [], others                                # nothing read ahead meanwhile ...
    assert np.mean(steps) < 2 * 3 * 0.12, steps                # ... (3 planes a step, the prefetch beside them)
    assert wait_until(lambda: any(name == "Conv_zscan_003.dax" for name, *_ in link.log), 5)  # ... but after
    assert win._ahead_timer.isActive() or wait_until(lambda: ahead_done(win, 2), 5)


# ---- an open by path on the NAS: the movie's reads first -----------------------------------------
def pad(folder, count):
    """count sidecar files in folder (not listed, but a cold listing costs them: 120 ~ 0.3 s)."""
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(count):
        (folder / f"pad_{k:03d}.off").write_bytes(b"")


def logged_lister(win, share, monkeypatch):
    """[(folder name, perf_counter when its listing began)] of the window's Files dock."""
    log = []

    def lister(path):
        log.append((os.path.basename(path), time.perf_counter()))
        return share.list_folder(path)
    monkeypatch.setattr(win.browser.model._lister, "list_folder", lister)
    return log


def first_drawn(win, monkeypatch):
    """[(movie path, perf_counter, time.monotonic)] of every image drawn."""
    drawn = []
    real = win.canvas.set_image
    monkeypatch.setattr(win.canvas, "set_image", lambda *a, **k: (
        drawn.append((win.doc.movie.path, time.perf_counter(), time.monotonic())), real(*a, **k))[1])
    return drawn


@pytest.mark.async_open
def test_an_open_by_path_reads_its_movie_before_any_listing_on_the_nas(win, tmp_path, monkeypatch):
    """The NAS answers nothing else while it lists a folder cold. A movie opened by path
    (File > Open, stackctl open) is drawn first: its folder is listed once its first image
    and open-time Auto planes are read, its neighbours read ahead from then on, and then the
    other rounds of its experiment (loaded: all of them), one at a time, outward from its
    round, the next first, once the reads ahead are done; while the movie is prefetched, the
    next listing waits PREFETCH_SLICE_S after the one before (the prefetch's slice)."""
    monkeypatch.setattr(jobs, "PREFETCH_SLICE_S", 0.6)
    exp = tmp_path / "Exp"
    movies = fovs(exp / "H1U2", 3)
    for r in ("H0U1", "H1U2", "H2U3", "H3U4"):
        pad(exp / r, 120)                                      # cold: 0.38 s each
    made = []
    share = nas(win, monkeypatch, frames=lambda m: made.append(SlowMovie(m, latency=0.03)) or made[-1])
    listed = logged_lister(win, share, monkeypatch)
    drawn = first_drawn(win, monkeypatch)
    ready = []
    real_release = win.browser.release_held
    monkeypatch.setattr(win.browser, "release_held", lambda: (ready.append(time.monotonic()), real_release())[1])
    gc.collect()                                               # (a full collection: >0.1 s on a busy PC)
    beat = Heartbeat()
    try:
        win.open_path(movies[1])
        assert wait_until(lambda: drawn and win._view_req is None and win._auto_req is None, 10)
        opened = time.perf_counter()
        key = movie_key(win.doc.movie)
        assert wait_until(lambda: all((key, f) in win.cache for f in range(180)), 20)
        assert wait_until(lambda: len(listed) == 6, 10), listed     # then the other rounds: the experiment loaded
        first = drawn[0]
        assert first[0] == movies[1] and [n for n, _ in listed][:2] == ["Exp", "H1U2"]
        assert listed[1][1] >= first[1]                        # its folder: after its first image
        assert win.errors == [] and win.browser.tree.currentIndex().data() == "Conv_zscan_001.dax"
        neighbours = [(s, e) for p, s, e, _ in share.opens if p in (movies[0], movies[2])]
        assert len(neighbours) == 2 and min(s for s, _ in neighbours) >= first[2] - 0.02   # read ahead after it too
        assert [n for n, _ in listed[2:]] == ["H2U3", "H0U1", "H3U4", "_src"]    # outward from its round, the next first
        rounds = sorted((s, e) for p, s, e, _ in share.listings if os.path.basename(p) in ("H0U1", "H2U3", "H3U4"))
        assert rounds[0][0] >= ready[0] - 0.02 and rounds[0][0] >= max(e for _, e in neighbours) - 0.02
        ahead_reads = [e for m in made if m.path in (movies[0], movies[2]) for _, _, e in m.log]
        assert ahead_reads and listed[2][1] >= max(ahead_reads) - 0.02      # the planes read ahead before them
        last_read = max(end for _, _, end in win.doc.movie.log) - time.perf_counter() + time.monotonic()
        for (_, end), (start, _) in zip(rounds, rounds[1:]):  # the prefetch's slice, until the movie is read
            assert start >= min(end + jobs.PREFETCH_SLICE_S, last_read) - 0.04, (rounds, last_read)
        assert max(share.peak.values()) == 1
        # the window never stalls in the open (to its image and open-time ranges); nor much later,
        # while the whole movie is read and folders listed (a margin: other runs may load the PC)
        assert beat.max_gap(until=opened) < 0.1 and beat.max_gap() < 0.2, (beat.max_gap(opened), beat.max_gap())
    finally:
        beat.stop()


@pytest.mark.async_open
@pytest.mark.parametrize("cached", [None, "same", "changed"])
def test_the_folder_of_a_movie_opened_waits_for_its_image_at_most_2_s_or_shows_from_the_cache(
        win, tmp_path, monkeypatch, cached):
    """A movie whose image is slow to come: its folder is listed REVEAL_HOLD_S after it
    opens; with a cached listing that shows it, the movie is selected at once and the folder
    checked (its modification time): unchanged since, it is not listed at all; changed (a FOV
    recorded since), listed as without the cache. The user's own listings go at once. (Its
    folder is not a round of an experiment loaded: that one is left to the load, see
    test_rounds and test_experiments.)"""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    exp = tmp_path / "Exp"
    movies = fovs(exp / "H1U2", 3)
    for r in ("H1U2", "H2U3"):
        pad(exp / r, 120)
    if cached:                                                 # listed in an earlier session
        folder = str(exp / "H1U2")
        win.browser.model.cache.put(folder, browse.list_folder(folder), browse.folder_stamp(folder))
        if cached == "changed":
            time.sleep(0.02)
            fovs(exp / "H1U2", 1, first=3)                     # recorded since
    monkeypatch.setattr(ui_browser, "REVEAL_HOLD_S", 0.5, raising=False)

    class SlowMiddle:
        """The planes drawn at open (the middle z: frames 90-92) take 1.2 s to read."""
        def __init__(self, movie):
            self.movie = movie

        def __getattr__(self, name):
            return getattr(self.movie, name)

        def read_frame(self, i):
            if 90 <= i <= 92:
                time.sleep(1.2)
            return self.movie.read_frame(i)
    share = nas(win, monkeypatch, frames=lambda m: SlowMiddle(SlowMovie(m, latency=0.001)))   # image after ~2.4 s
    listed = logged_lister(win, share, monkeypatch)
    t, t_mono = time.perf_counter(), time.monotonic()
    win.open_path(movies[1])
    b, m = win.browser, win.browser.model
    assert wait_until(lambda: m.rowCount() == 3, 2)
    h2 = child(m, "H2U3")
    b.tree.expand(h2)                                          # the user's own listings go at once
    assert wait_until(lambda: [n for n, _ in listed][1:2] == ["H2U3"], 1)
    if cached == "same":
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_001.dax", 1)
        assert wait_until(lambda: m.node(m.find(str(exp / "H1U2"))).fresh, 2)     # checked: its entries
        assert win._view_req is not None
        assert wait_until(lambda: not win.loading(), 10)
        pause(0.5)
        assert "H1U2" not in [n for n, _ in listed]
    elif cached == "changed":
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_001.dax", 1)
        assert wait_until(lambda: "H1U2" in [n for n, _ in listed], 2)
        start = dict(listed)["H1U2"] - t
        assert 0.45 <= start < 1.0 and win._view_req is not None   # REVEAL_HOLD_S after, image or not
        assert wait_until(lambda: m.rowCount(m.find(str(exp / "H1U2"))) == 4, 5)
    else:
        assert wait_until(lambda: "H1U2" in [n for n, _ in listed], 2)
        start = dict(listed)["H1U2"] - t
        assert 0.45 <= start < 1.0 and win._view_req is not None   # REVEAL_HOLD_S after, image or not
        assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_001.dax", 1)
    assert not any(p in (movies[0], movies[2]) and s - t_mono < 2.0 for p, s, *_ in share.opens)  # (nor read ahead)


def test_the_folders_a_reveal_waits_for_are_listed_at_once_when_asked_for(qapp, tmp_path, share_folders, monkeypatch):
    """The reveal of a movie opened holds its listings (until its first image), but F5, an
    expand or release_held() list them at once; Next/Previous outside the folder shown never
    waits. (Not in an experiment loaded: its rounds are left to the load.)"""
    monkeypatch.setattr(ui_browser, "REVEAL_HOLD_S", 30.0)
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)
    exp = rounds(tmp_path / "Exp", 3, files=3)
    for ask in ("F5", "expand", "release", "step"):
        calls = []                                             # (nothing cached: see the cached case above;
        b = FileBrowser(lister=lambda p, calls=calls: calls.append(os.path.basename(p)) or browse.list_folder(p),
                        cache=ListingCache(str(tmp_path / ask)))  # a list of its own for each browser)
        b.show()
        try:
            b.show_movie(str(exp / "H1C2" / "Conv_zscan_001.dax"), hold=True)
            m = b.model
            assert wait_until(lambda: m.rowCount() == 3)
            pause(0.2)
            assert calls[0] == "Exp" and "H1C2" not in calls   # held (the others are listed ahead)
            if ask == "F5":
                b.refresh()
            elif ask == "expand":
                b.tree.expand(child(m, "H1C2"))
            elif ask == "release":
                b.release_held()
            else:                                              # Next/Previous with the folder not listed
                b.show_movie(str(exp / "H1C2" / "Conv_zscan_001.dax"), step=+1)
            assert wait_until(lambda: "H1C2" in calls, 1), ask
            assert wait_until(lambda: b.tree.currentIndex().data() == ("Conv_zscan_002.dax" if ask == "step"
                                                                       else "Conv_zscan_001.dax"), 2), ask
        finally:
            b.close()


@pytest.mark.async_open
def test_next_movie_during_a_listing_ahead_needs_nothing_from_the_share(win, tmp_path, monkeypatch):
    """A listing in the background (here of the experiment's rounds) holds the share up for
    ~0.4-1 s: the movies read ahead are checked just before it begins, so Next meanwhile
    shows at once; one HAL recorded again before it began is still read anew (none of its old
    frames drawn)."""
    exp = tmp_path / "Exp"
    movies = fovs(exp / "H1U2", 4)
    for r in ("H2U3", "H3U4", "H4U5"):
        pad(exp / r, 1500)                                     # cold: 0.68 s each
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.005))
    listed = logged_lister(win, share, monkeypatch)
    win.open_path(movies[1])
    assert settle(win) and wait_until(lambda: ahead_done(win, 2), 10)
    new = 255 - np.fromfile(movies[0], np.uint8)              # movie 0 recorded again (new pixels) ...
    os.remove(movies[0])
    new.tofile(movies[0])
    assert wait_until(lambda: share.server._since is not None and listed[-1][0] in ("H3U4", "H4U5")
                      and time.perf_counter() - listed[-1][1] < 0.2, 10)     # ... before a round's listing began
    beat = Heartbeat()
    t = time.perf_counter()
    assert win.open_path(movies[2]) is True and win._view_req is None   # read ahead: drawn at once
    assert time.perf_counter() - t < 0.2 and share.server._since is not None and beat.max_gap() < 0.1
    drawn = []
    win.canvas.set_image = (lambda f: lambda *x, **k: (
        drawn.append((win.doc.movie.path, [float(np.median(p)) for p in win.planes.values()])), f(*x, **k)))(
        win.canvas.set_image)
    win.open_path(movies[0])                                   # checked before the listing: changed, read anew
    assert wait_until(lambda: win.doc.movie.path == movies[0] and settle(win), 10)
    assert drawn and all(path == movies[0] and min(medians) > 32768 for path, medians in drawn), drawn


@pytest.mark.async_open
def test_once_the_experiment_is_loaded_the_share_is_free_for_a_click_on_any_movie(win, tmp_path, monkeypatch):
    """The rounds of the experiment shown are all listed once (loaded), one at a time; then
    the share is not kept busy (nothing more is listed), so a click on a FOV that was not read
    ahead (or stackctl open, or an expand) does not wait behind a listing."""
    exp = tmp_path / "Exp"
    movies = fovs(exp / "H3U4", 8)
    for i in range(8):
        pad(exp / f"H{i}U{i + 1}", 400)                       # cold: 0.44 s each
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.002))
    listed = logged_lister(win, share, monkeypatch)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(movies[1])
    assert settle(win)
    key = movie_key(win.doc.movie)
    assert wait_until(lambda: all((key, f) in win.cache for f in range(180)), 20)
    assert wait_until(lambda: win.browser.model.loaded_experiment() == (str(exp), True), 20)
    assert wait_until(lambda: share.server._since is None, 5)
    pause(1.5)
    assert sorted(n for n, _ in listed) == ["Exp"] + [f"H{i}U{i + 1}" for i in range(8)] + ["_src"]   # each once
    assert share.server._since is None and max(share.peak.values()) == 1
    t = time.perf_counter()
    win.open_path(movies[6], from_browser=True)                # a FOV not read ahead
    assert wait_until(lambda: drawn[-1][0] == movies[6], 5)
    assert drawn[-1][1] - t < 0.6 and len(share.server.blocks) == 10    # (the cold listings, Exp's too)


@pytest.mark.async_open
def test_steps_through_a_movie_in_memory_leave_the_rounds_beside_it_to_be_listed_ahead(win, tmp_path, monkeypatch,
                                                                                    not_experiments):
    """Looking through z of a movie in memory needs nothing from the share: those steps (and
    the checks of the movie for a change on disk, and the planes of its neighbours read ahead,
    that they bring) do not hold listings ahead back as the user's activity does, so the round
    after it is listed ahead meanwhile, and expanding it is then quick. A key in the Files
    dock still holds them back."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 1.5)
    exp = tmp_path / "Exp"
    movies = fovs(exp / "H1U2", 3)
    for r in ("H0U1", "H2U3"):
        pad(exp / r, 120)
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.002))
    listed = logged_lister(win, share, monkeypatch)
    win.open_path(movies[1])
    assert settle(win)
    key = movie_key(win.doc.movie)
    assert wait_until(lambda: all((key, f) in win.cache for f in range(180)), 20)
    t = time.monotonic()
    while time.monotonic() - t < 5.0 and len(listed) < 4:      # z stepped every 0.3 s
        win.set_position(z=(win.doc.z + 1) % win.doc.nz)
        pause(0.3)
    assert sorted(n for n, _ in listed[2:]) == ["H0U1", "H2U3"], listed
    assert jobs.gate.wait(jobs.server(str(exp))) <= jobs.QUIET_S + 0.05
    win.browser.tree.setFocus()
    QTest.keyClick(win.browser.tree, Qt.Key_Down)
    assert jobs.gate._calm_until - time.monotonic() > 1.0      # (no listing nobody waits for now)


@pytest.mark.async_open
def test_next_movie_steps_in_the_round_of_a_movie_opened_by_path(win, tmp_path, monkeypatch):
    """stackctl open (or File > Open) of a movie of another round, while a movie is selected in
    the Files dock: its folder is listed only after its image, and Next meanwhile steps in the
    folder of the movie shown (by name), not from the selection of before; the selection
    follows once its folder is listed."""
    monkeypatch.setattr(browse, "EXPERIMENT_MAX", 0)          # (not loaded meanwhile: listed for the reveal)
    exp = tmp_path / "Exp"
    a, b = fovs(exp / "H1U2", 4), fovs(exp / "H4U5", 4)       # (H4U5: not beside H1U2, not listed ahead)
    for r in ("H2U3", "H3U4"):
        (exp / r).mkdir()
    pad(exp / "H4U5", 400)                                     # cold: 1 s
    nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.005))
    drawn = first_drawn(win, monkeypatch)
    win.open_path(a[1])
    assert settle(win) and wait_until(lambda: win.browser.tree.currentIndex().data() == "Conv_zscan_001.dax", 5)
    win.open_path(b[2], from_browser=True)                     # as stackctl open does
    assert wait_until(lambda: drawn[-1][0] == b[2], 5)
    assert not win.browser.model.find(b[2]).isValid()          # its folder: not listed yet
    win.browser.step_movie(+1)                                 # Ctrl+. as soon as its image shows
    assert wait_until(lambda: win.doc.movie.path != b[2], 10)
    assert win.doc.movie.path == b[3]
    assert wait_until(lambda: win.browser.tree.currentIndex().data(ui_browser.PATH_ROLE) == b[3], 10)


# ---- folders shown from the listing cache: listed again only as listings nobody waits for ----------
def click_movie(b, path):
    idx = b.model.find(path)
    b.tree.scrollTo(idx)
    QTest.mouseClick(b.tree.viewport(), Qt.LeftButton, Qt.NoModifier, b.tree.visualRect(idx).center())


@pytest.mark.async_open
def test_a_round_expanded_from_the_cache_is_listed_again_after_a_click_in_it(win, tmp_path, monkeypatch):
    """Next session: a round whose listing is in listings3.json shows its rows at once when
    expanded; changed since (a FOV recorded), it is listed again (updated in place) once the
    image of a FOV clicked in those rows is drawn: that FOV shows at once, not after a cold
    listing, and the new FOV shows seconds later, while the user works in the round (with the
    app's own 30 s pauses for listings nobody waits for)."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    exp = tmp_path / "Exp"
    movies = fovs(exp / "H2U3", 4)
    others = fovs(exp / "H3U4", 2)
    for i in range(5):
        pad(exp / f"H{i}U{i + 1}", 800)                        # cold: 2 s each
    cache = win.browser.model.cache                            # listed in an earlier session
    for folder in (exp, exp / "H2U3", exp / "H3U4"):
        cache.put(str(folder), browse.list_folder(str(folder)), browse.folder_stamp(str(folder)))
    time.sleep(0.02)
    fovs(exp / "H2U3", 1, first=4)                             # recorded since
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.005))
    listed = logged_lister(win, share, monkeypatch)
    drawn = first_drawn(win, monkeypatch)
    b, m = win.browser, win.browser.model
    b.restore_root(str(exp))                                   # (a few folders: listed again at once)
    assert wait_until(lambda: m.root.fresh, 2)
    h2 = child(m, "H2U3")
    b.tree.expand(h2)
    assert m.rowCount(h2) == 4                                 # at once, from the cache
    pause(0.4)
    t = time.perf_counter()
    click_movie(b, movies[1])
    assert wait_until(lambda: drawn and drawn[-1][0] == movies[1], 5)
    image = drawn[-1][1]
    assert image - t < 0.6, image - t                          # (v2: 0.6 s; behind the listing: ~2.5 s)
    for k in range(20):                                        # the user steps through z meanwhile
        win.set_position(z=k)
        pause(0.25)
        if m.rowCount(h2) == 5:
            break
    assert m.rowCount(h2) == 5                                 # listed again after the image, within seconds
    assert [n for n, _ in listed].count("H2U3") == 1 and dict(listed)["H2U3"] >= image
    assert b.tree.isExpanded(h2) and b.tree.currentIndex().data() == "Conv_zscan_001.dax"
    assert win.doc.movie.path == movies[1]
    h3 = child(m, "H3U4")                                      # a round unchanged since: not listed at all
    b.tree.expand(h3)
    assert m.rowCount(h3) == 2 and wait_until(lambda: m.node(h3).fresh, 2)
    pause(0.3)
    assert "H3U4" not in [n for n, _ in listed] and len(others) == 2


@pytest.mark.async_open
def test_a_round_shown_from_the_cache_is_not_listed_at_once_when_the_user_looks_elsewhere(win, tmp_path, monkeypatch):
    """Next session: a movie opened by path (stackctl open, File > Open) in a round whose
    listing is in listings3.json is shown in it at once, and the round is checked (unchanged
    since: not listed). Expanding a far round then (the focus moves away; the view asks every
    folder expanded for its rows again) must not turn that into a cold listing at once, which
    a click in the far round would wait for."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 5.0)
    exp = tmp_path / "Exp"
    a, far = fovs(exp / "H1U2", 3), fovs(exp / "H5U6", 3)
    for i in range(7):
        pad(exp / f"H{i}U{i + 1}", 600)                        # cold: 1.5 s each
    cache = win.browser.model.cache                            # listed in an earlier session
    for folder in (exp, exp / "H1U2"):
        cache.put(str(folder), browse.list_folder(str(folder)), browse.folder_stamp(str(folder)))
    share = nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.005))
    listed = logged_lister(win, share, monkeypatch)
    drawn = first_drawn(win, monkeypatch)
    b, m = win.browser, win.browser.model
    b.restore_root(str(exp))
    assert wait_until(lambda: m.root.fresh, 2)
    win.open_path(a[1])
    assert wait_until(lambda: drawn and win._view_req is None, 5)
    assert wait_until(lambda: b.tree.currentIndex().data() == "Conv_zscan_001.dax", 2)   # from the cache
    pause(0.5)
    h5 = child(m, "H5U6")
    b.tree.expand(h5)                                          # far away, not cached: cold, the user's
    assert wait_until(lambda: m.rowCount(h5) == 3, 5)
    pause(0.3)
    t = time.perf_counter()
    click_movie(b, far[1])
    assert wait_until(lambda: drawn[-1][0] == far[1], 5)
    assert drawn[-1][1] - t < 0.6, drawn[-1][1] - t            # (v2: 0.5 s; behind H1U2's listing: ~1.5 s)
    assert "H1U2" not in [n for n, _ in listed] and m.node(child(m, "H1U2")).state == LISTED


# ---- the frame loader's reads ahead ---------------------------------------------------------------
def test_reads_ahead_go_before_the_prefetch_and_leave_a_worker_for_the_view(qapp, monkeypatch):
    from stackview import loader as loader_module
    # without the pause after the view's frame (tested on its own above): with it, about 30 of
    # the 39 prefetch reads start first, the limit of this test
    monkeypatch.setattr(loader_module, "AHEAD_QUIET_S", 0.0)
    frames = [np.full((64, 64), i, np.uint16) for i in range(40)]
    shown = SlowMovie(FakeMovie(frames, "shown"), latency=0.05, max_concurrent=8)
    nxt = SlowMovie(FakeMovie(frames, "next"), latency=0.05, max_concurrent=8)
    loader = FrameLoader(FrameCache(budget=2**30), workers=4, analyse=lambda a: None)
    try:
        loader.prefetch(shown, range(40))
        ahead = loader.request(nxt, range(8), lambda r: None, AHEAD, stats=())
        time.sleep(0.05)
        t = time.perf_counter()
        view = loader.request(shown, [39], lambda r: None)
        assert wait_until(lambda: (loader.deliver(), not loader.busy())[1], 10)
        assert not ahead.waiting and not view.waiting
        start_view = min(s for f, s, _ in shown.log if f == 39)
        assert start_view - t < 0.03                              # a worker was free for it
        spans = [(s, e) for _, s, e in nxt.log]
        assert max(sum(s <= t0 < e for s, e in spans) for t0, _ in spans) <= AHEAD_READS
        last_ahead = max(e for _, e in spans)
        assert sum(s < last_ahead for f, s, _ in shown.log if f != 39) < 30   # well before the prefetch ends
    finally:
        loader.shutdown()


def test_reads_ahead_go_in_the_order_of_the_last_plan_one_movie_after_the_other(qapp, monkeypatch):
    """The movies read ahead are read in the order of the last plan of them (rank_ahead: the
    requests kept from an earlier plan too), one after the other: none of a movie starts while
    one ranked before it has frames still to start, so the next FOV is in memory before the
    rounds beside are read. Eager ones are not held back by the quiet time after the user's
    reads (only by those reads), until a step through the movie shown (calm_ahead)."""
    from stackview import loader as loader_module
    monkeypatch.setattr(loader_module, "AHEAD_QUIET_S", 0.4)
    frames = [np.full((64, 64), i, np.uint16) for i in range(8)]
    link = Link(8)
    movies = {name: SlowMovie(FakeMovie(frames, name), latency=0.03, link=link) for name in ("a", "b", "c")}
    for m in movies.values():
        m.read_concurrency = 2                                 # (a .dax: two reads of a movie at once)
    loader = FrameLoader(FrameCache(budget=2**30), workers=4, analyse=lambda a: None)
    try:
        loader.hold_ahead()                                    # (the quiet time: nothing starts yet)
        old = loader.request(movies["a"], range(4), lambda r: None, AHEAD, stats=(), rank=0)    # planned before
        mid = loader.request(movies["b"], range(4), lambda r: None, AHEAD, stats=(), rank=1)
        new = loader.request(movies["c"], range(4), lambda r: None, AHEAD, stats=(), rank=2)
        loader.rank_ahead({new: 0, old: 1, mid: 2})            # the last plan: c first
        assert wait_until(lambda: (loader.deliver(), all(r.done for r in (old, mid, new)))[1], 10)
        spans = {name: [(s, e) for _, s, e in m.log] for name, m in movies.items()}
        assert max(e for _, e in spans["c"]) <= min(s for s, _ in spans["a"]) + 0.03 + 0.01   # c, then a ...
        assert max(e for _, e in spans["a"]) <= min(s for s, _ in spans["b"]) + 0.03 + 0.01   # ... then b
        loader.cache.drop(movie_key(movies["c"]))
        view = loader.request(movies["a"], [6], lambda r: None)       # a frame the user waits for
        eager = loader.request(movies["c"], range(2), lambda r: None, AHEAD, stats=(), eager=True)
        assert wait_until(lambda: (loader.deliver(), view.done and eager.done)[1], 5)
        first = min(s for f, s, _ in movies["c"].log[-2:])
        assert first >= max(e for f, s, e in movies["a"].log if f == 6) - 0.01    # after the user's read ...
        assert first - max(e for f, s, e in movies["a"].log if f == 6) < 0.2      # ... not the quiet time after it
        loader.cache.drop(movie_key(movies["c"]))
        n = len(movies["c"].log)
        view = loader.request(movies["a"], [7], lambda r: None)
        calm = loader.request(movies["c"], range(2), lambda r: None, AHEAD, stats=(), eager=True)
        loader.calm_ahead()                                    # a step through the movie shown
        assert wait_until(lambda: (loader.deliver(), view.done and calm.done)[1], 5)
        first = min(s for f, s, _ in movies["c"].log[n:])
        assert first - max(e for f, s, e in movies["a"].log if f == 7) >= 0.4 - 0.02   # (the quiet time again)
    finally:
        loader.shutdown()


# ---- keyboard ---------------------------------------------------------------------------------------
def test_a_single_step_opens_sooner_than_quick_repeats(qapp, tmp_path):
    folder = tmp_path / "E" / "R1"
    folder.mkdir(parents=True)
    for i in range(6):
        (folder / f"m{i}.dax").write_bytes(b"")
    b = FileBrowser()
    b.opened = []
    b.open_requested.connect(lambda p: (b.opened.append((p, time.perf_counter())), setattr(b, "shown_path", p)))
    b.show()
    try:
        b.show_movie(str(folder / "m0.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m0.dax")
        pause(ui_browser.REPEAT_S)
        t = time.perf_counter()
        assert b.step_movie(+1)
        assert wait_until(lambda: b.opened, 1)
        assert b.opened[0][0] == str(folder / "m1.dax")
        assert 0.94 * ui_browser.QUICK_OPEN_MS / 1000 <= b.opened[0][1] - t < ui_browser.QUICK_OPEN_MS / 1000 + 0.06
        pause(ui_browser.REPEAT_S)
        b.opened.clear()
        t = time.perf_counter()
        b.step_movie(+1)
        pause(0.03)
        b.step_movie(+1)                                     # quick presses: only the last opens
        assert wait_until(lambda: b.opened, 1)
        pause(0.3)
        assert [p for p, _ in b.opened] == [str(folder / "m3.dax")]
        assert b.opened[0][1] - t >= ui_browser.OPEN_DELAY_MS / 1000
    finally:
        b.close()


@pytest.mark.parametrize("key", ["down", "ctrl+."])
def test_a_quick_burst_of_presses_opens_only_the_last_movie(qapp, tmp_path, key):
    """Tapped 3 times (90 ms down, 110 ms up: 5 taps a second), the first press opens nothing."""
    folder = tmp_path / "E" / "R1"
    folder.mkdir(parents=True)
    for i in range(12):
        (folder / f"m{i:02d}.dax").write_bytes(b"")
    b = FileBrowser()
    b.opened = []
    b.open_requested.connect(lambda p: (b.opened.append(p), setattr(b, "shown_path", p)))
    b.show()
    try:
        b.show_movie(str(folder / "m00.dax"))
        assert wait_until(lambda: b.tree.currentIndex().data() == "m00.dax")
        b.tree.setFocus()
        for _ in range(3):                                   # (again if the machine was too busy to tap)
            pause(ui_browser.REPEAT_S)
            b.opened.clear()
            start, gaps = b.tree.currentIndex().row(), []
            for k in range(3):
                if key == "down":
                    QTest.keyPress(b.tree, Qt.Key_Down)
                else:
                    b.step_movie(+1, Qt.Key_Period)          # Ctrl+. (the key held down)
                pause(0.09)
                QTest.keyRelease(b.tree, Qt.Key_Period if key == "ctrl+." else Qt.Key_Down)
                if k < 2:
                    t = time.perf_counter()
                    pause(0.11)
                    gaps.append(time.perf_counter() - t)
            assert wait_until(lambda: b.opened, 2)
            pause(0.3)
            if max(gaps) < 0.15:
                break
        assert b.opened == [str(folder / f"m{start + 3:02d}.dax")]
    finally:
        b.close()


@pytest.mark.async_open
def test_after_a_single_next_movie_the_movie_a_press_more_that_way_is_read_at_once(win, tmp_path, monkeypatch):
    """One Ctrl+. (not pressing on): the movie a press more that way goes on being read from the
    open on (eagerly), not after the quiet time after the open (AHEAD_QUIET_S, here 1 s): a
    second press ~0.7 s later finds it in memory, as with the StackView before."""
    from stackview import loader as loader_module
    monkeypatch.setattr(loader_module, "AHEAD_QUIET_S", 1.0)
    movies = fovs(tmp_path / "Exp" / "H1U2", 4)
    link = Link(4)
    nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.1, link=link))
    drawn = first_drawn(win, monkeypatch)
    win.open_path(movies[0])
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc, 10)
    assert wait_until(lambda: ahead_done(win, 1), 10)          # (the next FOV read ahead: the user looks a while)
    pause(1.5)
    win.browser.step_movie(+1)
    assert wait_until(lambda: win.doc.movie.path == movies[1] and win._ready_doc is win.doc, 5)
    image = next(t for p, t, _ in drawn if p == movies[1])
    assert wait_until(lambda: any(r.movie.path == movies[2] and r.done for _, r in win._ahead.values()), 5)
    ends = [e for name, f, s, e in link.log if name == os.path.basename(movies[2])]
    assert ends and max(ends) - image < 0.8, max(ends) - image                 # (not after the quiet time: >= 1 s)


@pytest.mark.async_open
def test_while_the_movie_shown_is_read_a_new_position_moves_the_planes_of_the_fovs_and_a_round_read_ahead_only(
        win, tmp_path, monkeypatch):
    """A movie opened by its path, not all in memory yet: the planes read ahead follow a step
    through z (after AHEAD_AFTER_MS) for the next and previous FOV and the same FOV in the next
    round (ui_main.AHEAD_MOVED), so that Ctrl+, after steps through z finds the previous FOV's
    planes in memory, as Ctrl+. finds the next one's; the same FOV in the previous round keeps
    those of where it opened until the movie shown is in memory (its own reading first: steps
    through z as quick as before the round neighbours were read ahead), then follows too."""
    monkeypatch.setattr(ui_main, "AHEAD_AFTER_MS", 300)
    monkeypatch.setattr(ui_main, "AHEAD_POLL_MS", 200, raising=False)
    rounds = {r: fovs(tmp_path / "Exp" / r, 5) for r in ("H0U1", "H1U2", "H2U3")}
    movies = rounds["H1U2"]
    link = Link(4)
    nas(win, monkeypatch, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.03, link=link))
    win.open_path(movies[2])
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc, 10)
    assert wait_until(lambda: ahead_done(win, 4), 10)          # (the FOVs and rounds beside it)

    def in_memory():                                            # (the movie shown all read)
        key = movie_key(win.doc.movie)
        return all((key, f) in win.cache for f in range(win.doc.movie.n_frames))

    def plans():
        return {r.movie.path: f for f, r in win._ahead.values()}
    assert not in_memory()
    planned = plans()
    moved = [movies[3], movies[1], rounds["H2U3"][2]]
    win.set_position(z=5)
    win.flush()
    assert wait_until(lambda: all(plans().get(p) != planned[p] for p in moved), 3), (plans(), planned)
    assert plans()[rounds["H0U1"][2]] == planned[rounds["H0U1"][2]] and not in_memory()     # (as it was, for now)
    before = next(r for _, r in win._ahead.values() if r.movie.path == movies[1])
    assert wait_until(lambda: before.done, 10)
    key = movie_key(before.movie)
    assert all((key, f) in win.cache for f in plans()[movies[1]])      # Ctrl+, now: in memory
    assert wait_until(in_memory, 30)
    assert wait_until(lambda: plans()[rounds["H0U1"][2]] != planned[rounds["H0U1"][2]], 3)
