"""Experiments in the Files dock (a folder of rounds: HAL's Experiments folder), on the
simulated lab NAS (slow_movie.SlowShare, experiments of real-sized rounds not on disk): every
round of an experiment shown is listed (loaded), the round of the focus first, then outward;
rounds whose listing is kept and current are not; the dock says how far it is; the listings
go between the reads the user waits for, after the reads ahead, and share the server with the
prefetch of the movie shown; one experiment at a time; shown again, or every two minutes, it
is checked again."""
import os
import subprocess
import sys
import threading
import time
from collections import Counter

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt

import slow_movie
from helpers import FakeMovie, wait_until
from slow_movie import NAS_SHARE, NAS_ZARR, Link, SlowMovie, SlowShare, round_entries
from stackview import browse, jobs, ui_browser
from stackview.browse import DAX, DIR, ZARR
from stackview.frame_cache import FrameCache, movie_key
from stackview.listing_cache import ListingCache
from stackview.loader import AHEAD, FrameLoader
from stackview.ui_browser import FileBrowser

PROJECT = "20261022_RPE1_hrct_full_3nM"


def pause(seconds):
    wait_until(lambda: False, seconds)


@pytest.fixture
def share_folders(monkeypatch):
    """Folders of tmp_path count as on a share (loaded, kept in the listing cache)."""
    monkeypatch.setattr(ui_browser, "is_slow", lambda path: True)


def browser(share, tmp_path, name="cfg", width=600):
    b = FileBrowser(lister=share.list_folder, stamp=share.stamp_folder, cache=ListingCache(str(tmp_path / name)))
    b.resize(width, 600)
    b.show()
    return b


def loaded(b, path, timeout=30):
    return wait_until(lambda: b.model.loaded_experiment() == (str(path), True), timeout)


def order(share, since=0.0):
    """Folder names in the order their listings began."""
    return [os.path.basename(p) for p, s, *_ in sorted(share.listings, key=lambda x: x[1]) if s >= since]


class Movie(FakeMovie):
    """A FakeMovie with a file on the share (path) that can be checked for a change on disk."""

    def __init__(self, frames, path):
        super().__init__(frames, os.path.basename(path))
        self.path = path

    def check_changed(self):
        return False


# ---- what an experiment is ---------------------------------------------------------------------
def test_experiments_are_told_by_their_listing():
    """A folder of sub-folders only, one of them named as HAL names rounds; or, by what is known
    of its sub-folders (listed, or in the listing cache), two at least holding movies, at least
    half of those known, none known holding folders only, none named Experiments: not a share
    root (projects), a project (Experiments, analysis), a round, nor a project or share root
    with a folder of movies among its sub-folders (beads, a test folder)."""
    rounds = [("H0C1", DIR), ("H1C2", DIR), ("H10C11", DIR)]
    assert browse.is_experiment(rounds) and browse.is_experiment([("H1U2", DIR), ("notes", DIR)])
    assert not browse.is_experiment(rounds + [("Conv_zscan_000.dax", DAX)])            # a round
    assert not browse.is_experiment([("Conv_zscan_000.zarr", ZARR)]) and not browse.is_experiment([])
    projects = [("20261022_RPE1_hrct_full_3nM", DIR), ("20261101_hrct_h1", DIR)]
    assert not browse.is_experiment(projects)                                           # a share root
    assert not browse.is_experiment([("Experiments", DIR), ("analysis", DIR)])          # a project
    named = [("round_a", DIR), ("round_b", DIR), ("round_c", DIR)]
    assert browse.is_experiment(named, known={"round_a": {DAX}, "round_b": {DAX, DIR}}.get)
    assert not browse.is_experiment(named, known={"round_b": {DAX}}.get)                # (one says little)
    assert not browse.is_experiment(named, known={"round_a": {DAX}, "round_b": {ZARR}, "round_c": {DIR}}.get)
    assert not browse.is_experiment(named + [("x", DIR), ("y", DIR)], known={
        "round_a": {DAX}, "round_b": {DAX}, "round_c": set(), "x": set(), "y": set()}.get)    # (most hold none)
    beads = [("Experiments", DIR), ("beads", DIR), ("calibration", DIR)]                 # a project, movies beside
    assert not browse.is_experiment(beads, known={"beads": {DAX}, "calibration": {ZARR}}.get)
    share_root = projects + [("20260301_test", DIR)]                                   # a test folder of movies
    assert not browse.is_experiment(share_root, known={"20260301_test": {DAX}}.get)
    assert not browse.is_experiment(share_root, known={"20260301_test": {DAX}, "20261101_hrct_h1": {DAX},
                                                       "20261022_RPE1_hrct_full_3nM": {DIR}}.get)
    assert not browse.is_experiment([("H1C2x", DIR), ("xH1C2", DIR)])
    assert not browse.is_experiment([(f"H{i}C{i + 1}", DIR) for i in range(browse.EXPERIMENT_MAX + 1)])
    s = "\\\\192.0.2.10\\Lab_NAS_8"
    assert browse.experiment_name(f"{s}\\{PROJECT}\\Experiments") == PROJECT
    assert browse.experiment_name(f"{s}\\{PROJECT}\\experiments\\") == PROJECT
    assert browse.experiment_name("D:\\data\\rounds of today") == "rounds of today"


# ---- loading -----------------------------------------------------------------------------------
@pytest.mark.parametrize("kind,count,movies,scale", [("zarr", 40, 210, 0.05), ("dax", 91, 300, 0.02)])
def test_an_experiment_shown_lists_every_round_from_the_focus_outward(qapp, tmp_path, share_folders,
                                                                       kind, count, movies, scale):
    """A movie opened by path in round k: the dock shows its experiment and lists its round,
    then every other round, one at a time, k+1, k-1, k+2, k-2, ...; loading takes about the
    rounds' listing time alone. Loaded rounds expand at once, with no listing."""
    share = SlowShare(scale=scale)
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, count, movies, kind)
    b = browser(share, tmp_path)
    try:
        k = count // 2
        movie = os.path.join(rounds[k], f"Conv_zscan_009.{kind}")
        t = time.monotonic()
        b.show_movie(movie)                                    # (opened by path: the dock goes to its experiment)
        assert loaded(b, exp)
        took = time.monotonic() - t
        m = b.model
        names = order(share)
        assert names[:2] == ["Experiments", os.path.basename(rounds[k])]       # (the reveal: its round)
        nearest = [k + d for i in range(1, count) for d in (i, -i) if 0 <= k + d < count]
        assert names[2:] == [os.path.basename(rounds[i]) for i in nearest]      # each once, outward
        assert max(share.peak.values()) == 1                                    # one at a time
        alone = sum(share.cold_delay(r) for r in rounds) * scale
        assert took < 1.5 * alone + 0.02 * count, (took, alone)
        assert b.tree.currentIndex().data() == f"Conv_zscan_009.{kind}"
        n = len(share.listings)
        idx = m.find(rounds[k + 3])
        assert m.node(idx).state == ui_browser.LISTED and not b.tree.isExpanded(idx)
        b.tree.expand(idx)
        assert m.rowCount(idx) == movies                                         # at once,
        assert wait_until(lambda: m.node(idx).fresh, 2)                          # checked: current
        pause(0.2)
        assert len(share.listings) == n                                          # no listing
    finally:
        b.close()


def test_rounds_found_current_are_not_listed_new_and_changed_ones_are(qapp, tmp_path, share_folders):
    """Next session: a round whose listing is kept with its modification time of now (one
    quick request) is current: not listed. A round recorded into since (its modification
    time changed) and a new round are listed; so is a round kept by an older StackView
    (no modification time)."""
    share = SlowShare(scale=0.05)
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 40, 210)
    b = browser(share, tmp_path)
    try:
        b.set_root(str(exp))
        assert loaded(b, exp)
        b.save_listings()
    finally:
        b.close()
    share.add_entries(rounds[7], ["Conv_zscan_210.zarr\\", "Conv_zscan_210.xml"])       # acquired since
    new = os.path.join(str(exp), "H40C41")
    share.add_folder(new, round_entries(12))
    share.add_entries(str(exp), ["H40C41\\"])                                             # a new round
    old = ListingCache(str(tmp_path / "cfg"))
    old.put(rounds[30], share.list_folder(rounds[30]))                                     # (no time: an older StackView's)
    assert old.save()
    share.listings.clear()
    share.stamps.clear()
    b = browser(share, tmp_path)
    try:
        b.restore_root(str(exp))
        assert loaded(b, exp)
        pause(0.2)
        assert sorted(order(share)) == ["Experiments", "H30C31", "H40C41", "H7C8"]
        assert len(share.stamps) == 1 + 39 + 3                 # the rounds kept: one request each (and the
        #                                                        folders listed, theirs before: a change made meanwhile)
        m = b.model
        idx = m.find(rounds[12])                               # current: expands at once from the cache
        b.tree.expand(idx)
        assert m.rowCount(idx) == 210 and wait_until(lambda: m.node(idx).fresh, 2)
        assert m.rowCount(m.find(rounds[7])) == 0 or len(b.model.node(m.find(rounds[7])).children) == 211
        b.tree.expand(m.find(rounds[7]))
        assert m.rowCount(m.find(rounds[7])) == 211
        pause(0.2)
        assert sorted(order(share)) == ["Experiments", "H30C31", "H40C41", "H7C8"]
    finally:
        b.close()


def test_the_dock_says_how_far_an_experiment_loads_and_nothing_for_one_all_current(qapp, tmp_path, share_folders,
                                                                                  monkeypatch):
    """While an experiment loads, the dock says so: "Loading <project>: 12/40 rounds" with a
    spinner (the project: the folder above Experiments), the round being listed has a busy
    mark; when done it says "Loaded" a moment, then the line goes. An experiment all current
    (its rounds' modification times only) shows no line at all (no flicker). At 240 px (the
    dock in a 1100x700 window) the line takes two lines, not cut."""
    monkeypatch.setattr(ui_browser, "LOAD_DONE_MS", 600)
    share = SlowShare(scale=0.05)                              # 40 x 0.44 s x 0.05: ~0.9 s
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 40, 210)
    b = browser(share, tmp_path)
    seen, marks, spinning = [], set(), []
    m = b.model
    busy, folder = m._icons["busy"].cacheKey(), m._icons[DIR].cacheKey()
    try:
        b.set_root(str(exp))

        def look():
            text = b.loading_text()
            if text and (not seen or seen[-1] != text):
                seen.append(text)
                if text.startswith("Loading"):
                    spinning.append(b.loading.spinner.spinning())
            for r in range(m.rowCount()):
                key = m.index(r, 0).data(Qt.DecorationRole).cacheKey()
                if key == busy:
                    marks.add(m.index(r, 0).data())
                else:
                    assert key == folder
            return m.loaded_experiment() == (str(exp), True)
        assert wait_until(look, 20)
        assert seen and seen[0].startswith(f"Loading {PROJECT}: ") and seen[0].endswith("/40 rounds"), seen
        assert any(t == f"Loading {PROJECT}: 20/40 rounds" for t in seen) or len(seen) > 3
        assert all(spinning) and len(marks) >= 5
        assert wait_until(lambda: b.loading_text() == f"Loaded {PROJECT}: 40 rounds", 1)
        assert not b.loading.spinner.spinning() and b.loading.label.toolTip() == f"Loaded {PROJECT}: 40 rounds"
        assert wait_until(lambda: b.loading_text() == "", 2)  # (then it goes)
        assert all(m.index(r, 0).data(Qt.DecorationRole).cacheKey() == folder for r in range(m.rowCount()))
        b.save_listings()
    finally:
        b.close()
    share.listings.clear()
    b = browser(share, tmp_path, width=240)                    # next session: all current
    try:
        b.restore_root(str(exp))
        shown = []
        assert wait_until(lambda: (shown.append(b.loading.isVisibleTo(b)),
                                   b.model.loaded_experiment() == (str(exp), True))[1], 5)
        pause(0.5)
        assert not any(shown) and b.loading_text() == "" and order(share) == ["Experiments"]
        share.add_entries(str(exp), ["H40C41\\"])                # a round more: loading at 240 px
        share.add_folder(os.path.join(str(exp), "H40C41"), round_entries(210))
        listed = threading.Event()                             # (its listing lasts until the line is looked at)
        real = b.model._lister.list_folder
        monkeypatch.setattr(b.model._lister, "list_folder", lambda path: (
            os.path.basename(path) != "H40C41" or listed.wait(10), real(path))[1])
        b.refresh()
        assert wait_until(lambda: b.loading_text(), 3)
        label, fm = b.loading.label, b.loading.label.fontMetrics()
        for width in (240, 150):                               # (the dock, and narrower: two lines)
            b.resize(width, 600)
            pause(0.05)
            text = b.loading_text()
            lines = text.split("\n")
            assert all(fm.horizontalAdvance(line) <= label.width() for line in lines), (text, label.width())
            assert lines[-1].endswith("40/41 rounds") and (PROJECT in text or "…" in text), text
            one = fm.horizontalAdvance(f"Loading {PROJECT}: 40/41 rounds") <= label.width()
            assert len(lines) == (1 if one else 2)
            assert label.toolTip() == f"Loading {PROJECT}: 40/41 rounds"
        assert len(lines) == 2
        listed.set()
        assert wait_until(lambda: b.loading_text() and label.toolTip() == f"Loaded {PROJECT}: 41 rounds", 3)
    finally:
        b.close()


def test_the_modification_times_alone_never_show_the_line_and_its_count_never_goes_back(qapp, tmp_path, share_folders,
                                                                                    monkeypatch):
    """An experiment all current needs only its rounds' modification times: 91 rounds at 4 ms
    each take longer than LOAD_NOTE_MS, and still no line shows (it says something only once
    rounds are listed). F5 while rounds are listed (the line shown): the count goes on from
    where it was while the times are asked again, never back to 0."""
    monkeypatch.setattr(slow_movie, "FOLDER_STAT_S", 0.004)
    share = SlowShare(scale=1.0)
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 91, 300, kind="dax")
    cache = ListingCache(str(tmp_path / "cfg"))
    for p in rounds + [str(exp)]:                              # every round kept, current
        cache.put(p, share._list(share._key(p), p), share._virtual[share._key(p)][1])
    assert cache.save()
    b = browser(share, tmp_path)
    m = b.model
    try:
        t = time.monotonic()
        b.restore_root(str(exp))
        shown = []
        assert wait_until(lambda: (shown.append(b.loading.isVisibleTo(b)),
                                   m.loaded_experiment() == (str(exp), True))[1], 10)
        assert time.monotonic() - t > ui_browser.LOAD_NOTE_MS / 1000 and len(share.stamps) >= 91
        pause(0.5)
        assert not any(shown) and b.loading_text() == "" and order(share) == ["Experiments"]
        for r in rounds[40:52]:                                # 12 rounds acquired into since
            share.add_entries(r, ["Conv_zscan_300.dax", "Conv_zscan_300.inf"])
        t = time.monotonic()
        b.refresh()
        counts, refreshed = [], 0

        def look():
            text = b.loading_text().replace("\n", " ")
            if text.startswith("Loading"):
                counts.append(int(text.split(": ")[1].split("/")[0]))
            return m.loaded_experiment() == (str(exp), True)
        assert wait_until(lambda: look() or (counts and len([n for n in order(share, t) if n[0] == "H"]) >= 2), 20)
        while not look() and refreshed < 3:                        # F5 during the load, now and then
            b.refresh()
            refreshed += 1
            wait_until(look, 1.0)
        assert wait_until(look, 20) and refreshed
        assert counts and counts == sorted(counts) and counts[0] >= 79, counts
        assert sorted(n for n in order(share, t) if n[0] == "H") == sorted(os.path.basename(r) for r in rounds[40:52])
    finally:
        b.close()


def test_the_loading_line_shows_and_goes_below_the_list_without_moving_it(qapp, tmp_path, share_folders, monkeypatch):
    """The line is below the list, its room kept while an experiment is shown: when it shows,
    and when it goes, the list's rows stay where they are (a click then would land on another
    row)."""
    monkeypatch.setattr(ui_browser, "LOAD_DONE_MS", 300)
    share = SlowShare(scale=0.05)
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 40, 210)
    b = browser(share, tmp_path, width=240)
    try:
        b.set_root(str(exp))
        seen = []

        def look():
            seen.append((b.loading_text() != "", b.tree.mapTo(b, QPoint(0, 0)).y(), b.tree.height()))
            return seen[-1][0]
        assert wait_until(look, 10)                                # it shows ...
        assert wait_until(lambda: (look(), b.model.loaded_experiment() == (str(exp), True))[1], 20)
        assert wait_until(lambda: not look(), 3)                   # ... and goes
        pause(0.2)
        look()
        assert len({y for _, y, _ in seen}) == 1, seen             # the list never moved
        last = max(i for i, (on, _, _) in enumerate(seen) if on)
        assert seen[-1][2] == seen[last][2] and not seen[-1][0]    # (nor changed size when it went)
        assert b.tree.mapTo(b, QPoint(0, 0)).y() < b.loading.mapTo(b, QPoint(0, 0)).y()
    finally:
        b.close()


# ---- the NAS: the user's reads first --------------------------------------------------------------
class Load:
    """A source of the gate (as a FrameLoader is) with the load activity given."""

    def __init__(self):
        self.user, self.user_at, self.ahead, self.ahead_at, self.prefetch = False, 0.0, False, 0.0, False

    def servers(self):
        return ["\\\\nas"]

    def activity(self, server):
        return self.user or self.ahead or self.prefetch, max(self.user_at, self.ahead_at), self.ahead_at

    def load_activity(self, server):
        return self.user, self.user_at, self.ahead, self.ahead_at, self.prefetch


def test_the_gate_lets_an_experiments_listing_go_between_the_users_reads(monkeypatch):
    """jobs.Gate.wait_load: never while reads the user waits for or reads ahead are queued or
    running, nor LIST_QUIET_S after such a read or the user's last action (QUIET_S after reads
    ahead); while the movie shown is prefetched, PREFETCH_SLICE_S after the last background
    listing there; the idle rule of listings ahead (USER_QUIET_S: 30 s) is not its rule."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.5)
    gate, src = jobs.Gate(), Load()
    gate.add(src)
    assert gate.wait_load("\\\\nas") == 0
    src.user = True
    assert gate.wait_load("\\\\nas") == jobs.POLL_S
    src.user, src.user_at = False, time.monotonic() - 0.5
    assert 0.9 <= gate.wait_load("\\\\nas") <= 1.0 and gate.wait("\\\\nas") > 25    # (listings ahead: 30 s)
    src.user_at, src.ahead = 0.0, True
    assert gate.wait_load("\\\\nas") == jobs.POLL_S
    src.ahead, src.ahead_at = False, time.monotonic()
    assert jobs.QUIET_S - 0.05 <= gate.wait_load("\\\\nas") <= jobs.QUIET_S
    src.ahead_at, src.prefetch = 0.0, True
    assert gate.wait_load("\\\\nas") == 0                      # (no listing yet: one may go)
    assert gate._begin_listing("\\\\nas")
    gate._end_listing("\\\\nas")
    assert jobs.PREFETCH_SLICE_S - 0.05 <= gate.wait_load("\\\\nas") <= jobs.PREFETCH_SLICE_S    # the prefetch's slice
    assert gate.wait_load("\\\\elsewhere") == 0
    src.prefetch = False
    assert gate.wait_load("\\\\nas") == 0
    gate.user_active()                                         # a click in the window
    assert 1.4 <= gate.wait_load("\\\\nas") <= 1.5
    gate.calm_load(3.0)                                        # (the window just opened)
    assert 2.9 <= gate.wait_load("\\\\nas") <= 3.0


LOAD_CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from stackview import jobs


class Reads:
    until = time.monotonic() + float(sys.argv[3])
    def servers(self):
        return ["\\nas"]
    def activity(self, server):
        now = time.monotonic()
        return now < self.until, min(now, self.until)
    def load_activity(self, server):
        now = time.monotonic()
        return now < self.until, min(now, self.until), False, 0.0, False


reads = Reads()
jobs.gate.add(reads)
jobs.gate.share(sys.argv[2])
jobs.gate.poke()
print("reading", flush=True)
time.sleep(float(sys.argv[3]) + 3.0)
"""


def test_another_windows_reads_hold_back_an_experiments_listings(tmp_path, monkeypatch):
    """The NAS is one connection of the PC: frames another StackView window of the user waits
    for (the same settings folder) hold this window's experiment listings back too, and LIST_QUIET_S
    after them."""
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.0)
    cfg = str(tmp_path / "cfg")
    here = jobs.Gate()
    here.share(cfg)
    app = os.path.dirname(os.path.dirname(os.path.abspath(jobs.__file__)))
    other = subprocess.Popen([sys.executable, "-B", "-c", LOAD_CHILD, app, cfg, "1.5"], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "reading"
        t = time.monotonic()
        assert wait_until(lambda: here.wait_load("\\nas") > 0 and here._others[1], 2)
        assert wait_until(lambda: here.wait_load("\\nas") == 0, 5)
        assert time.monotonic() - t >= 1.5 + 1.0 - 0.5          # its reads, then LIST_QUIET_S (the other's clock)
        assert here.wait_load("\\elsewhere") == 0
    finally:
        other.kill()
        other.wait(5)
        other.stdout.close()
        here.unshare(every=True)


STEP_CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from stackview import jobs


class Reads:
    busy = False
    def servers(self):
        return ["\\nas"]
    def activity(self, server):
        return self.busy, time.monotonic()
    def load_activity(self, server):
        return self.busy, time.monotonic(), False, 0.0, False


reads = Reads()
jobs.gate.add(reads)
jobs.gate.share(sys.argv[2])
jobs.gate.poke()
print("sharing", flush=True)
sys.stdin.readline()
reads.busy = True                      # a step through z: planes the user waits for, asked now
jobs.gate.poke()
mine = os.path.join(sys.argv[2], "gate", f"{os.getpid()}.json")
end = time.monotonic() + 5
while time.monotonic() < end:          # (once its state says so)
    try:
        with open(mine, encoding="utf-8") as f:
            if json.load(f)["load"]["\\nas"][0]:
                break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(0.005)
print("busy", flush=True)
time.sleep(5)
"""


def test_just_before_a_listing_begins_the_other_windows_are_read_afresh(tmp_path, monkeypatch):
    """The other windows' states are read by the sharing thread now and then (SHARE_S); just
    before a background listing begins (Pool._still_free), they are read afresh: a step the
    user made in another window a moment before (planes asked for) holds the listing back,
    which may not begin then (a listing cannot be stopped: the step would wait for it)."""
    monkeypatch.setattr(jobs, "SHARE_S", 5.0)                  # (what the sharing thread read: old)
    cfg = str(tmp_path / "cfg")
    here = jobs.Gate()
    here.share(cfg)
    monkeypatch.setattr(jobs, "gate", here)
    app = os.path.dirname(os.path.dirname(os.path.abspath(jobs.__file__)))
    other = subprocess.Popen([sys.executable, "-B", "-c", STEP_CHILD, app, cfg], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
    pool = jobs.Pool("stackview-test", quiet=True)
    job = jobs.Job(lambda: None, "\\\\nas\\share\\Experiments\\H1C2", background=True)
    job.server, job.rule = "\\nas", "load"
    try:
        assert other.stdout.readline().strip() == "sharing"
        assert here.wait_load("\\nas") in (0, jobs.POLL_S)       # (the sharing thread reads them: none yet)
        assert wait_until(lambda: any(n.endswith(".json") for n in os.listdir(os.path.join(cfg, "gate"))), 5)
        #                                                        (the other's state: idle)
        assert pool._still_free(job)
        other.stdin.write("\n")
        other.stdin.flush()
        assert other.stdout.readline().strip() == "busy"
        assert not pool._still_free(job)                       # read afresh: the step holds it back
    finally:
        other.kill()
        other.wait(5)
        other.stdout.close()
        other.stdin.close()
        here.unshare(every=True)


TURNS_CHILD = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
from stackview import jobs
jobs.gate.share(sys.argv[2])
print("sharing", flush=True)
ran, end = [], time.monotonic() + float(sys.argv[3])
while time.monotonic() < end:
    if jobs.gate.wait_load("\\nas") > 0:
        time.sleep(0.01)
    elif jobs.gate._begin_listing("\\nas", hooks=False):
        t = time.time()
        time.sleep(0.25)
        ran.append((t, time.time()))
        jobs.gate._end_listing("\\nas")
print(json.dumps(ran), flush=True)
jobs.gate.unshare(every=True)
"""


def take_turns(gate, seconds):
    """Experiment listings of 0.25 s back to back on \\nas for `seconds`: [(start, end)] of those
    that ran (time.time)."""
    ran, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        if gate.wait_load("\\nas") > 0:
            time.sleep(0.01)
        elif gate._begin_listing("\\nas", hooks=False):
            t = time.time()
            time.sleep(0.25)
            ran.append((t, time.time()))
            gate._end_listing("\\nas")
    return ran


def test_two_windows_loading_experiments_on_one_server_take_turns(tmp_path):
    """One background listing at a time per server across the user's windows (a named mutex):
    a window whose listings run back to back (its experiment loading) gives way, once one
    ends, to another window waiting to list there, so that both load (not one only after the
    other's whole load); and the server is not left idle at each turn: the window waiting
    takes the mutex as soon as the other's listing ends (it waits on it), rather than noticing
    that end by reading the other's state (~0.35 s later)."""
    import json
    cfg = str(tmp_path / "cfg")
    here = jobs.Gate()
    here.share(cfg)
    app = os.path.dirname(os.path.dirname(os.path.abspath(jobs.__file__)))
    other = subprocess.Popen([sys.executable, "-B", "-c", TURNS_CHILD, app, cfg, "4.5"], stdout=subprocess.PIPE,
                             text=True)
    try:
        assert other.stdout.readline().strip() == "sharing"
        time.sleep(0.5)                                        # (its listings run back to back)
        mine = take_turns(here, 3.5)
        theirs = json.loads(other.stdout.readline())
        assert len(mine) >= 3 and len(theirs) >= 3, (mine, theirs)
        both = sorted([(s, e, "here") for s, e in mine] + [(s, e, "other") for s, e in theirs])
        assert all(s >= e0 - 0.01 for (_, e0, _), (s, _, _) in zip(both, both[1:])), both     # (never two at once)
        turns = [s - e0 for (_, e0, w0), (s, _, w) in zip(both, both[1:]) if w != w0 and s < mine[-1][1]]
        assert len(turns) >= 4 and np.median(turns) < 0.1, turns
    finally:
        other.kill()
        other.wait(5)
        other.stdout.close()
        here.unshare(every=True)


def test_an_experiments_listings_go_between_the_reads_the_user_waits_for(qapp, tmp_path, share_folders, monkeypatch):
    """A listing that began cannot be stopped and holds the NAS up: an experiment's listings
    do not start while frames the user waits for are read there, nor LIST_QUIET_S after (a
    z step needing planes, in the middle of loading); the reads ahead go first. The listings
    ahead's idle rule (30 s after the user) is not theirs: loading goes on a moment after."""
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 0.4)
    share = SlowShare(scale=0.2)                               # a round: 0.09 s
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 12, 210)
    frames = [np.zeros((8, 8), np.uint16)] * 200
    movie = SlowMovie(Movie(frames, str(tmp_path / "m.dax")), latency=0.04, link=Link(4, share.server))
    loader = FrameLoader(FrameCache(budget=2**30), workers=4)
    b = browser(share, tmp_path)
    try:
        req = loader.request(movie, range(40), lambda r: None)   # the user waits for them (~0.4 s)
        b.set_root(str(exp))
        assert wait_until(lambda: (loader.deliver(), req.done)[1], 5)
        last = max(e for _, _, e in movie.log) - time.perf_counter() + time.monotonic()
        assert wait_until(lambda: len(order(share)) >= 4, 5)
        firsts = sorted(s for p, s, *_ in share.listings if os.path.basename(p) != "Experiments")
        assert firsts[0] >= last + 0.4 - 0.03, (firsts[0] - last)           # LIST_QUIET_S after the reads
        assert firsts[0] - last < 0.4 + 0.3                                  # (not 30 s)
        t = time.monotonic()
        step = loader.request(movie, range(100, 120), lambda r: None)       # a z step in the middle of loading
        assert wait_until(lambda: (loader.deliver(), step.done)[1], 5)
        read = [(s, e) for f, s, e in movie.log if 100 <= f < 120]
        s0 = min(s for s, _ in read) - time.perf_counter() + time.monotonic()
        e0 = max(e for _, e in read) - time.perf_counter() + time.monotonic()
        during = [(s, e) for p, s, e, c in share.listings if s > t + 0.02 and c]
        assert all(s >= e0 + 0.4 - 0.03 for s, e in during), (s0, e0, during)   # none began during the step, nor 0.4 s after
        other = SlowMovie(Movie(frames, str(tmp_path / "n.dax")), latency=0.05, link=Link(4, share.server))
        ahead = loader.request(other, range(16), lambda r: None, AHEAD, stats=())     # reads ahead: before them
        t1 = time.monotonic()
        assert wait_until(lambda: (loader.deliver(), ahead.done)[1], 5)
        ahead_end = max(e for _, _, e in other.log) - time.perf_counter() + time.monotonic()
        assert loaded(b, exp, 10)
        after = [s for p, s, e, c in share.listings if s > t1 + 0.02 and c]
        assert after and all(s >= ahead_end - 0.03 for s in after)
        assert sorted(order(share)) == sorted(["Experiments"] + [os.path.basename(r) for r in rounds])
    finally:
        b.close()
        loader.shutdown()


def test_an_experiment_and_the_prefetch_of_the_movie_shown_share_the_server(qapp, tmp_path, share_folders, monkeypatch):
    """The movie shown is prefetched while the experiment loads (the NAS as measured, at a
    quarter of the time): after each listing the prefetch has PREFETCH_SLICE_S of the server,
    so the movie is read within 1.5x its time alone, while rounds are listed meanwhile; and as
    a listing holds every read up, the experiment is loaded as soon as both can be (their
    times alone added: the server is not left idle)."""
    scale = 0.25
    monkeypatch.setattr(jobs, "PREFETCH_SLICE_S", 2.0 * scale)
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.5 * scale)
    lat = NAS_ZARR["latency"] * scale

    def run(movie_on, exp_on, tag):
        share = SlowShare(**{**NAS_SHARE, "scale": scale})
        exp = tmp_path / tag / "Experiments"
        share.experiment(exp, 40, 210)
        movie = SlowMovie(Movie([np.zeros((8, 8), np.uint16)] * 120, str(tmp_path / tag / "m.zarr")), latency=lat,
                          link=Link(4, share.server))
        loader = FrameLoader(FrameCache(budget=2**30), workers=4)
        b = browser(share, tmp_path, tag)
        monkeypatch.setattr(jobs.gate, "_ended", {})            # (the listings of the run before)
        t0, movie_t, exp_t = time.monotonic(), None, None
        try:
            if movie_on:
                loader.prefetch(movie, range(120))
            if exp_on:
                b.set_root(str(exp))

            def done():
                nonlocal movie_t, exp_t
                loader.deliver()
                if movie_on and movie_t is None and not loader.busy():
                    movie_t = time.monotonic() - t0
                if exp_on and exp_t is None and b.model.loaded_experiment() == (str(exp), True):
                    exp_t = time.monotonic() - t0
                return (movie_t is not None or not movie_on) and (exp_t is not None or not exp_on)
            assert wait_until(done, 60)
            during = sum(e < t0 + movie_t for _, s, e, c in share.listings if c) if movie_on and exp_on else 0
            return movie_t, exp_t, during
        finally:
            b.close()
            loader.shutdown()
    movie_alone = run(True, False, "m")[0]
    exp_alone = run(False, True, "e")[1]
    movie_both, exp_both, during = run(True, True, "b")
    assert movie_both <= 1.5 * movie_alone, (movie_both, movie_alone)
    assert during >= movie_both / (jobs.PREFETCH_SLICE_S + 0.5 * scale) / 2, during      # rounds listed meanwhile
    assert exp_both <= 1.15 * (movie_alone + exp_alone), (exp_both, movie_alone, exp_alone)


# ---- one experiment at a time; kept current ---------------------------------------------------------
def two_projects(share, root, rounds=16):
    """root\\P1\\Experiments and root\\P2\\Experiments (folders of the share only)."""
    share.add_folder(str(root), ["P1\\", "P2\\"])
    out = []
    for p in ("P1", "P2"):
        share.add_folder(os.path.join(str(root), p), ["Experiments\\", "analysis\\"])
        share.add_folder(os.path.join(str(root), p, "analysis"), [])
        out.append(share.experiment(os.path.join(str(root), p, "Experiments"), rounds, 210))
    return out


def test_another_experiment_shown_stops_loading_the_first_and_coming_back_resumes(qapp, tmp_path, share_folders):
    """One experiment loads at a time: expanding another one stops the first after the
    listing in progress (none of its rounds is listed after); coming back to it lists only
    the rounds it had not listed (the others are found current)."""
    share = SlowShare(scale=0.3)                               # a round: 0.13 s
    root = tmp_path / "share"
    a, c = two_projects(share, root)
    b = browser(share, tmp_path)
    m = b.model
    try:
        b.set_root(str(root))
        assert wait_until(lambda: m.rowCount() == 2)
        for p in ("P1", "P2"):
            b.tree.expand(m.find(str(root / p)))
        assert wait_until(lambda: m.rowCount(m.find(str(root / "P2"))) == 2, 3)
        ea, ec = m.find(str(root / "P1" / "Experiments")), m.find(str(root / "P2" / "Experiments"))
        b.tree.expand(ea)
        assert wait_until(lambda: len([n for n in order(share) if n.startswith("H")]) >= 3, 5)
        b.tree.expand(ec)                                      # another experiment shown
        t = time.monotonic()
        assert loaded(b, root / "P2" / "Experiments", 10)
        listed_a = [p for p, s, *_ in share.listings if os.path.dirname(p) == str(root / "P1" / "Experiments")]
        late = [p for p, s, *_ in share.listings if os.path.dirname(p) == str(root / "P1" / "Experiments") and s > t]
        assert len(late) <= 1 and 3 <= len(listed_a) < 16      # (the one in progress, if it had just begun)
        assert all(r in [p for p, *_ in share.listings] for r in c)
        b.tree.collapse(ea)
        b.tree.expand(ea)                                      # back to the first: the rest only
        assert loaded(b, root / "P1" / "Experiments", 10)
        again = [p for p, *_ in share.listings if os.path.dirname(p) == str(root / "P1" / "Experiments")]
        assert sorted(again) == sorted(a)                      # each round once in all
    finally:
        b.close()


def test_an_experiment_shown_again_or_every_two_minutes_is_checked_again(qapp, tmp_path, share_folders, monkeypatch):
    """Shown again (expanded again, F5) an experiment's folder is listed again (new rounds)
    and its rounds' modification times asked: new and changed rounds are listed. Every
    EXPERIMENT_RECHECK_S while it is shown, the same, quietly (no line) and as listings
    ahead (USER_QUIET_S after the user), never interrupting the user."""
    monkeypatch.setattr(ui_browser, "EXPERIMENT_RECHECK_S", 1.0)
    monkeypatch.setattr(ui_browser, "EXPERIMENT_FRESH_S", 0.0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 1.0)
    share = SlowShare(scale=0.2)
    root = tmp_path / "share"
    a, _ = two_projects(share, root, rounds=8)
    exp = root / "P1" / "Experiments"
    b = browser(share, tmp_path)
    m = b.model
    try:
        b.set_root(str(root))
        assert wait_until(lambda: m.rowCount() == 2)
        b.tree.expand(m.find(str(root / "P1")))
        assert wait_until(lambda: m.find(str(exp)).isValid(), 3)
        ea = m.find(str(exp))
        b.tree.expand(ea)
        assert loaded(b, exp, 5)
        share.add_entries(a[3], ["Conv_zscan_210.zarr\\"])     # acquired into meanwhile
        share.add_folder(os.path.join(str(exp), "H8C9"), round_entries(20))
        share.add_entries(str(exp), ["H8C9\\"])                # a new round
        b.tree.collapse(ea)
        t = time.monotonic()
        b.tree.expand(ea)                                      # shown again
        assert wait_until(lambda: m.rowCount(ea) == 9, 3) and loaded(b, exp, 5)
        assert sorted(order(share, t)) == ["Experiments", "H3C4", "H8C9"]
        share.add_entries(a[5], ["Conv_zscan_210.zarr\\"])     # the round being acquired, again
        jobs.gate.user_active()
        t = time.monotonic()
        texts = []
        assert wait_until(lambda: texts.append(b.loading_text()) or "H5C6" in order(share, t), 6)
        start = [s for p, s, *_ in share.listings if s > t and os.path.basename(p) == "H5C6"][0]
        assert start - t >= 1.0 - 0.05                         # (the idle rule: after the user, USER_QUIET_S)
        assert "Experiments" in order(share, t) and not any(x.startswith("Loading") for x in texts)   # (quietly)
    finally:
        b.close()


def test_a_rounds_listing_ending_after_the_dock_moved_on_is_kept(qapp, tmp_path, share_folders):
    """A cold listing that began cannot be stopped (0.4-1 s of the NAS): the round of the
    experiment left (the path bar, Up, a movie of another project) whose listing ends after
    the dock shows another folder is still kept in the listing cache, so that coming back the
    round is found current, not listed again."""
    share = SlowShare(scale=0.5)                               # a round: 0.22 s
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 10, 210)
    b = browser(share, tmp_path)
    m = b.model
    try:
        b.set_root(str(exp))
        running = []
        assert wait_until(lambda: running or running.extend(
            c.path for c in (m.root.children if m.root else []) if c.job is not None and c.job.running), 10)
        b.set_root(str(tmp_path))                              # elsewhere, while it is listed
        assert wait_until(lambda: running[0] in [p for p, *_ in share.listings], 5)
        assert wait_until(lambda: m.cache.has(running[0]), 2)       # (delivered: kept, not shown)
        assert m.cache.get(running[0]) == share.list_folder(running[0])
        n = len(share.listings)
        b.set_root(str(exp))                                   # back: found current
        assert loaded(b, exp, 20)
        assert running[0] not in [p for p, *_ in share.listings[n:]]
    finally:
        b.close()


def test_loading_paused_while_the_share_does_not_answer_goes_on_once_it_does(qapp, tmp_path, share_folders,
                                                                           monkeypatch):
    """The share stops answering while an experiment loads: after two listings fail, loading
    pauses and the dock says so. Once the share answers again, loading goes on, the user
    listing nothing there: after QUIET_RETRY_S (one listing is tried), or at once when another
    request there works (a file looked up by Next Round, a movie's metadata, a folder's
    modification time)."""
    monkeypatch.setattr(ui_browser, "QUIET_RETRY_S", 1.0, raising=False)
    share = SlowShare(scale=0.2)                               # a round: 0.09 s
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 40, 210)
    down = threading.Event()

    def lister(path):
        if down.is_set():
            raise OSError(22, "The specified network name is no longer available", path, 64)
        return share.list_folder(path)
    b = FileBrowser(lister=lister, stamp=share.stamp_folder, cache=ListingCache(str(tmp_path / "cfg")))
    b.resize(600, 600)
    b.show()
    m = b.model

    def listed():
        return len([p for p, *_ in share.listings if os.path.basename(p)[0] == "H"])
    try:
        b.set_root(str(exp))
        for k, resume in enumerate(("by itself", "a request that works")):
            n = listed()
            assert wait_until(lambda: listed() >= n + 3, 10)
            if k:
                monkeypatch.setattr(ui_browser, "QUIET_RETRY_S", 60.0, raising=False)
            down.set()                                         # the share stops answering
            assert wait_until(lambda: b.loading_text().endswith("(share not answering)"), 5), b.loading_text()
            pause(0.3)
            n = listed()
            down.clear()                                       # ... and answers again
            if k:
                pause(1.5)
                assert listed() == n                           # (not tried by itself yet)
                m.call(lambda: os.stat(rounds[0]), rounds[0], lambda job: None)   # e.g. Next Round's lookup
            t = time.monotonic()
            assert wait_until(lambda: listed() > n and "does not answer" not in b.loading_text(), 5), b.loading_text()
            assert time.monotonic() - t < (2.5 if not k else 1.0)
        assert loaded(b, exp, 20)
        assert sorted(set(os.path.basename(p) for p, *_ in share.listings if os.path.basename(p)[0] == "H")) == \
            sorted(os.path.basename(r) for r in rounds)
    finally:
        b.close()


# ---- the window -----------------------------------------------------------------------------------
@pytest.fixture
def win(qapp):
    from stackview.presets import Settings
    from stackview.ui_main import MainWindow
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1100, 700)
    w.show()
    yield w
    w.close()


@pytest.mark.async_open
def test_stepping_through_z_on_the_nas_is_never_held_up_by_the_experiment_loading(win, tmp_path, monkeypatch):
    """A movie opened by path: its experiment loads while the user steps through z (each step
    reading planes from the NAS): no listing begins while a step is read, nor LIST_QUIET_S
    after, so no step waits for a listing that began meanwhile; loading goes on once the
    steps stop, until every round is listed."""
    from test_nas import first_drawn, fovs
    from stackview import ui_main
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 0.6)
    exp = tmp_path / PROJECT / "Experiments"
    movies = fovs(exp / "H1U2", 2)
    share = SlowShare(**NAS_SHARE).install(win, frames=lambda m: SlowMovie(m, latency=0.05),
                                           monkeypatch=monkeypatch)
    rounds = share.experiment(exp, 8, 300, kind="dax")       # (H1U2 on disk; the others: 0.63 s each)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(movies[0])
    assert wait_until(lambda: drawn and len([1 for *_, c in share.listings if c]) >= 3, 10)
    steps = []
    for k in range(10):                                        # z stepped far, every ~0.3 s: planes to read
        z = (win.doc.z + 23) % win.doc.nz
        t = time.monotonic()
        win.set_position(z=z)
        win.flush()
        assert wait_until(lambda: win.shown[2] == z and win._view_req is None, 5)
        steps.append((t, time.monotonic()))
        pause(max(0.0, 0.3 - (time.monotonic() - t)))
    assert win.loader.reads > 0
    began = [s for p, s, e, c in share.listings if c and steps[0][0] < s < steps[-1][1]]
    assert all(steps[0][0] < s < steps[0][1] + 0.02 for s in began), (began, steps)   # (at most one, begun just
    #                                                                                    before the first step)
    assert all(e - s < 0.45 for s, e in steps[1:]), steps    # none waited for a listing (0.63 s)
    assert wait_until(lambda: win.browser.model.loaded_experiment() == (str(exp), True), 15)
    after = min(s for p, s, e, c in share.listings if c and s > steps[-1][1])
    assert after >= steps[-1][1] + 0.6 - 0.05                 # LIST_QUIET_S after the last step's reads
    assert sorted(os.path.basename(p) for p, *_, c in share.listings if c and "H" in os.path.basename(p)) == \
        sorted(os.path.basename(r) for r in rounds)           # each round once


@pytest.mark.parametrize("act", [False, True])
def test_a_window_just_opened_loads_its_experiment_after_the_users_first_action_and_a_calm(qapp, tmp_path,
                                                                                         monkeypatch, act):
    """The folder remembered is an experiment: it is loaded once the window has been open
    START_QUIET_S (here 3 s) if the user does nothing, else jobs.Gate.after_user() (here 1 s)
    after the user's first action (a click, an open: a stackctl open that started StackView),
    so that the user's first movie has the share first, and the user's next click a few
    seconds later meets no listing begun meanwhile; a folder listed for the user meanwhile (the
    root: not the user's own action) does not end that calm."""
    from stackview import ui_main
    from stackview.presets import Settings
    monkeypatch.setattr(ui_main, "START_QUIET_S", 3.0)
    monkeypatch.setattr(jobs, "LIST_AFTER_USER_S", 1.0)
    monkeypatch.setattr(ui_browser, "is_slow", lambda path: True)
    share = SlowShare(scale=0.2)
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 6, 210)
    settings = Settings()
    settings.set_browser_root(str(exp))
    monkeypatch.setattr(ui_main, "FileBrowser", lambda *a, **k: FileBrowser(
        lister=share.list_folder, stamp=share.stamp_folder, cache=k.get("cache")))
    t = time.monotonic()
    w = ui_main.MainWindow(settings)
    try:
        w.show()
        if act:
            assert wait_until(lambda: w.browser.model.rowCount() == 6, 5)
            pause(0.3)
            t = time.monotonic()
            w.browser.refresh()                                # the user's first action: F5
        assert wait_until(lambda: w.browser.model.loaded_experiment() == (str(exp), True), 10)
        firsts = sorted(s for p, s, e, c in share.listings if c and os.path.basename(p) != "Experiments")
        want = 1.0 if act else 3.0
        assert len(firsts) == 6 and want - 0.05 <= firsts[0] - t < want + 0.6, firsts[0] - t
    finally:
        w.close()


@pytest.mark.async_open
def test_steps_through_a_movie_in_memory_hold_the_listings_back_for_the_next_press(win, tmp_path, monkeypatch):
    """A movie in memory, its experiment loading (listings back to back: nothing else is read).
    The user steps through z (from memory: nothing asked of the share), then presses Next FOV
    0.1-1.2 s later, whose planes at the new z are still to read (the planes read ahead follow
    the position only after AHEAD_AFTER_MS). The steps hold the load back (as a click does:
    jobs.Gate.after_user(), here 2 s), so no listing begins between the first step and the
    new image, and the press is as quick as with nothing loading (but for a listing begun
    before the steps, which cannot be stopped)."""
    from test_nas import first_drawn, fovs
    from stackview.frame_cache import movie_key
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.5)
    monkeypatch.setattr(jobs, "LIST_AFTER_USER_S", 2.0)
    exp = tmp_path / PROJECT / "Experiments"
    movies = fovs(exp / "H5U6", 6)
    link = Link(4)
    share = SlowShare(**NAS_SHARE).install(
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.015, link=link),
        monkeypatch=monkeypatch)
    share.experiment(exp, 40, 300, kind="dax")                 # (H5U6 on disk; the others: 0.63 s each)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(movies[1])

    def in_memory():
        d = win.doc
        if d is None:
            return False
        k = movie_key(d.movie)
        return (win._ready_doc is d and win._ahead and all(r.done for _, r in win._ahead.values())
                and all(win.cache.get((k, f)) is not None for f in range(d.movie.n_frames)))
    trials = []
    for d in (0.1, 0.6, 1.2):
        assert wait_until(in_memory, 30)
        pause(1.0)                                             # (the load goes on: listings back to back)
        assert win.browser.model.loaded_experiment() == (str(exp), False)
        cur = win.doc.movie.path
        t0 = time.monotonic()
        for _ in range(3):                                     # z steps, from memory
            win.set_position(z=(win.doc.z + 1) % win.doc.nz)
            win.flush()
            pause(0.15)
        pause(d)
        t = time.monotonic()
        win.browser.step_movie(+1)                             # Next FOV
        nxt = movies[movies.index(cur) + 1]
        assert wait_until(lambda: win.doc.movie.path == nxt and any(p == nxt and s > t for p, _, s in drawn), 10)
        t1 = next(s for p, _, s in drawn if p == nxt and s > t)
        began = [(os.path.basename(p), round(s - t0, 2)) for p, s, e, c in share.listings if c and t0 < s < t1]
        before = max([e for p, s, e, c in share.listings if c and s <= t0 < e] + [t])     # (begun before)
        trials.append((d, round(t1 - t, 3), round(before - t, 3), began))
    assert all(not began for *_, began in trials), trials        # no listing begun meanwhile ...
    quick = ui_browser.QUICK_OPEN_MS / 1000 + 0.25               # (the pause, and 3 planes: 0.05 s)
    assert all(lat <= quick + max(0.0, held) for _, lat, held, _ in trials), trials   # ... so each press is quick


@pytest.mark.async_open
def test_a_movie_opened_in_an_experiment_all_current_shows_no_line(qapp, tmp_path, config_dir, monkeypatch):
    """The Files dock shows the project (above Experiments); a movie of an experiment whose
    rounds are all kept current is opened by its path (File > Open, stackctl open): the
    experiment's rounds' modification times are asked once its image is drawn (held for it),
    and, all current, nothing is listed and no line shows (none while they are held either)."""
    from test_nas import fovs
    from stackview import ui_main
    from stackview.presets import Settings
    project = tmp_path / PROJECT
    exp = project / "Experiments"
    movies = fovs(exp / "H1U2", 3)
    share = SlowShare(**NAS_SHARE)
    rounds = share.experiment(exp, 40, 300, kind="dax")       # (H1U2 on disk)
    cache = ListingCache(str(config_dir))
    for p in rounds + [str(exp), str(project)]:                # every round kept, current
        cache.put(p, share._list(share._key(p), p), share.stamp_folder(p))
    assert cache.save()
    share.listings.clear()
    share.stamps.clear()
    settings = Settings()
    settings.set_browser_root(str(project))
    w = ui_main.MainWindow(settings)
    try:
        share.install(w, frames=lambda m: SlowMovie(m, latency=0.15), monkeypatch=monkeypatch)
        w.resize(1100, 700)
        w.show()
        shown = []

        def look(done=lambda: False):
            shown.append(w.browser.loading.isVisibleTo(w.browser))
            return done()
        assert wait_until(lambda: look(lambda: w.started() and w.browser.model.rowCount() > 0), 10)
        wait_until(look, 1.0)
        w.open_path(movies[1])
        assert wait_until(lambda: look(lambda: w.browser.model.loaded_experiment() == (str(exp), True)), 15)
        wait_until(look, 2.0)
        assert not any(shown) and len(share.stamps) >= 40
        assert [p for p, s, e, c in share.listings if os.path.basename(p)[0] == "H"] == []      # (all current)
        assert w.browser.tree.currentIndex().data(ui_browser.PATH_ROLE) == movies[1]
    finally:
        w.close()


# ---- review round 2 ---------------------------------------------------------------------------
def test_a_folder_of_movies_beside_experiments_makes_neither_its_project_nor_its_share_one(qapp, tmp_path,
                                                                                         share_folders):
    """A share root holding a test folder of movies, and a project holding a folder of movies
    (beads) beside its Experiments folder: neither is taken for an experiment once that folder
    is listed (none loaded, nothing said), and browsing into them while another project's
    experiment loads leaves that load going on until every round is listed."""
    share = SlowShare(scale=0.3)                               # a dax round: 0.19 s
    root = tmp_path / "share"
    p1, p2 = root / PROJECT, root / "20261101_hrct_h1"
    share.add_folder(str(root), [p1.name + "\\", p2.name + "\\", "20260301_test\\"])
    share.add_folder(str(p1), ["Experiments\\", "analysis\\"])
    share.add_folder(str(p2), ["Experiments\\", "beads\\"])
    share.add_folder(str(p1 / "analysis"), ["fit.csv"])
    share.add_folder(str(p2 / "beads"), round_entries(20, "dax", 100))
    share.add_folder(str(root / "20260301_test"), round_entries(20, "dax", 100))
    e1 = p1 / "Experiments"
    r1 = share.experiment(e1, 12, 300, kind="dax")
    share.experiment(p2 / "Experiments", 6, 210)
    b = browser(share, tmp_path)
    m = b.model
    said = []

    def expand(path):
        b.tree.expand(m.find(str(path)))
        assert wait_until(lambda: m.rowCount(m.find(str(path))) > 0, 5)

    def e1_listed():
        return len([p for p, *_ in share.listings if os.path.dirname(p) == str(e1)])
    try:
        b.set_root(str(root))
        assert wait_until(lambda: m.rowCount() == 3, 5)
        expand(root / "20260301_test")                          # a test folder of movies in the share root
        pause(0.3)
        assert m.loaded_experiment() is None and b.loading_text() == ""
        expand(p1)
        expand(e1)
        assert wait_until(lambda: e1_listed() >= 3, 10)
        expand(p2)
        expand(p2 / "beads")                                    # the other project's beads, while E1 loads
        assert wait_until(lambda: (said.append(b.loading_text()), m.loaded_experiment() == (str(e1), True))[1], 20)
        assert sorted(p for p, *_ in share.listings if os.path.dirname(p) == str(e1)) == sorted(r1)
        assert not any(p2.name in s or "share" in s.split(":")[0] for s in said), set(said)
        assert m.loaded_experiment() == (str(e1), True)
    finally:
        b.close()


def test_a_movie_opened_during_the_periodic_check_is_selected_after_its_image(qapp, tmp_path, share_folders,
                                                                              monkeypatch):
    """The periodic check of an experiment shown (EXPERIMENT_RECHECK_S) waits as listings ahead
    do (30 s after the user), so a round it would list is not left to it: a movie opened
    meanwhile (stackctl, File > Open) in a round whose listing lacks it (a FOV recorded since)
    has its round listed after its image, as elsewhere, and the dock selects it."""
    monkeypatch.setattr(ui_browser, "EXPERIMENT_RECHECK_S", 0.5)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 30.0)
    share = SlowShare(scale=0.25)
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 12, 210)
    b = FileBrowser(lister=share.list_folder, stamp=share.stamp_folder, stat_file=share.stat_file,
                    cache=ListingCache(str(tmp_path / "cfg")))
    b.resize(600, 600)
    b.show()
    m = b.model
    last = [0.0]

    def busy(cond):                                            # the user works: a click or key every 0.25 s
        if time.monotonic() - last[0] > 0.25:
            jobs.gate.user_active()
            last[0] = time.monotonic()
        return cond()
    try:
        b.set_root(str(exp))
        assert loaded(b, exp)
        assert wait_until(lambda: busy(lambda: m._exp is not None and m._exp.recheck), 5)
        wait_until(lambda: busy(lambda: False), 0.5)
        share.add_entries(rounds[11], ["Conv_zscan_210.zarr\\", "Conv_zscan_210.xml"])
        movie = os.path.join(rounds[11], "Conv_zscan_210.zarr")
        t = time.monotonic()
        b.show_movie(movie, hold=True)                         # opened by its path
        wait_until(lambda: busy(lambda: False), 0.3)
        b.release_held()                                       # its first image is drawn
        assert wait_until(lambda: busy(lambda: b.tree.currentIndex().data(ui_browser.PATH_ROLE) == movie),
                          ui_browser.REVEAL_HOLD_S + 1.0), m._exp.recheck
        assert "H11C12" in order(share, t)
    finally:
        b.close()


class Hook:
    """A gate hook (run just before a background listing holds the server up: the metadata
    reader's checks of the movies read ahead, requests on the NAS) that makes `act` happen the
    first time, as a user's step through z made just as the gate opened."""

    def __init__(self, act):
        self.act, self.calls = act, 0

    def run(self, server):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.05)                                   # (the hooks' requests)
            self.act()


def test_reads_the_user_asks_for_while_the_hooks_run_go_before_the_listing(monkeypatch):
    """The gate let an experiment's listing go, and its hooks ask the server about the movies
    read ahead (30-300 ms on the NAS): reads the user waits for asked meanwhile (a step through
    z), or a user job of the listing pool (a folder the user lists), go first. The gate is asked
    again once the hooks are done: the listing begins only after them (and LIST_QUIET_S after
    the reads), not holding them up for its 0.4-1 s."""
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 0.2)
    pool = jobs.Pool("test-quiet", 2, 4, 2, quiet=True)
    src = Load()
    jobs.gate.add(src)
    began, user_done = [], []

    def step():                                                # planes asked for, read for 0.3 s
        src.user = True

        def read():
            time.sleep(0.3)
            src.user, src.user_at = False, time.monotonic()
        threading.Thread(target=read, daemon=True).start()

    def user_job():
        pool.submit(jobs.Job(lambda: (time.sleep(0.3), user_done.append(time.monotonic())), "\\\\nas\\s\\a"))
    try:
        for act in (step, user_job):
            hook = Hook(act)
            jobs.gate.add_hook(hook.run)
            job = jobs.Job(lambda: began.append(time.monotonic()), "\\\\nas\\s\\Experiments\\H1C2", background=True)
            job.rule = "load"
            n = len(began)
            pool.submit(job)
            end = time.monotonic() + 5
            while len(began) == n and time.monotonic() < end:
                time.sleep(0.005)
            jobs.gate.remove_hook(hook.run)
            assert len(began) == n + 1 and hook.calls >= 2      # (its hooks ran again before it began)
            if act is step:
                assert began[-1] >= src.user_at + 0.2 - 0.01, began[-1] - src.user_at
            else:
                assert user_done and began[-1] >= user_done[0]
    finally:
        jobs.gate.discard(src)


def test_a_blip_while_the_rounds_times_are_asked_lists_no_round(qapp, tmp_path, share_folders):
    """Next session, every round kept and current; the share fails three of the rounds'
    modification-time requests in a row (a blip). The rounds whose time it did not give are
    not known to have changed: none is listed cold (their listings would hold the NAS up for
    0.4-1 s each), loading pauses, and once a request there works their times are asked again:
    current, nothing is listed."""
    share = SlowShare(scale=0.25)
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 40, 210)
    b = browser(share, tmp_path)
    try:
        b.set_root(str(exp))
        assert loaded(b, exp)
        b.save_listings()
    finally:
        b.close()
    share = SlowShare(scale=0.25)                              # a new session: the NAS cold again
    share.experiment(exp, 40, 210)
    asked = []

    def stamp(path):
        asked.append(path)
        if 12 <= len(asked) < 15:                              # three in a row fail
            raise OSError(22, "The specified network name is no longer available", path, 64)
        return share.stamp_folder(path)
    b = FileBrowser(lister=share.list_folder, stamp=stamp, cache=ListingCache(str(tmp_path / "cfg")))
    b.resize(600, 600)
    b.show()
    m = b.model
    try:
        b.restore_root(str(exp))
        assert wait_until(lambda: m._exp is not None and m._exp.stamps is not None, 5)
        pause(0.5)
        assert [os.path.basename(p) for p, s, e, c in share.listings if c] == ["Experiments"]
        assert m.loaded_experiment() == (str(exp), False)      # (paused: not loaded)
        m.call(lambda: os.stat(str(exp)), str(exp), lambda job: None)    # a request there works
        assert loaded(b, exp, 5)
        assert [os.path.basename(p) for p, s, e, c in share.listings if c] == ["Experiments"]
        assert len(asked) >= 40 + 3
    finally:
        b.close()


@pytest.mark.parametrize("changed", [False, True])
def test_one_round_time_the_share_did_not_give_is_asked_again_at_once(qapp, tmp_path, share_folders, changed):
    """Next session; the share fails one round's modification time (a blip: one SMB error)
    and answers the others. That time is asked again at once: the load goes on (it never says
    the share does not answer, nor waits QUIET_RETRY_S), an experiment all current shows no
    line, and a round changed since is listed within a second or two."""
    share = SlowShare(scale=0.02)
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 40, 300, kind="dax")
    b = browser(share, tmp_path)
    try:
        b.set_root(str(exp))
        assert loaded(b, exp)
        b.save_listings()
    finally:
        b.close()
    share.scale = 1.0                                          # (the NAS's times: a round 0.63 s cold)
    if changed:
        share.add_entries(rounds[39], ["Conv_zscan_300.dax"])
    asked = []

    def stamp(path):
        asked.append(path)
        if len(asked) == 10:
            share.server.serve(0.0025)
            raise OSError(22, "The specified network name is no longer available", path, 64)
        return share.stamp_folder(path)
    b = FileBrowser(lister=share.list_folder, stamp=stamp, cache=ListingCache(str(tmp_path / "cfg")))
    b.resize(240, 700)
    b.show()
    n = len(share.listings)
    texts = []
    try:
        t = time.monotonic()
        b.restore_root(str(exp))
        assert wait_until(lambda: texts.append(b.loading_text()) or loaded(b, exp, 0), 5)
        took = time.monotonic() - t
        listed = [os.path.basename(p) for p, s, e, c in share.listings[n:]]
        assert sorted(listed) == (["Experiments", "H39U40"] if changed else ["Experiments"]), listed
        assert took < (2.0 if changed else 1.0), took
        times = Counter(os.path.basename(p) for p in asked if os.path.basename(p) != "Experiments")
        blip = os.path.basename(asked[9])
        assert times[blip] == 2 and len(times) == 40        # (that one asked again, once; the others once,
        assert all(k in (blip, "H39U40") or v == 1 for k, v in times.items())   # H39U40's listing its own too)
        assert not any("does not answer" in x for x in texts), texts
        if not changed:
            assert not any(texts), texts                       # (all current: no line)
    finally:
        b.close()


def test_an_experiment_below_a_folder_collapsed_is_not_checked_again_until_shown(qapp, tmp_path, share_folders,
                                                                                monkeypatch):
    """An experiment is checked again every EXPERIMENT_RECHECK_S while it is shown: not while
    a folder above it is collapsed (the view still says the experiment's own folder is
    expanded then): nothing is asked of the share for a folder the user does not see. Shown
    again (the folder above expanded), the checks go on."""
    monkeypatch.setattr(ui_browser, "EXPERIMENT_RECHECK_S", 0.4)
    monkeypatch.setattr(ui_browser, "EXPERIMENT_FRESH_S", 0.0)
    share = SlowShare(scale=0.2)
    root = tmp_path / "share"
    two_projects(share, root, rounds=8)
    exp = root / "P1" / "Experiments"
    b = browser(share, tmp_path)
    m = b.model
    try:
        b.set_root(str(root))
        assert wait_until(lambda: m.rowCount() == 2)
        p1 = m.find(str(root / "P1"))
        b.tree.expand(p1)
        assert wait_until(lambda: m.find(str(exp)).isValid(), 3)
        b.tree.expand(m.find(str(exp)))
        assert loaded(b, exp, 5)
        b.tree.collapse(p1)
        assert b.tree.isExpanded(m.find(str(exp)))             # (Qt: below a folder collapsed, still "expanded")
        t = time.monotonic()
        pause(1.5)                                             # (three periods)
        assert [p for p, s, _ in share.stamps if s > t] == [] and order(share, t) == []
        b.tree.expand(p1)
        t = time.monotonic()
        assert wait_until(lambda: [p for p, s, _ in share.stamps if s > t], 2)    # (checked again)
    finally:
        b.close()


def test_a_share_failing_at_once_gets_two_listings_then_one_a_retry_and_every_round_once_back(
        qapp, tmp_path, share_folders, monkeypatch):
    """While an experiment loads, the share starts failing every request at once (Windows knows
    the connection is gone): two listings fail, then loading pauses (the dock says so), each
    retry (QUIET_RETRY_S, 2x, ...) tries one listing; once the share answers again, every round
    not listed is listed in that pass (also those that failed LOAD_TRIES times meanwhile), and
    only then the dock says it is loaded."""
    monkeypatch.setattr(ui_browser, "QUIET_RETRY_S", 1.0)
    share = SlowShare(scale=0.2)
    exp = tmp_path / PROJECT / "Experiments"
    rounds = share.experiment(exp, 40, 210)
    down = threading.Event()
    tried = []

    def failing(path):
        if down.is_set():
            tried.append((time.monotonic(), os.path.basename(path)))
            raise OSError(22, "The specified network name is no longer available", path, 64)
        return share.list_folder(path)
    b = FileBrowser(lister=failing, stamp=share.stamp_folder, cache=ListingCache(str(tmp_path / "cfg")))
    b.resize(600, 600)
    b.show()
    m = b.model
    progress = []
    m.experiment_progress.connect(lambda p: progress.append(p))
    try:
        b.set_root(str(exp))
        assert wait_until(lambda: len([1 for *_, c in share.listings if c]) >= 6, 10)
        down.set()
        t = time.monotonic()
        pause(0.5)
        assert len(tried) == ui_browser.AHEAD_FAILS, tried     # two, then paused
        assert progress[-1][3] == "paused", progress[-1]
        pause(3.2)                                             # retries after 1 s and 2 s more
        late = [n for s, n in tried if s > t + 0.5]
        assert 1 <= len(late) <= 2, tried
        assert all(p[3] != "done" for p in progress if p is not None)
        down.clear()
        m.share_answers(str(exp))                              # e.g. a movie's metadata read there
        assert loaded(b, exp, 20)
        listed = {os.path.basename(p) for p, *_ in share.listings}
        assert [os.path.basename(r) for r in rounds if os.path.basename(r) not in listed] == []
        assert progress[-1] == (PROJECT, 40, 40, "done")
    finally:
        b.close()


def test_quick_steps_hold_the_load_back_as_long_as_a_click_after_the_last(monkeypatch):
    """Steps through a movie in memory (a key held: ~30 a second) tell the gate now and then
    (STEP_CALM_EVERY_S), with a margin: the calm never ends sooner than jobs.Gate.after_user()
    after the last step (as after a click: 6 s, or three median cold listings of the slowest
    server), so no listing begins before the next press or click a few seconds later."""
    from stackview import ui_main
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 1.5)
    monkeypatch.setattr(jobs, "LIST_AFTER_USER_S", 6.0)
    monkeypatch.setattr(jobs, "LIST_AFTER_MEDIANS", 3.0)

    class Loader:
        calmed = 0

        def calm_ahead(self):                                  # (each step: the reads ahead wait, eager ones too)
            self.calmed += 1

    class Timer:
        def stop(self):
            pass

    class Window:
        _step_calm = 0.0
        _near_req = _near_doc = doc = None
        _near_timer = Timer()
        _ahead = {"m": None}                                   # (movies read ahead: no shorter calm with them)
    for slow in (False, True):
        if slow:                                               # (zarr rounds of 2.5 s measured: 7.5 s)
            for took in (2.5, 2.4, 2.6):
                jobs.gate._end_listing("\\\\nas", took=took)
        want = jobs.gate.after_user()
        assert want == (7.5 if slow else 6.0)
        for n in (3, 5, 6, 7, 10):
            w = Window()
            w.loader = Loader()
            monkeypatch.setattr(jobs.gate, "_load_calm", 0.0)
            for k in range(n):
                last = time.monotonic()
                ui_main.MainWindow._stepped(w)
                time.sleep(1 / 30)
            assert jobs.gate._load_calm - last >= want - 0.002, (n, slow, jobs.gate._load_calm - last)
            assert w.loader.calmed == n


@pytest.mark.parametrize("name", ["20261101_hrct_h1", PROJECT, PROJECT + "_and_a_longer_name"])
def test_the_list_keeps_its_height_when_the_line_shows_and_goes_with_the_lab_pcs_font(qapp, tmp_path, share_folders,
                                                                                    monkeypatch, name):
    """The lab PC's font (Segoe UI 9 pt) is wider than offscreen Qt's: "Loading <project>:
    12/40 rounds" takes two lines in the dock (240 px). The room kept for the line while an
    experiment is shown is that of its longest text (with "(paused while you browse)": two
    lines then, also for a short name), so the list's height does not change when the line
    shows or goes (a longer project name: two lines with any font)."""
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    monkeypatch.setattr(ui_browser, "LOAD_DONE_MS", 300)
    font = QApplication.font()
    QApplication.setFont(QFont("Segoe UI", 9))
    share = SlowShare(scale=0.05)
    exp = tmp_path / name / "Experiments"
    share.experiment(exp, 40, 210)
    b = browser(share, tmp_path, width=240)
    try:
        b.set_root(str(exp))
        seen = []
        assert wait_until(lambda: b.model._exp is not None, 5)
        pause(0.05)                                            # (the room kept from now on: laid out)

        def look():
            seen.append((b.loading_text() != "", b.tree.height(), b.loading_text()))
            return seen[-1][0]
        assert wait_until(look, 10)
        assert "\n" in seen[-1][2] or len(name) <= len(PROJECT)
        assert wait_until(lambda: (look(), b.model.loaded_experiment() == (str(exp), True))[1], 20)
        assert wait_until(lambda: not look(), 3)
        pause(0.2)
        look()
        assert len({h for _, h, _ in seen}) == 1, sorted({(on, h) for on, h, _ in seen})
    finally:
        b.close()
        QApplication.setFont(font)


@pytest.mark.parametrize("width", [240, 320, 400])
@pytest.mark.parametrize("name", ["20261101_hrct_h1", PROJECT])
def test_the_line_never_cuts_the_count_nor_what_the_load_waits_for(qapp, tmp_path, name, width):
    """With the lab PC's font (Segoe UI 9 pt), at the dock's default width (240 px) and wider:
    whatever the line says ("Loading <project>: 12/49 rounds", "... (paused while you browse)",
    "... (share not answering)", "Loaded ..."), the count and what the load waits for show
    whole (the project's name is shortened in its middle instead, or they go on a second
    line), all of it in the tooltip; and the list keeps its height whatever the line says,
    shown or not."""
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    font = QApplication.font()
    QApplication.setFont(QFont("Segoe UI", 9))
    b = FileBrowser(cache=ListingCache(str(tmp_path / "cfg")))
    b.resize(width, 600)
    b.show()
    try:
        heights, texts = set(), []
        for state in ("loading", "held", "paused", "done", None):
            progress = (name, 12, 49, state or "loading")
            b._keep_room(progress)
            if state is None:
                b.loading.hide()
            else:
                b.loading.show()
                b.loading.set_progress(progress)
            pause(0.05)
            heights.add(b.tree.height())
            if state is None:
                continue
            text = b.loading_text()
            tail = "49 rounds" if state == "done" else "12/49 rounds" + {
                "held": " (paused while you browse)", "paused": " (share not answering)"}.get(state, "")
            texts.append(text)
            assert text.replace("\n", " ").endswith(" " + tail), (state, text)
            assert b.loading.label.toolTip() == f"{'Loaded' if state == 'done' else 'Loading'} {name}: {tail}"
            assert text.count("\n") <= 1 and "…" not in text.split(":")[-1], text
        assert len(heights) == 1, (heights, texts)
    finally:
        b.close()
        QApplication.setFont(font)


def test_the_line_says_loading_is_paused_while_the_user_browses(qapp, tmp_path, share_folders):
    """While the next round of an experiment waits for the user (here the calm after steps
    through z, jobs.Gate.calm_load: 2.5 s) LOAD_HELD_S at least, with no round being listed,
    the line says so ("12/40 rounds (paused while you browse)"), not to look stuck; once a
    round is listed again it says it loads; a hold of 0.5 s (a step, then nothing) changes
    nothing."""
    share = SlowShare()                                        # a round: 0.44 s
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 12, 210)
    b = browser(share, tmp_path)
    seen = []

    def look():
        text = b.loading_text().replace("\n", " ")
        if not seen or seen[-1][1] != text:
            seen.append((time.monotonic(), text))
        return False

    def rounds():                                              # (when each round listed began)
        return [s for p, s, e, c in share.listings if c and os.path.basename(p).startswith("H")]
    try:
        b.set_root(str(exp))
        assert wait_until(lambda: look() or "/12 rounds" in b.loading_text(), 10)
        assert wait_until(lambda: look() or len(rounds()) >= 2, 10)
        jobs.gate.calm_load(2.5)                               # steps through z: the next round waits
        held = time.monotonic()
        wait_until(look, 3.4)
        began = min(s for s in rounds() if s > held + 2.4)     # (the round listed after the calm)
        paused = [t for t, text in seen if text.endswith("rounds (paused while you browse)")]
        assert paused and held + 1.0 - 0.05 <= paused[0] <= held + 2.4, (held, seen)
        assert not any(text.endswith("(paused while you browse)") for t, text in seen if t > began + 0.1), seen
        assert seen[-1][1].startswith(f"Loading {PROJECT}: ") and seen[-1][1].endswith("/12 rounds"), seen
        seen.clear()
        jobs.gate.calm_load(0.5)                               # a short hold: nothing said
        assert wait_until(lambda: look() or b.model.loaded_experiment() == (str(exp), True), 20)
        assert not any("paused" in text for t, text in seen), seen
    finally:
        b.close()


# ---- the calm after the user, at today's listing times -------------------------------------------
def test_the_calm_after_the_user_and_the_prefetchs_slice_follow_the_listings_measured(monkeypatch):
    """jobs.Gate: an experiment's listing waits after_user() after the user's last action:
    LIST_AFTER_USER_S, or LIST_AFTER_MEDIANS times the median cold listing measured on the
    slowest server (TYPICAL_LISTING_S until MEDIAN_OF were: today's zarr rounds); while the
    movie shown is prefetched, slice_s() after the last one there (PREFETCH_SLICE_S, or
    SLICE_MEDIANS medians there). A listing under COLD_LISTING_S (warm, a small folder) is not
    counted. A window just opened waits for the user's first action, not for one done for them
    (a folder listed arriving), then after_user() after it."""
    for name, value in (("LIST_QUIET_S", 1.5), ("LIST_AFTER_USER_S", 6.0), ("LIST_AFTER_MEDIANS", 3.0),
                        ("SLICE_MEDIANS", 2.0), ("PREFETCH_SLICE_S", 2.0)):
        monkeypatch.setattr(jobs, name, value)
    gate, src = jobs.Gate(), Load()
    gate.add(src)
    assert gate.after_user() == 6.0 and abs(gate.slice_s("\\\\nas") - 2 * jobs.TYPICAL_LISTING_S) < 1e-9
    for took in (2.5, 0.05, 2.6, 2.4):                          # (0.05 s: a warm one)
        gate._end_listing("\\\\nas", took=took)
    assert gate.typical("\\\\nas") == 2.5
    assert gate.after_user() == 7.5 and gate.slice_s("\\\\nas") == 5.0
    for took in (0.8, 0.7, 0.9):                                # a dax share: its own slice, the calm of the slowest
        gate._end_listing("\\\\dax", took=took)
    assert gate.slice_s("\\\\dax") == 2.0 and gate.after_user() == 7.5
    src.prefetch = True
    assert 4.9 <= gate.wait_load("\\\\nas") <= 5.0 and gate.load_hold("\\\\nas")[1] == ""   # (the prefetch's)
    src.prefetch = False
    gate.calm_start(30.0)                                       # a window opens
    gate.user_active(own=False)                                 # (its root listed for the user)
    assert 29.9 <= gate.wait_load("\\\\nas") <= 30.0 and gate.load_hold("\\\\nas")[1] == jobs.START   # (not theirs)
    gate.user_active()                                          # the user's first click
    assert 7.4 <= gate.wait_load("\\\\nas") <= 7.5 and gate.load_hold("\\\\nas")[1] == jobs.USER
    gate.user_active()                                          # (later ones: from each)
    assert 7.4 <= gate.wait_load("\\\\nas") <= 7.5


CALM_CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from stackview import jobs
jobs.gate.share(sys.argv[2])
jobs.gate.user_active()                # a press in that window (Ctrl+.)
print("pressed", flush=True)
time.sleep(10)
"""


def test_a_press_in_another_window_holds_this_windows_experiment_listings_back_for_its_calm(tmp_path):
    """The user presses Ctrl+. in one StackView window (the same settings folder) while the
    other loads an experiment: the other begins no round's listing for jobs.Gate.after_user()
    (6 s) either, so that a press a few seconds later, in either window, meets none."""
    cfg = str(tmp_path / "cfg")
    here = jobs.Gate()
    here.share(cfg)
    app = os.path.dirname(os.path.dirname(os.path.abspath(jobs.__file__)))
    other = subprocess.Popen([sys.executable, "-B", "-c", CALM_CHILD, app, cfg], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "pressed"
        t = time.monotonic()
        assert wait_until(lambda: here.wait_load("\\nas") > 4.5 and here._others[1], 2)
        assert wait_until(lambda: here.wait_load("\\nas") == 0, 9)
        assert time.monotonic() - t >= 6.0 - 0.5
    finally:
        other.kill()
        other.wait(5)
        other.stdout.close()
        here.unshare(every=True)


START_CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from stackview import jobs
jobs.gate.calm(30.0)                   # a window opens (MainWindow: START_QUIET_S) ...
jobs.gate.calm_start(30.0)
jobs.gate.share(sys.argv[2])
print("opened", flush=True)            # ... and the user does nothing in it
time.sleep(10)
"""


def test_a_window_just_opened_and_left_alone_holds_another_windows_experiment_listings_back_by_its_reads_only(
        tmp_path):
    """The user starts a second StackView window (the same settings folder) and does nothing
    in it, while the first loads an experiment: the second's calm of a window just opened
    (jobs.Gate.calm_start: its first movie has the share first) is its own, not the user's,
    so the first goes on loading (another window holds an experiment's listings back by its
    reads, and for the calm after what the user did there)."""
    cfg = str(tmp_path / "cfg")
    here = jobs.Gate()
    here.share(cfg)
    app = os.path.dirname(os.path.dirname(os.path.abspath(jobs.__file__)))
    other = subprocess.Popen([sys.executable, "-B", "-c", START_CHILD, app, cfg], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "opened"
        assert wait_until(lambda: here.wait_load("\\nas") < 1.0 and here._others[1], 2)   # (its file read)
        assert all(here.load_hold("\\nas")[0] == 0 for _ in range(5)), here.load_hold("\\nas")
    finally:
        other.kill()
        other.wait(5)
        other.stdout.close()
        here.unshare(every=True)


def test_a_window_just_opened_says_nothing_of_a_pause_before_the_user_acts(qapp, tmp_path, monkeypatch):
    """The folder remembered is an experiment with rounds to list: the window waits for the
    user's first action (or START_QUIET_S, here 4 s) before listing them. Nobody has acted,
    so the Files dock says nothing yet (no "Loading", and never "(paused while you browse)");
    after the user's first click the load is theirs to wait for: the line says it is paused
    for them (at once, no spinner first), then loads once their calm is over."""
    from stackview import ui_main
    from stackview.presets import Settings
    monkeypatch.setattr(ui_main, "START_QUIET_S", 4.0)
    monkeypatch.setattr(jobs, "LIST_AFTER_USER_S", 2.5)
    monkeypatch.setattr(ui_browser, "is_slow", lambda path: True)
    share = SlowShare(scale=0.2)
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 6, 210)
    settings = Settings()
    settings.set_browser_root(str(exp))
    monkeypatch.setattr(ui_main, "FileBrowser", lambda *a, **k: FileBrowser(
        lister=share.list_folder, stamp=share.stamp_folder, cache=k.get("cache")))
    w = ui_main.MainWindow(settings)
    seen = []

    def look():
        b = w.browser
        state = (b.loading_text().replace("\n", " "), b.loading.spinner.spinning())
        if not seen or seen[-1][1:] != state:
            seen.append((time.monotonic(), *state))
        return False
    try:
        w.show()
        t = time.monotonic()
        assert wait_until(lambda: w.browser.model.rowCount() == 6, 5)
        wait_until(look, 3.0 - (time.monotonic() - t))
        rounds = [s for p, s, e, c in share.listings if c and os.path.basename(p) != "Experiments"]
        assert rounds == [] and all(text == "" for _, text, _ in seen), seen    # nothing said yet
        jobs.gate.user_active()                                 # the user's first click (in the Files dock)
        clicked = time.monotonic()
        assert wait_until(lambda: look() or w.browser.model.loaded_experiment() == (str(exp), True), 15)
        first = min(s for p, s, e, c in share.listings if c and os.path.basename(p) != "Experiments")
        assert first >= clicked + 2.5 - 0.05                    # (the user's calm)
        paused = [(t, on) for t, text, on in seen if text.endswith("(paused while you browse)")]
        assert paused and paused[0][0] < clicked + 1.0, seen    # (said soon after the click ...)
        assert not any(on for t, text, on in seen if t < first), seen    # (... never a spinner before a listing)
    finally:
        w.close()


def test_f5_while_the_load_is_paused_for_the_user_never_spins_the_spinner_with_nothing_listed(qapp, tmp_path,
                                                                                               share_folders):
    """The line says the experiment's load is paused while the user browses (the calm after
    their steps through z); F5 (the experiment checked again: its rounds' modification times
    asked anew, the user's calm begun anew): the line stays paused, its spinner still, until a
    round is listed again (no "Loading" with a spinning spinner while nothing is listed)."""
    share = SlowShare()                                        # a round: 0.44 s
    exp = tmp_path / PROJECT / "Experiments"
    share.experiment(exp, 12, 210)
    b = browser(share, tmp_path)
    seen = []

    def look():
        state = (b.loading_text().replace("\n", " "), b.loading.spinner.spinning(),
                 any(j.exp and j.running for j in b.model._jobs))
        if not seen or seen[-1][1:] != state:
            seen.append((time.monotonic(), *state))
        return False
    try:
        b.set_root(str(exp))
        assert wait_until(lambda: len([p for p, s, e, c in share.listings if c and "H" in os.path.basename(p)]) >= 2,
                          10)
        jobs.gate.calm_load(4.0)                               # steps through z: the next round waits
        assert wait_until(lambda: b.loading_text().endswith("(paused while you browse)"), 3)
        seen.clear()
        b.refresh()                                            # F5
        t = time.monotonic()
        jobs.gate.calm_load(2.5)                               # (... and its calm)
        wait_until(look, 2.0)
        assert seen and all(text.endswith("(paused while you browse)") and not on for _, text, on, _ in seen), seen
        assert wait_until(lambda: look() or b.model.loaded_experiment() == (str(exp), True), 20)
        first = min(t1 for t1, text, on, listed in seen if listed and t1 > t)     # (a round listed again)
        assert not any(on for t1, text, on, listed in seen if t < t1 < first), seen
    finally:
        b.close()


@pytest.mark.async_open
def test_at_todays_listing_times_clicks_a_few_seconds_apart_never_meet_a_round_being_listed(win, tmp_path,
                                                                                        monkeypatch):
    """Today's NAS (a round listed cold in 1.9 s, nothing else answered meanwhile), the app's
    own calm: a movie opened by path in an experiment of 8 rounds being loaded, then clicks on
    movies not read ahead 2-5 s apart, and 3 s after z jumps (the movie in memory: the jump
    needs nothing of the share). No round's listing begins within jobs.Gate.after_user() (6 s)
    of an action, a z jump included, so none waits for one (a listing met would add up to
    1.9 s); the experiment's load goes on once the user stops."""
    from test_rounds import experiment, first_drawn, fov, padded
    for name, value in (("LIST_QUIET_S", 1.5), ("LIST_AFTER_USER_S", 6.0), ("LIST_AFTER_MEDIANS", 3.0),
                        ("SLICE_MEDIANS", 2.0)):
        monkeypatch.setattr(jobs, name, value)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": list(range(12)) for i in range(8)})
    link = Link(4)
    share = SlowShare(**{**slow_movie.NAS_TODAY, "cold_base": 1.6, "spread": False}).install(   # (1.9 s a round)
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.01, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 1270 - 3 * 12)
    drawn = first_drawn(win, monkeypatch)
    win.open_path(fov(exp, "H4U5", 0))
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc, 10)
    acts, clicks = [], 0
    for act, gap in (("z", 4.0), ("click", 3.0), ("click", 2.0), ("click", 5.0), ("z", 3.5), ("click", 3.0),
                     ("click", 4.5)):
        pause(gap)
        t = time.monotonic()
        if act == "z":                                          # a z jump (a click 3 s later: 6.5 s or more
            z = 50 if win.doc.z != 50 else 10                   # after the action before)
            win.set_position(z=z)
            win.flush()
            assert wait_until(lambda: win.shown is not None and win.shown[2] == z and win._view_req is None, 5)
            acts.append((t, time.monotonic() - t))
            continue
        target = fov(exp, "H4U5", (3 + 2 * clicks) % 12)        # (not read ahead: 2 FOVs on)
        clicks += 1
        win.open_path(target, from_browser=True)

        def image():
            return next((s for p, s in drawn if p == target and s >= t), None)
        assert wait_until(image, 10), acts
        acts.append((t, image() - t))
    rounds = [(s, e) for p, s, e, c in share.listings if c and os.path.basename(p).startswith("H")]
    assert all(took < 0.9 for _, took in acts), acts
    assert not any(s < t + took and t < e for t, took in acts for s, e in rounds), (acts, rounds)
    last = acts[-1][0] + acts[-1][1]

    def first_after():
        return next((s for p, s, e, c in share.listings if c and os.path.basename(p).startswith("H") and s > last),
                    None)
    assert wait_until(lambda: first_after() is not None, jobs.gate.after_user() + 3.0)
    assert first_after() - last < jobs.gate.after_user() + 1.5          # (the load goes on once the user stops)


@pytest.mark.async_open
def test_at_todays_listing_times_z_jumps_a_few_seconds_apart_never_meet_a_round_being_listed(win, tmp_path,
                                                                                          monkeypatch):
    """Today's NAS, a .dax movie opened by path in an experiment of 8 rounds being loaded,
    read for longer than the user steps through it: z jumps 3-4 s apart (each needs planes not
    read yet). Each holds an experiment's listings back as a click does (jobs.Gate.after_user():
    the next jump, or a click, may come a few seconds later), so no round's listing begins
    while the user steps through z (a listing met holds a jump's reads up to 1.9 s)."""
    from test_rounds import experiment, first_drawn, fov, padded
    for name, value in (("LIST_QUIET_S", 1.5), ("LIST_AFTER_USER_S", 6.0), ("LIST_AFTER_MEDIANS", 3.0),
                        ("SLICE_MEDIANS", 2.0)):
        monkeypatch.setattr(jobs, name, value)
    exp = experiment(tmp_path / PROJECT, {f"H{i}U{i + 1}": list(range(12)) for i in range(8)})
    link = Link(4)
    share = SlowShare(**{**slow_movie.NAS_TODAY, "cold_base": 1.6, "spread": False}).install(   # (1.9 s a round)
        win, frames=lambda m: SlowMovie(m, latency=0.01, bandwidth=128 * 128 * 2 / 0.2, link=link),
        monkeypatch=monkeypatch)
    padded(share, exp, 1270 - 3 * 12)
    win.open_path(fov(exp, "H4U5", 0))
    assert wait_until(lambda: win.doc is not None and win._ready_doc is win.doc, 10)
    key = movie_key(win.doc.movie)
    steps = []
    for k, gap in enumerate((3.0, 3.5, 4.0, 3.0, 3.5, 4.0)):
        pause(gap)
        z = (win.doc.z + 17 + 9 * k) % win.doc.nz                      # (far: planes not read yet)
        t = time.monotonic()
        win.set_position(z=z)
        win.flush()
        assert wait_until(lambda: win.shown is not None and win.shown[2] == z and win._view_req is None, 10)
        steps.append((t, time.monotonic()))
    assert not all((key, f) in win.cache for f in range(win.doc.movie.n_frames))    # (still read meanwhile)
    began = [(round(s - steps[0][0], 2), os.path.basename(p)) for p, s, e, c in share.listings
             if c and os.path.basename(p).startswith("H") and steps[0][0] < s < steps[-1][1]]
    assert began == [], (began, [(round(a - steps[0][0], 2), round(b - a, 3)) for a, b in steps])
