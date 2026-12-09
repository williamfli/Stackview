"""Remote control (stackctl, python -m stackview.remote) of a window served in this process:
the CLI runs on a thread while the test runs the window's event loop."""
import json
import os
import shutil
import sys
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from helpers import data, settle, wait_until
from slow_movie import NAS_DAX, NAS_SHARE, SlowMovie, SlowShare
from stackview import hyperstack as hs
from stackview import presets, remote, ui_remote
from stackview.presets import Settings
from stackview.ui_main import MainWindow
from stackview.ui_remote import RemoteServer

DAX1 = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007")
ZARR1 = os.path.join(data("zscan"), "zarr_set", "Experiments", "H11C12", "Conv_zscan_000")
RANGES = [(1671, 2292), (1248, 2568), (860, 3447)]       # ImageJ's Auto at open of DAX1's channels


def fovs(folder, count, sidecars=(".inf", ".xml")):
    """count copies of DAX1 (c 3, z 60) as Conv_zscan_NNN.dax in folder (hard links)."""
    folder.mkdir(parents=True, exist_ok=True)
    src = folder.parent / "_src"
    if not src.exists():
        src.mkdir()
        for ext in (".dax", ".inf", ".xml"):
            shutil.copyfile(DAX1 + ext, src / ("m" + ext))
    out = []
    for k in range(count):
        base = folder / f"Conv_zscan_{k:03d}"
        for ext in (".dax",) + tuple(sidecars):
            os.link(src / ("m" + ext), str(base) + ext)
        out.append(str(base) + ".dax")
    return out


class Heartbeat:
    """Longest gap between 2 ms timer ticks: how long the event loop was blocked."""

    def __init__(self):
        self.ticks = []
        self.timer = QTimer()
        self.timer.setInterval(2)
        self.timer.timeout.connect(lambda: self.ticks.append(time.perf_counter()))
        self.timer.start()

    def max_gap(self):
        return max(np.diff(self.ticks)) if len(self.ticks) > 1 else 0.0


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1000, 750)
    w.show()
    w.server = RemoteServer(w)
    assert w.server.serving
    yield w
    w.close()


def cli(*argv):
    """stackctl's reply (remote.execute on a thread; this thread runs the event loop)."""
    assert "pytest" in os.environ["STACKVIEW_CONFIG_DIR"]    # never the user's windows
    box = {}
    th = threading.Thread(target=lambda: box.setdefault("r", remote.execute([str(a) for a in argv])))
    th.start()
    while th.is_alive():
        QApplication.processEvents()
        time.sleep(0.001)
    QApplication.processEvents()
    return json.loads(json.dumps(box["r"]))       # as printed


def ranges(d):
    return [d.display_range(c) for c in range(d.nc)]


# ---- the server and the registry ---------------------------------------------------------------
def test_each_window_serves_on_a_pipe_named_for_the_user_and_config_dir(win, tmp_path, monkeypatch):
    assert win.server.name.startswith(remote.name_prefix() + "-")
    assert remote.name_prefix(str(tmp_path / "a")) != remote.name_prefix(str(tmp_path / "b"))
    with monkeypatch.context() as m:
        m.setenv("USERNAME", "someone_else")
        assert remote.name_prefix() != win.server.name.rsplit("-", 2)[0]
    (e,) = remote.entries()
    assert (e["pid"], e["id"], e["server"]) == (os.getpid(), win.server.id, win.server.server.fullServerName())
    st = cli("status")
    assert st["ok"] and st["movie"] is None and st["window"]["pid"] == os.getpid()
    assert st["window"]["title"] == "StackView" and st["dialog"] is None


def test_another_config_dir_never_reaches_this_window(win, tmp_path, monkeypatch):
    monkeypatch.setenv("STACKVIEW_CONFIG_DIR", str(tmp_path / "other"))
    st = cli("status")
    assert not st["ok"] and st["running"] is False and "no StackView window" in st["error"]


def test_the_cli_config_dir_is_the_apps():
    assert remote.config_dir() == presets.config_dir()


def test_commands_go_to_the_window_activated_last(win, qapp, tmp_path):
    other = MainWindow(Settings())
    other.show()
    try:
        srv = RemoteServer(other)
        other.open_path(DAX1 + ".dax")
        win.server.touch()
        assert cli("status")["window"]["id"] == win.server.id
        srv.touch()
        st = cli("status")
        assert st["window"]["id"] == srv.id and st["movie"]["name"] == "Conv_zscan_007.dax"
        assert cli("status", "--pid", os.getpid())["window"]["id"] == srv.id
        assert "no StackView window with pid 1 " in cli("status", "--pid", 1)["error"]
        w = cli("windows")["windows"]
        assert [x["id"] for x in w] == [srv.id, win.server.id] and [x["default"] for x in w] == [True, False]
        assert all(x["responding"] for x in w) and w[0]["movie"].endswith("Conv_zscan_007.dax")
    finally:
        other.close()
    assert not srv.serving and len(remote.entries()) == 1     # closing stops serving, entry removed
    assert cli("status")["window"]["id"] == win.server.id


def test_stale_corrupt_and_foreign_entries(win):
    d = remote.registry_dir()
    stale = {"app": "stackview", "protocol": remote.PROTOCOL, "id": "1-1", "pid": 1, "activated": time.time() + 99,
             "started": 0, "server": "\\\\.\\pipe\\" + remote.name_prefix() + "-1-1"}
    with open(os.path.join(d, "1-1.json"), "w") as f:
        json.dump(stale, f)                                    # a killed window, activated "last"
    with open(os.path.join(d, "bad.json"), "w") as f:
        f.write("{not json")
    with open(os.path.join(d, "x-1.json"), "w") as f:
        json.dump({**stale, "id": "x-1", "app": "other"}, f)
    assert cli("status")["window"]["id"] == win.server.id
    assert sorted(os.listdir(d)) == sorted([f"{win.server.id}.json", "bad.json", "x-1.json"])


def test_the_window_runs_without_remote_control_if_its_server_cannot_start(qapp, monkeypatch):
    class Refusing(ui_remote.QLocalServer):
        def listen(self, name):
            return False

        def errorString(self):
            return "pipe refused (test)"
    monkeypatch.setattr(ui_remote, "QLocalServer", Refusing)
    w = MainWindow(Settings())
    w.show()
    try:
        srv = RemoteServer(w)
        assert not srv.serving and remote.entries() == []
        assert "Remote control is off: pipe refused (test)." in w.notes()
        assert w.note_label.toolTip().endswith("Remote control is off: pipe refused (test).")
        assert w.open_path(DAX1 + ".dax") and w.doc is not None
    finally:
        w.close()


@pytest.mark.async_view                   # (no waiting inside open_path: it would run the event loop)
def test_the_server_starts_in_the_event_loop_once_the_movie_given_is_drawn(qapp, monkeypatch):
    from PySide6.QtCore import QThread

    from stackview import __main__ as app_main
    from stackview import ui_main
    log, wins = [], []

    class Server:                         # records when it starts, then ends the event loop
        def __init__(self, win):
            log.append(("server", QThread.currentThread().loopLevel(), win.doc and win.doc.movie.path, win.loading()))
            wins.append(win)
            QTimer.singleShot(0, QApplication.instance().quit)

        def stop(self):
            log.append(("stop",))
    open_path = ui_main.MainWindow.open_path
    monkeypatch.setattr(ui_main.MainWindow, "open_path",
                        lambda self, *a, **k: (log.append(("open",)), open_path(self, *a, **k))[1])
    monkeypatch.setattr(ui_remote, "RemoteServer", Server)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    try:
        assert app_main.main([DAX1 + ".dax"]) == 0
    finally:
        for w in wins:
            w.close()
    assert log == [("open",), ("server", 1, DAX1 + ".dax", False), ("stop",)]   # in the event loop, once drawn


def test_requests_that_are_not_commands(win):
    box = {}

    def talk():
        name = win.server.server.fullServerName()
        with open(name, "r+b", buffering=0) as f:
            f.write(b"hello\n")
            box["garbage"] = f.read(1000)
        box["protocol"] = remote.send(name, {"protocol": 99, "cmd": "status"}, 5)
        box["unknown"] = remote.send(name, {"protocol": remote.PROTOCOL, "cmd": "explode"}, 5)
    th = threading.Thread(target=talk)
    th.start()
    while th.is_alive():
        QApplication.processEvents()
    assert json.loads(box["garbage"]) == {"ok": False, "error": "not a StackView request"}
    assert box["protocol"]["error"] == "this StackView speaks protocol 1, not 99"
    assert box["unknown"]["error"] == "unknown command 'explode'"


# ---- open --------------------------------------------------------------------------------------
def test_open_with_position_and_display(win, tmp_path):
    folder = tmp_path / "my data" / "H1U2"
    (movie,) = fovs(folder, 1)
    st = cli("open", movie, "--z", 10, "--mode", "color", "--channel", "647")
    d = win.doc
    assert st["ok"] and d.movie.path == movie and win.browser.shown_path == movie
    assert (d.mode, d.c, d.z, d.shown_channels()) == (hs.COLOR, 1, 9, [1])
    assert st["position"] == {"c": 2, "z": 10, "t": 1, "plane": 2 + 9 * 3, "file_frame": 29}
    assert st["layout"] == {"c": 3, "z": 60, "t": 1, "hyperstack": True, "order": "xyczt(default)", "mode": "Color",
                            "source": "hal", "found": "HAL settings: 3 channels (750/647/488), 60 z"}
    assert st["channel_names"] == ["750", "647", "488"] and st["active_channels"] == [2]
    assert [(c["min"], c["max"]) for c in st["channels"]] == RANGES
    assert [c["drawn"] for c in st["channels"]] == [False, True, False]
    assert st["movie"]["frames"] == 180 and st["frames_total"] == 180 and st["files_root"] == str(tmp_path / "my data")
    assert win.windowTitle() == st["window"]["title"]
    st = cli("open", movie[:-4] + ".inf", "--channels", "750,488", "--mode", "composite")      # the .inf too
    assert st["ok"] and win.doc.shown_channels() == [0, 2] and st["active_channels"] == [1, 3]
    assert win.doc.z == 9                                     # the same layout: the view is kept


def test_a_command_that_changes_the_image_raises_the_window_unless_told_not_to(win):
    assert win.open_path(DAX1 + ".dax")
    win.setWindowState(Qt.WindowMinimized)
    st = cli("goto", "--z", 3, "--no-raise")
    assert st["ok"] and win.isMinimized() and st["window"]["minimized"]
    st = cli("goto", "--z", 4)
    assert st["ok"] and not win.isMinimized() and not st["window"]["minimized"]
    win.setWindowState(Qt.WindowMinimized)
    assert cli("status")["window"]["minimized"]                # status and snapshot leave it alone
    assert not cli("open", DAX1 + ".dax")["window"]["minimized"]


def test_paths_are_made_absolute_from_the_callers_folder(monkeypatch, tmp_path):
    unc = r"\\192.0.2.10\Lab_NAS_8\2026 x\Experiments\H1C2\Conv_zscan_009.zarr"
    assert remote._abs(unc) == unc and remote._abs(unc + '"') == unc       # (pure string work)
    monkeypatch.setenv("STACKCTL_CWD", str(tmp_path))
    assert remote._abs(r"a b\m.dax") == str(tmp_path / "a b" / "m.dax")
    assert remote._abs("D:") == "D:\\"


def test_a_share_path_that_lost_a_backslash_in_git_bash_is_a_share_path_again(monkeypatch, tmp_path):
    """Claude Code's Bash tool turns '\\\\server' into '\\server' (pure string work: no share is reached)."""
    unc = r"\\192.0.2.10\Lab_NAS_8\20261101_hrct_h1\Experiments\H11C12\Conv_zscan_009.zarr"
    monkeypatch.setenv("STACKCTL_CWD", str(tmp_path))
    assert remote._abs(unc[1:]) == unc                                    # an IP address
    assert remote._abs(unc.replace("\\", "/")) == unc                     # //server/share/... as advised
    named = r"\\nas-a\data\x.dax"
    assert remote._abs(named[1:], hosts={"nas-a"}) == named               # the host of a find root
    drive = os.path.splitdrive(str(tmp_path))[0]
    assert remote._abs(r"\other\data\x.dax", hosts={"nas-a"}) == drive + r"\other\data\x.dax"
    assert remote.find_roots(given=r"\192.0.2.10\Lab_NAS_6;\\nas-a\b") == \
        [r"\\192.0.2.10\Lab_NAS_6", r"\\nas-a\b"]
    seen, real = [], os.path.exists
    folder = (drive + r"\10.1.2.3\x").lower()                             # a folder named like a host ...

    def exists(p):
        seen.append(p)
        return p.lower() == folder or (not p.startswith("\\\\") and real(p))
    monkeypatch.setattr(remote.os.path, "exists", exists)
    assert remote._abs(r"\10.1.2.3\x") == drive + r"\10.1.2.3\x"          # ... that exists stays that folder
    st = remote.run(["open", unc[1:]])
    assert st == {"ok": False, "error": f"not found: {unc}"} and unc in seen
    st = remote.run(["open", r"\nas-b\data\x.dax"])                     # no host known: a hint
    assert not st["ok"] and st["error"].startswith(f"not found: {drive}\\nas-b\\") and "//server/share/" in st["error"]


def test_open_a_store_by_a_file_inside_it(win):
    st = cli("open", os.path.join(ZARR1 + ".zarr", "data", ".zarray"))
    assert st["ok"] and st["movie"]["array"] == "data" and st["layout"]["z"] == 40
    assert st["position"]["z"] == 21 and st["layout"]["mode"] == "Composite"


def test_a_store_with_several_arrays_is_reported_not_asked_about(win, gen):
    assert win.open_path(DAX1 + ".dax")
    closer = QTimer()                                          # (if a dialog were left open: close it)
    closer.timeout.connect(lambda: QApplication.activeModalWidget() and QApplication.activeModalWidget().reject())
    closer.start(4000)
    try:
        t = time.perf_counter()
        st = cli("open", gen["candidates"], "--timeout", 3)
        assert time.perf_counter() - t < 2 and not st["ok"]
        assert st["error"].startswith("candidates_v3.zarr holds several image arrays (") and "thumb" in st["error"]
        assert st["error"].endswith(f"open one by its folder, e.g. {os.path.join(gen['candidates'], 'sub', 'movie')}")
        assert ui_remote.modal_dialog() is None and cli("status")["dialog"] is None and win.errors == []
        assert win.doc.movie.path == DAX1 + ".dax"
        st = cli("open", os.path.join(gen["candidates"], "thumb"))
        assert st["ok"] and st["movie"]["array"] == "thumb"
    finally:
        closer.stop()


def test_the_movie_shown_is_not_opened_again(win):
    assert win.open_path(DAX1 + ".dax")
    doc = win.doc
    st = cli("open", DAX1 + ".dax", "--z", 5)
    assert st["ok"] and win.doc is doc and doc.z == 4


@pytest.mark.parametrize("movie, other_name", [(DAX1 + ".dax", DAX1 + ".inf"),
                                               (ZARR1 + ".zarr", os.path.join(ZARR1 + ".zarr", "data", ".zarray"))])
def test_the_movie_shown_by_another_of_its_names_is_not_opened_again(win, movie, other_name):
    """Its .inf, or a file inside its store, names the movie shown: it stays as it is (the B&C
    ranges set by hand included), and the options are applied."""
    assert win.open_path(movie)
    doc = win.doc
    st = cli("contrast", "--channel", 1, "--min", 200, "--max", 900)
    assert st["ok"] and ranges(doc)[0] == (200, 900)
    st = cli("open", other_name, "--z", 10)
    assert st["ok"] and win.doc is doc and doc.z == 9 and ranges(doc)[0] == (200, 900)
    assert st["movie"]["path"] == movie and win.errors == []
    assert settle(win) and win._prefetch_centre is not None    # (its reading goes on)


def test_bad_input_changes_nothing(win, tmp_path):
    assert win.open_path(DAX1 + ".dax")
    d = win.doc
    before = (d.c, d.z, d.mode, list(d.active), ranges(d))
    for argv, error in [(("goto", "--z", 0), "numbers start at 1"),
                        (("goto", "--z", 61), "z must be from 1 to 60, not 61"),
                        (("goto", "--t", 2), "t must be from 1 to 1"),
                        (("goto", "--channel", 561), "no channel '561': the channels are 750, 647, 488 (or 1-3)"),
                        (("goto", "--channel", 4, "--z", 3), "no channel '4'"),
                        (("goto", "--mode", "rainbow"), "mode must be one of"),
                        (("goto",), "give at least one of"),
                        (("contrast", "--min", 5), "give one of --auto, --reset, or --min A --max B"),
                        (("contrast", "--min", 5, "--max", 1), "--max must not be below --min"),
                        (("contrast", "--auto", "--reset"), "give one of"),
                        (("open", tmp_path / "nothing.dax"), "not found"),
                        (("snapshot", tmp_path / "x.jpg"), "must end in .png"),
                        (("snapshot", tmp_path / "no" / "x.png"), "no such folder"),
                        (("status", "--timeout", 0), "not a positive number of seconds"),
                        (("frobnicate",), "invalid choice")]:
        st = cli(*argv)
        assert not st["ok"] and error in st["error"], (argv, st)
    assert (d.c, d.z, d.mode, list(d.active), ranges(d)) == before and win.doc is d and win.errors == []


def test_an_open_that_fails_is_reported(win, tmp_path):
    assert win.open_path(DAX1 + ".dax")
    broken = tmp_path / "broken.dax"
    broken.write_bytes(b"\0" * 10)                            # no .inf
    st = cli("open", broken)
    assert not st["ok"] and "No .inf file" in st["error"]
    assert win.doc.movie.path == DAX1 + ".dax" and win.errors == []        # no dialog


def test_options_the_movie_cannot_take_are_reported_once_it_is_open(win):
    st = cli("open", DAX1 + ".dax", "--z", 99, "--mode", "color")
    assert not st["ok"] and st["error"] == ("Conv_zscan_007.dax is open, but z must be from 1 to 60, not 99; "
                                            "nothing else was changed")
    assert win.doc.mode == hs.COMPOSITE and win.doc.z == 30


def test_several_channels_are_drawn_in_composite(win, tmp_path):
    a, b = fovs(tmp_path / "Exp" / "H1U2", 2)
    assert cli("open", a, "--mode", "color", "--channel", "647")["ok"]
    d = win.doc
    st = cli("goto", "--channels", "750,488")                  # Color draws one channel: Composite
    assert st["ok"] and st["layout"]["mode"] == "Composite" and st["active_channels"] == [1, 3]
    assert (d.mode, d.shown_channels()) == (hs.COMPOSITE, [0, 2])
    assert cli("goto", "--mode", "grayscale", "--channel", 2)["ok"] and d.shown_channels() == [1]
    before = (d.mode, d.c, d.z, list(d.active))
    st = cli("goto", "--mode", "color", "--channels", "647,488", "--z", 3)
    assert st == {"ok": False, "error": "Color mode draws one channel: give one channel, or --mode composite "
                                        "to draw 647 and 488"}
    assert (d.mode, d.c, d.z, list(d.active)) == before
    st = cli("open", b, "--channels", "750,488")               # Grayscale is kept from the movie before
    assert st["ok"] and st["layout"]["mode"] == "Composite" and st["active_channels"] == [1, 3]
    assert cli("goto", "--channels", 2)["ok"] and win.doc.shown_channels() == [1]     # one: Composite still
    st = cli("open", a, "--mode", "grayscale", "--channels", "C1,C3")
    assert not st["ok"] and st["error"] == ("Conv_zscan_000.dax is open, but Grayscale mode draws one channel: "
                                            "give one channel, or --mode composite to draw 750 and 488; "
                                            "nothing else was changed")
    assert (win.doc.mode, win.doc.shown_channels()) == (hs.COMPOSITE, [1])


def test_all_colours_from_claude_draw_every_channel_after_one_was_unticked_in_the_tool(win, tmp_path):
    """find's note for 'all colours' is --mode composite: it draws every channel, also when
    the user unticked one in the Channels tool (ImageJ's Composite to Composite would keep the
    ticks: Claude would report the tri-colour view while a colour stays hidden), and with
    --channel it makes that channel current."""
    a, b = fovs(tmp_path / "Exp" / "H1U2", 2)
    assert cli("open", a)["ok"] and win.doc.shown_channels() == [0, 1, 2]
    win.channels.boxes[1].click()                              # the user unticks 647
    assert win.doc.shown_channels() == [0, 2] and win.doc.mode == hs.COMPOSITE
    st = cli("goto", "--mode", "composite")
    assert st["ok"] and st["active_channels"] == [1, 2, 3] and win.doc.shown_channels() == [0, 1, 2]
    assert win.channels.boxes[1].checkState() == Qt.Checked
    win.channels.boxes[1].click()                              # unticked again: kept by the next movie ...
    st = cli("open", b, "--mode", "composite", "--channel", "488")
    assert st["ok"] and st["active_channels"] == [1, 2, 3] and st["position"]["c"] == 3   # ... unless asked so
    st = cli("goto", "--channels", "750,488")
    assert st["ok"] and st["active_channels"] == [1, 3]
    assert cli("goto", "--mode", "color")["active_channels"] == [3]
    assert cli("goto", "--mode", "composite")["active_channels"] == [1, 2, 3]


@pytest.mark.async_open
def test_an_open_on_a_slow_share_never_blocks_the_window(win, tmp_path, monkeypatch):
    a, b = fovs(tmp_path / "Exp" / "H1U2", 2)
    SlowShare(**NAS_SHARE).install(win, frames=lambda m: SlowMovie(m, **NAS_DAX), monkeypatch=monkeypatch)
    beat = Heartbeat()
    t = time.perf_counter()
    st = cli("open", a, "--z", 12)
    assert st["ok"] and st["position"]["z"] == 12 and st["layout"]["c"] == 3
    assert time.perf_counter() - t > 0.06                     # it waited for the metadata ...
    assert beat.max_gap() < 0.1                               # ... in the event loop
    assert settle(win) and win.doc.z == 11


@pytest.mark.async_open
def test_a_command_that_waits_too_long_times_out(win, tmp_path, monkeypatch):
    (a,) = fovs(tmp_path / "Exp" / "H1U2", 1)
    SlowShare(**{**NAS_SHARE, "movie": (1.5, 1.5)}).install(win, monkeypatch=monkeypatch)
    t = time.perf_counter()
    st = cli("open", a, "--timeout", 0.4)
    assert st == {"ok": False, "error": "timed out after 0.4 s waiting for Conv_zscan_000.dax to open"}
    assert time.perf_counter() - t < 1.0
    assert settle(win) and win.doc.movie.path == a            # the open goes on


@pytest.mark.async_open
def test_a_command_cut_short_by_closing_the_window_says_so(win, tmp_path, monkeypatch):
    (a,) = fovs(tmp_path / "Exp" / "H1U2", 1)
    SlowShare(**{**NAS_SHARE, "movie": (3.0, 3.0)}).install(win, monkeypatch=monkeypatch)
    QTimer.singleShot(500, win.close)
    t = time.perf_counter()
    st = cli("open", a)
    assert st == {"ok": False, "error": "the StackView window was closed while the command was waiting"}
    assert time.perf_counter() - t < 2 and not win.server.serving and remote.entries() == []


def test_a_connection_dropped_without_a_reply_says_so(win, monkeypatch):
    monkeypatch.setattr(win.server, "dispatch", lambda req, cmd, args: req._close())     # (as a crash would)
    assert cli("status") == {"ok": False,
                             "error": "StackView closed the connection without replying (was the window closed?)"}


@pytest.mark.async_open
def test_an_open_superseded_by_the_user_says_so(win, tmp_path, monkeypatch):
    (a,), (b,) = fovs(tmp_path / "Exp" / "H1U2", 1), fovs(tmp_path / "Exp" / "H2U3", 1)
    SlowShare(**{**NAS_SHARE, "movie": (0.5, 0.5)}).install(win, monkeypatch=monkeypatch)
    QTimer.singleShot(150, lambda: win.open_path(b))           # the user clicks another movie meanwhile
    st = cli("open", a)
    assert st == {"ok": False, "error": "Conv_zscan_000.dax was not opened: another image stack was opened "
                                        "(or the image stack closed) meanwhile"}
    assert settle(win) and win.doc.movie.path == b


@pytest.mark.async_open
def test_a_pixel_guess_of_the_layout_is_waited_for(win, tmp_path):
    (a,) = fovs(tmp_path / "Exp" / "H1U2", 1, sidecars=(".inf",))      # no HAL settings
    st = cli("open", a, "--channel", 3)
    assert st["ok"] and st["layout"]["source"] == "pixels" and st["layout"]["c"] == 3
    assert st["position"]["c"] == 3 and st["layout"]["found"].startswith("Guessed from pixel values: 3 channels")


@pytest.mark.async_open
def test_the_movie_shown_whose_channels_are_being_guessed_is_waited_for(win, tmp_path, monkeypatch):
    movies = fovs(tmp_path / "Exp" / "H1U2", 2, sidecars=(".inf",))   # no HAL settings: guessed from pixels
    SlowShare(**NAS_SHARE).install(win, frames=lambda m: SlowMovie(m, latency=0.3), monkeypatch=monkeypatch)
    for movie, argv, pos in ((movies[0], ("open", movies[0], "--mode", "color", "--channel", 2), (2, 31)),
                             (movies[1], ("goto", "--channel", 3, "--z", 5), (3, 5))):
        win.open_path(movie, from_browser=True)
        assert wait_until(lambda: win.doc is not None and win.doc.movie.path == movie and win.layout_pending(), 5)
        assert win.doc.nc == 1                                 # a plain stack until the guess ends (~1.8 s)
        st = cli(*argv)
        assert st["ok"], st
        assert st["layout"]["source"] == "pixels" and st["layout"]["c"] == 3 and st["layout"]["mode"] == "Color"
        assert (st["position"]["c"], st["position"]["z"]) == pos and st["active_channels"] == [pos[0]]
    assert settle(win)


def test_an_open_of_the_movie_shown_drops_a_keyboard_move_still_to_open(win, tmp_path, monkeypatch):
    from stackview import ui_browser
    movies = fovs(tmp_path / "Exp" / "H1U2", 3)
    monkeypatch.setattr(ui_browser, "QUICK_OPEN_MS", 1500)      # (the CLI comes well within the pause)
    monkeypatch.setattr(ui_browser, "OPEN_DELAY_MS", 1500)
    assert win.open_path(movies[1])
    assert wait_until(lambda: win.browser.tree.currentIndex().isValid())
    win.browser.tree.setFocus()
    QTest.keyClick(win.browser.tree, Qt.Key_Down)               # selects FOV 2: it opens after the pause
    assert win.browser.pending_path == movies[2]
    st = cli("open", movies[1], "--z", 10)
    assert st["ok"] and st["movie"]["path"] == movies[1] and st["position"]["z"] == 10
    wait_until(lambda: False, 1.8)
    assert win.doc.movie.path == movies[1] and win.doc.z == 9 and win.browser.pending_path is None


def test_next_and_previous_movie_in_the_folder(win, tmp_path):
    movies = fovs(tmp_path / "Exp" / "H1U2", 3)
    assert cli("open", movies[1], "--mode", "grayscale")["ok"]
    st = cli("next")
    assert st["ok"] and st["movie"]["path"] == movies[2] and st["layout"]["mode"] == "Grayscale"
    st = cli("next")
    assert not st["ok"] and st["error"] == "Conv_zscan_002.dax is the last image stack in its folder"
    assert win.doc.movie.path == movies[2]
    win.browser.set_root(str(tmp_path))                       # the Files dock shows another folder
    assert cli("prev")["movie"]["path"] == movies[1]
    assert cli("prev")["movie"]["path"] == movies[0]
    assert "is the first image stack" in cli("prev")["error"]
    assert win.browser.shown_path == movies[0]


def test_next_gets_past_a_movie_that_cannot_be_opened(win, tmp_path):
    """As Ctrl+. (the selection stays on a movie that could not be opened, and the next press
    goes on from it): `next` again after one that failed goes on to the movie after it, and
    the error says so; `prev` likewise."""
    movies = fovs(tmp_path / "Exp" / "H1U2", 4)
    os.remove(movies[1][:-4] + ".inf")                          # a .dax without its .inf
    os.remove(movies[1][:-4] + ".xml")
    assert cli("open", movies[0])["ok"]
    st = cli("next")
    assert not st["ok"] and "Conv_zscan_001.dax" in st["error"]
    assert st["error"].endswith("; Conv_zscan_000.dax is still shown; `next` again goes on to Conv_zscan_002.dax")
    assert win.doc.movie.path == movies[0]
    st = cli("next")
    assert st["ok"] and st["movie"]["path"] == movies[2]
    st = cli("prev")
    assert not st["ok"] and st["error"].endswith("`prev` again goes on to Conv_zscan_000.dax")
    st = cli("prev")
    assert st["ok"] and st["movie"]["path"] == movies[0]
    assert not cli("next")["ok"]                               # failed again: from it, back is the movie shown
    st = cli("prev")
    assert st["ok"] and st["movie"]["path"] == movies[0] and win.doc.movie.path == movies[0]


def test_next_finds_a_movie_recorded_since_the_folder_was_listed(win, tmp_path):
    movies = fovs(tmp_path / "Exp" / "H1U2", 2)
    assert cli("open", movies[1])["ok"]
    for ext in (".dax", ".inf", ".xml"):                       # HAL records the next FOV
        os.link(movies[0][:-4] + ext, movies[1][:-5] + "2" + ext)
    st = cli("next")                                           # the folder is listed again, as by Ctrl+.
    assert st["ok"] and st["movie"]["path"] == movies[1][:-5] + "2.dax"
    st = cli("next")
    assert not st["ok"] and st["error"] == "Conv_zscan_002.dax is the last image stack in its folder"


def test_goto_and_contrast(win):
    assert win.open_path(DAX1 + ".dax")
    d = win.doc
    st = cli("goto", "--z", 31, "--channel", "488")
    assert st["ok"] and (d.c, d.z) == (2, 30) and settle(win)
    st = cli("contrast", "--auto")                             # ImageJ's 2nd click on the open-time plane
    lo, hi = ranges(d)[2]
    assert st["ok"] and RANGES[2][0] < lo and hi < RANGES[2][1] and ranges(d)[:2] == RANGES[:2]
    assert (st["channels"][2]["min"], st["channels"][2]["max"]) == (lo, hi)
    win.contrast.reset()
    assert ranges(d)[2] != (lo, hi)
    st = cli("contrast", "--channel", 1, "--min", 100, "--max", 2000.4)
    assert st["ok"] and d.c == 0 and ranges(d)[0] == (100, 2000) and st["position"]["c"] == 1
    st = cli("contrast", "--reset", "--channel", "750")
    plane = d.plane(c=0)
    assert ranges(d)[0] == (int(plane.min()), int(plane.max()))


def test_a_channel_made_current_from_claude_is_ticked(win):
    """goto --channel and contrast --channel on a channel unticked in the Channels tool tick it
    (B&C never adjusts a channel off screen; the tool has no partly ticked box), and it stays
    drawn when B&C moves on."""
    assert win.open_path(DAX1 + ".dax")
    win.channels.boxes[1].click()                              # the user unticks 647
    st = cli("goto", "--channel", "647")
    assert st["ok"] and st["position"]["c"] == 2 and st["active_channels"] == [1, 2, 3]
    assert [b.checkState() for b in win.channels.boxes] == [Qt.Checked] * 3
    st = cli("goto", "--channel", "488")
    assert st["ok"] and st["active_channels"] == [1, 2, 3]
    win.channels.boxes[0].click()                              # 750 unticked
    st = cli("contrast", "--channel", "750", "--auto")
    assert st["ok"] and st["position"]["c"] == 1 and st["active_channels"] == [1, 2, 3]
    assert [b.checkState() for b in win.channels.boxes] == [Qt.Checked] * 3


def test_auto_with_the_bc_panel_closed(win):
    assert win.open_path(DAX1 + ".dax")
    win.contrast_dock.hide()
    assert cli("goto", "--z", 40)["ok"] and settle(win)
    assert win.contrast.stats is None                         # no statistics made for a closed panel
    before = ranges(win.doc)[0]
    st = cli("contrast", "--auto")
    assert st["ok"] and ranges(win.doc)[0] != before and win.contrast.stats is not None


@pytest.mark.async_open
def test_a_contrast_whose_movie_is_replaced_or_still_opening_fails_at_once(win, tmp_path, monkeypatch):
    (a,), (b,) = (fovs(tmp_path / "Exp" / r, 1) for r in ("H1U2", "H2U3"))
    c = fovs(tmp_path / "Exp" / "H3U4", 2)[1]                 # (another FOV: not read ahead as H3U4's FOV 0 is)
    SlowShare(**NAS_SHARE).install(win, frames=lambda m: SlowMovie(m, latency=1.5), monkeypatch=monkeypatch)
    assert cli("open", a, "--mode", "color")["ok"]
    QTimer.singleShot(300, lambda: win.open_path(b, from_browser=True))   # the user clicks that FOV of H2U3
    t = time.perf_counter()
    st = cli("contrast", "--channel", 3, "--auto", "--timeout", 6)       # 488's plane takes 1.5 s
    assert st == {"ok": False, "error": "Conv_zscan_000.dax was replaced by H2U3\\Conv_zscan_000.dax before its "
                                        "plane was read; nothing was changed"}
    assert time.perf_counter() - t < 1.5 and settle(win) and win.doc.movie.path == b
    before = (ranges(win.doc), win.doc.c)
    SlowShare(**{**NAS_SHARE, "movie": (1.0, 1.0)}).install(win, monkeypatch=monkeypatch)
    assert win.open_path(c, from_browser=True) is None                   # its metadata take 1 s
    t = time.perf_counter()
    st = cli("contrast", "--auto", "--timeout", 6)
    assert st == {"ok": False, "error": "Conv_zscan_001.dax is being opened: try again once it is open; "
                                        "nothing was changed"}
    assert time.perf_counter() - t < 0.5 and (ranges(win.doc), win.doc.c) == before
    assert settle(win) and win.doc.movie.path == c


def test_a_plain_stack_has_no_channels_to_choose(win, gen):
    assert win.open_path(gen["le"])
    st = cli("goto", "--channel", 1)
    assert st["error"] == "this image has one channel (no channel, mode or channels to set)"
    st = cli("goto", "--z", 2)
    assert st["ok"] and win.doc.plane_index() == 1 and st["layout"]["mode"] == "Grayscale"
    assert "frame must be from" in cli("goto", "--z", 999)["error"]


@pytest.mark.async_open
def test_snapshot_waits_for_the_image_and_writes_what_the_image_area_shows(win, tmp_path, monkeypatch):
    (movie,) = fovs(tmp_path / "Exp" / "H1U2", 1)
    SlowShare(**NAS_SHARE).install(win, frames=lambda m: SlowMovie(m, latency=0.3), monkeypatch=monkeypatch)
    assert cli("open", movie)["ok"] and settle(win)
    out = tmp_path / "shot.png"
    st = cli("goto", "--z", 5, "--mode", "color")
    assert st["ok"] and st["loading"]
    st = cli("snapshot", out)
    assert st["ok"] and st["complete"] and st["status"]["position"]["z"] == 5 and not win.loading()
    img = QImage(str(out))
    want = win.canvas.grab().toImage()
    assert (img.width(), img.height()) == (st["width"], st["height"]) == (want.width(), want.height())
    assert img.convertToFormat(want.format()) == want


def test_a_dialog_in_the_window_refuses_what_would_change_the_image(win, tmp_path):
    assert win.open_path(DAX1 + ".dax")
    box = QMessageBox(QMessageBox.Information, "Test dialog", "modal", parent=win)
    replies = {}

    def ask():
        replies["goto"] = remote.execute(["goto", "--z", "3"])
        replies["open"] = remote.execute(["open", ZARR1 + ".zarr"])
        replies["status"] = remote.execute(["status"])
        replies["snapshot"] = remote.execute(["snapshot", str(tmp_path / "s.png")])
    th = threading.Thread(target=ask)
    poll = QTimer()
    poll.timeout.connect(lambda: th.is_alive() or box.done(0))
    QTimer.singleShot(0, lambda: (th.start(), poll.start(20)))
    box.exec()
    assert not th.is_alive()
    assert replies["goto"] == {"ok": False, "error": "StackView is showing a dialog (Test dialog): close it first "
                                                     "(status and snapshot still work)"}
    assert not replies["open"]["ok"] and "dialog" in replies["open"]["error"]
    assert replies["status"]["ok"] and replies["status"]["dialog"] == "Test dialog"
    assert replies["snapshot"]["ok"] and (tmp_path / "s.png").exists()
    assert win.doc.z == 30 and win.doc.movie.path == DAX1 + ".dax"


# ---- settings ----------------------------------------------------------------------------------
def test_find_roots_come_from_the_settings_and_are_kept_by_the_app(tmp_path):
    s = Settings()
    assert remote.find_roots() == []              # none built in: find says how to name them
    assert remote.run(["find", "fov", "9"]) == {"ok": False, "error": remote.locate.NO_ROOTS}
    os.makedirs(os.path.dirname(s.path), exist_ok=True)
    with open(s.path, "w") as f:
        json.dump({"find_roots": ["\\\\nas\\a", "D:/data"], "presets": {}}, f)
    s.reload()
    s.set_browser_root("D:\\x")                               # the app writes the file ...
    with open(s.path) as f:
        assert json.load(f)["find_roots"] == ["\\\\nas\\a", "D:/data"]      # ... keeping the key
    assert remote.find_roots() == ["\\\\nas\\a", "D:\\data"]
    assert remote.find_roots(given="X:\\p ; \\\\s\\q") == ["X:\\p", "\\\\s\\q"]


def test_a_command_holds_back_listings_nobody_waits_for_for_a_minute(win, monkeypatch):
    """The next command comes from the user's words to Claude, a while later, the window idle
    meanwhile: no cold folder listing nobody waits for may start in between (a command's reads
    would wait for it)."""
    from stackview import jobs
    monkeypatch.setattr(jobs, "REMOTE_QUIET_S", 60.0, raising=False)
    monkeypatch.setattr(jobs.gate, "_calm_until", 0.0)
    assert cli("status")["ok"]
    assert jobs.gate.wait("\\nas") > 50
