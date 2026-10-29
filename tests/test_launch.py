"""The launch of `python -m stackview` (as the desktop shortcut and run_stackview.bat start it):
the window is painted first, then the rest follows. A sitecustomize hook records, in the app's
own process, what was done and imported at the window's first paint and after it, then ends
the process (see HOOK)."""
import json
import os
import subprocess
import sys

import pytest

from make_data import movie, write_dax, write_hal_v2

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = r'''import json, os, sys, threading, time
if os.environ.get("SV_LAUNCH_OUT") and sys.orig_argv[1:3] == ["-m", "stackview"]:
    OUT, CFG = os.environ["SV_LAUNCH_OUT"], os.environ["STACKVIEW_CONFIG_DIR"]
    MOVIE = bool(sys.orig_argv[3:])
    CLICK = os.environ.get("SV_LAUNCH_CLICK")       # a movie opened from the Files dock SV_LAUNCH_CLICK_MS after the paint
    WATCH = ("numpy", "zarr", "numcodecs", "stackview.ui_remote", "stackview.ui_hyperstack")
    TIMED = ("xml.etree.ElementTree",)              # (its import timed too: before numcodecs, after the paint)
    SLOW = ("hashlib", "getpass", "PySide6.QtNetwork", "stackview.remote")    # (imported after the first paint)
    log = {"events": [], "imported_by": {}, "main_after_paint": []}

    def event(name, **kw):
        log["events"].append(dict(name=name, thread=threading.current_thread().name, t=time.perf_counter(), **kw))

    def finish():
        log["modules"] = {m: m in sys.modules for m in WATCH}
        with open(OUT, "w") as f:
            json.dump(log, f)
        os._exit(0)
    threading.Timer(30.0, finish).start()

    def patch(ui_main):
        import _imp
        from PySide6.QtCore import QEvent, QObject, QTimer
        from stackview import jobs, listing_cache
        read, share = listing_cache.ListingCache._read, jobs.Gate.share

        def _read(self):
            event("listings read")
            return read(self)

        def _share(self, folder):
            event("gate shared")
            return share(self, folder)
        listing_cache.ListingCache._read, jobs.Gate.share = _read, _share
        init, render = ui_main.MainWindow.__init__, ui_main.MainWindow.render

        class Painted(QObject):
            def eventFilter(self, obj, ev):
                if ev.type() == QEvent.Paint and not any(e["name"] == "first paint" for e in log["events"]):
                    event("first paint", modules={m: m in sys.modules for m in WATCH},
                          pycs=getattr(_imp, "check_hash_based_pycs", None))
                    if CLICK:
                        QTimer.singleShot(int(os.environ.get("SV_LAUNCH_CLICK_MS", "200")), lambda: (
                            event("click"), obj.browser.open_requested.emit(CLICK)))
                return False

        def rendered(self):
            render(self)
            if (MOVIE or CLICK) and self.shown is not None and not any(e["name"] == "image" for e in log["events"]):
                event("image")

        def done(win):
            remote = os.path.join(CFG, "remote")
            if (any(e["name"] == "first paint" for e in log["events"]) and win.browser.model.rowCount()
                    and (not (MOVIE or CLICK) or any(e["name"] == "image" for e in log["events"]))
                    and os.path.isdir(remote) and os.listdir(remote) and "numcodecs" in sys.modules):
                log["rows"] = [win.browser.model.index(r, 0).data() for r in range(win.browser.model.rowCount())]
                log["root"] = win.browser.root
                finish()

        def wrapped(self, *a, **k):
            event("window made")
            init(self, *a, **k)
            self._probe = Painted()
            self.installEventFilter(self._probe)
            self._probe_timer = QTimer()
            self._probe_timer.timeout.connect(lambda: done(self))
            self._probe_timer.start(20)
        ui_main.MainWindow.__init__, ui_main.MainWindow.render = wrapped, rendered

    class Finder:
        def find_spec(self, name, path=None, target=None):
            if name not in WATCH and name not in SLOW and name not in TIMED and name != "stackview.ui_main":
                return None
            for f in sys.meta_path:
                if f is not self and hasattr(f, "find_spec"):
                    spec = f.find_spec(name, path, target)
                    if spec is not None:
                        break
            else:
                return None
            run = spec.loader.exec_module

            def exec_module(module):
                log["imported_by"][name] = threading.current_thread().name
                if threading.current_thread() is threading.main_thread() and any(
                        e["name"] == "first paint" for e in log["events"]):
                    log["main_after_paint"].append(name)
                began = time.perf_counter()
                run(module)
                log.setdefault("import_times", {})[name] = (began, time.perf_counter())
                if name == "stackview.ui_main":
                    patch(module)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Finder())
'''


def launch(tmp_path, root, movie_path=None, click=None):
    """Start `python -m stackview [movie]` in the app folder with a fresh settings folder that
    remembers `root` for the Files dock (click: a movie opened from it 0.2 s after the window's
    first paint); returns what the hook recorded."""
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(HOOK)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "settings.json").write_text(json.dumps({"browser_root": str(root)}))
    (cfg / "listings.json").write_text(json.dumps({"format": "stackview-listings", "version": 2, "folders": {}}))
    out = tmp_path / "launch.json"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    env.update(PYTHONPATH=str(hook), SV_LAUNCH_OUT=str(out), STACKVIEW_CONFIG_DIR=str(cfg), QT_QPA_PLATFORM="offscreen")
    if click:
        env.update(SV_LAUNCH_CLICK=click, SV_LAUNCH_CLICK_MS="200")
    args = [sys.executable, "-m", "stackview"] + ([movie_path] if movie_path else [])
    subprocess.run(args, cwd=APP, env=env, capture_output=True, text=True, timeout=60)
    log = json.loads(out.read_text())
    log["names"] = [e["name"] for e in log["events"]]
    return log


def experiment(tmp_path):
    exp = tmp_path / "20261022_proj" / "Experiments"
    for r in ("H0C1", "H1C2", "H2C3"):
        (exp / r).mkdir(parents=True)
    return exp


def test_the_window_is_painted_before_the_rest_is_done(tmp_path):
    """Started without a movie (the desktop shortcut): numpy is imported on a thread of its own
    (beside Qt's imports), and none of zarr, numcodecs, the remote control, the Stack to
    Hyperstack dialog, the listing cache or the gate's sharing comes before the window's first
    paint; then the listing cache is read (on a thread), the Files dock shows the folder
    remembered, the gate is shared, the remote control starts and numcodecs is imported (so
    that the first zarr movie opened does not wait for it). zarr is never imported."""
    exp = experiment(tmp_path)
    log = launch(tmp_path, exp)
    names = log["names"]
    paint = names.index("first paint")
    assert log["events"][paint]["modules"] == {"numpy": True, "zarr": False, "numcodecs": False,
                                               "stackview.ui_remote": False, "stackview.ui_hyperstack": False}
    assert log["imported_by"]["numpy"] == "stackview-preload"
    assert log["events"][paint]["pycs"] == "default"                 # (numpy's .pyc files trusted only meanwhile)
    assert names.index("listings read") > paint and names.index("gate shared") > paint
    read = log["events"][names.index("listings read")]
    assert read["thread"] != "MainThread"
    assert log["root"] == str(exp) and log["rows"] == ["H0C1", "H1C2", "H2C3"]
    assert log["modules"]["stackview.ui_remote"] and log["modules"]["numcodecs"] and not log["modules"]["zarr"]
    assert "zarr" not in log["imported_by"]


def test_after_the_first_paint_the_main_thread_imports_nothing_slow(tmp_path):
    """What the window does after its first paint imports nothing on the main thread, which
    then answers the user (the Files rows, a click): hashlib (OpenSSL's DLL: the gate's
    sharing), getpass (the user's name: Windows sets USERNAME) and the remote control's modules
    (QtNetwork, the pipe's: ~0.15 s) are imported on a thread from the first paint on."""
    exp = experiment(tmp_path)
    log = launch(tmp_path, exp)
    assert log["rows"] == ["H0C1", "H1C2", "H2C3"] and log["modules"]["stackview.ui_remote"]
    assert log["main_after_paint"] == [], log["main_after_paint"]
    assert log["imported_by"]["stackview.ui_remote"] != "MainThread"


@pytest.mark.parametrize("kind", ["zarr", "dax"])
def test_a_movie_given_opens_without_zarr(tmp_path, kind):
    """A movie on the command line opens as before (its image, the Files dock showing it in the
    folder remembered), without zarr; numcodecs is imported on the preload thread for a zarr
    movie (its open needs it), after the first paint for a .dax."""
    exp = experiment(tmp_path)
    if kind == "zarr":
        path = write_hal_v2(str(exp / "H1C2" / "Conv_zscan_000.zarr"), movie(6))
    else:
        path = write_dax(str(exp / "H1C2" / "Conv_zscan_000"), movie(6))
    log = launch(tmp_path, exp.parent, path)                     # the project: the movie is below it
    names = log["names"]
    assert "image" in names and log["root"] == str(exp.parent)
    assert "zarr" not in log["imported_by"] and not log["modules"]["zarr"]
    paint = log["events"][names.index("first paint")]
    assert paint["modules"]["numpy"] and not paint["modules"]["stackview.ui_remote"]
    assert log["imported_by"]["numcodecs"] == "stackview-preload"
    if kind == "dax":
        assert not paint["modules"]["numcodecs"]


def test_a_zarr_clicked_as_the_window_appears_finds_numcodecs_being_imported(tmp_path):
    """numcodecs (a zarr movie's codecs, ~0.5 s to import on the lab PC) is imported from the
    window's first paint on, on a thread of its own, right after the XML parser of HAL's
    settings (~37 ms: every open needs it), not after the Files rows, the gate's sharing and
    the remote control: a zarr movie clicked in the Files dock 0.2 s after the paint waits for
    the rest of that import at most, not for all of it."""
    exp = experiment(tmp_path)
    path = write_hal_v2(str(exp / "H1C2" / "Conv_zscan_000.zarr"), movie(6))
    log = launch(tmp_path, exp, click=path)
    at = {e["name"]: e["t"] for e in log["events"]}
    began, ended = log["import_times"]["numcodecs"]
    assert log["imported_by"]["numcodecs"] != "MainThread" and "zarr" not in log["imported_by"]
    xml = log["import_times"].get("xml.etree.ElementTree")
    after = xml[1] if xml is not None else at["first paint"]     # (the parser first, if not imported before)
    assert xml is None or xml[0] - at["first paint"] < 0.1, (xml, at)
    assert began - after < 0.1 and began < at["click"], (began - after, at)
    assert at["image"] > at["click"] and at["image"] - max(at["click"], ended) < 0.5, at
