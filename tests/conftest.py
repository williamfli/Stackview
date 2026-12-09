import os
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")  # before numpy: MKL crash in this env
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["STACKVIEW_DEFAULT_CHANNEL"] = ""   # images open with every channel drawn (test_channels tests the 750 default)
if os.path.isdir(r"C:\Windows\Fonts"):     # (offscreen Qt finds no fonts by itself: text measured as boxes)
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import make_data  # noqa: E402


@pytest.fixture(scope="session")
def gen(tmp_path_factory):
    """Synthetic fixtures (HAL layouts) written fresh for this test session."""
    return make_data.make_all(str(tmp_path_factory.mktemp("fixtures")))


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    """Every test gets its own empty settings directory."""
    d = tmp_path / "config"
    monkeypatch.setenv("STACKVIEW_CONFIG_DIR", str(d))
    return d


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def pytest_configure(config):
    config.addinivalue_line("markers", "async_view: the test drives the background loader itself "
                                       "(no waiting after each open or position change)")
    config.addinivalue_line("markers", "async_open: open_path waits for a movie's metadata no longer "
                                       "than in the app (OPEN_WAIT_S), so a slow open goes on in the background")


@pytest.fixture(autouse=True)
def gate_of_this_test(monkeypatch):
    """Reads of windows an earlier test left open must not hold back this test's listings
    nobody waits for (jobs.gate: a closed window's loader leaves it by itself), nor the calm
    after a window opens or the user does something (ui_main.START_QUIET_S, jobs.USER_QUIET_S,
    jobs.REMOTE_QUIET_S; for an experiment's listings jobs.LIST_QUIET_S, LIST_AFTER_USER_S and
    the times measured from the listings of earlier tests: 0, unless a test sets them; the
    prefetch's slice: jobs.PREFETCH_SLICE_S)."""
    from stackview import jobs, ui_main
    from stackview.loader import FrameLoader
    for source in list(jobs.gate._sources):
        if isinstance(source, FrameLoader):
            jobs.gate.discard(source)
    monkeypatch.setattr(jobs.gate, "_calm_until", 0.0)
    monkeypatch.setattr(jobs.gate, "_load_calm", 0.0)
    monkeypatch.setattr(jobs.gate, "_start_calm", False)
    monkeypatch.setattr(jobs.gate, "_start_until", 0.0, raising=False)
    monkeypatch.setattr(jobs.gate, "_took", {})
    monkeypatch.setattr(jobs.gate, "_elsewhere", {})
    monkeypatch.setattr(jobs.gate, "_ended", {})
    monkeypatch.setattr(ui_main, "START_QUIET_S", 0.0)
    monkeypatch.setattr(jobs, "USER_QUIET_S", 0.0)
    monkeypatch.setattr(jobs, "REMOTE_QUIET_S", 0.0)
    monkeypatch.setattr(jobs, "LIST_QUIET_S", 0.0)
    monkeypatch.setattr(jobs, "LIST_AFTER_USER_S", 0.0)
    monkeypatch.setattr(jobs, "LIST_AFTER_MEDIANS", 0.0)
    monkeypatch.setattr(jobs, "SLICE_MEDIANS", 0.0)


@pytest.fixture(autouse=True)
def opens_complete(request, monkeypatch):
    """A movie's metadata are read on a thread, which open_path waits for up to OPEN_WAIT_S
    (a local disk is quicker): the movie is open when open_path returns. A busy machine must
    not make a test's open go on in the background, unless the test is marked async_open."""
    if request.node.get_closest_marker("async_open"):
        return
    from stackview import ui_main
    monkeypatch.setattr(ui_main, "OPEN_WAIT_S", 60.0)


@pytest.fixture(autouse=True)
def synchronous_view(request, monkeypatch):
    """GUI tests expect a movie or position to be drawn when the call that opened or changed
    it returns: wait for the background loader (and a pixel guess of the layout) after every
    open_path and show_current, unless the test is marked async_view (or async_open)."""
    if request.node.get_closest_marker("async_view") or request.node.get_closest_marker("async_open"):
        return
    from helpers import settle
    from stackview import ui_main

    show, open_ = ui_main.MainWindow.show_current, ui_main.MainWindow.open_path

    def show_and_wait(self):
        show(self)
        settle(self)

    def open_and_wait(self, *a, **k):
        ok = open_(self, *a, **k)
        settle(self)
        return ok

    monkeypatch.setattr(ui_main.MainWindow, "show_current", show_and_wait)
    monkeypatch.setattr(ui_main.MainWindow, "open_path", open_and_wait)
