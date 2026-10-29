"""Shared test helpers: fixture locations and an in-memory movie."""
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
# Small crops of real movies, kept with the tests (see test_real_data.py for their provenance).
DATA = os.path.join(HERE, "data")
# Optional full-size real movies (e.g. real_hal_6frames.dax / .zarr): tests that use them run
# only when this variable names their folder.
EXTERNAL = os.environ.get("STACKVIEW_REAL_FIXTURES")


def data(name):
    p = os.path.join(DATA, name)
    assert os.path.exists(p), f"test data missing: {p}"
    return p


def external(name):
    """Path of an optional external fixture; skips unless STACKVIEW_REAL_FIXTURES is set."""
    if not EXTERNAL:
        pytest.skip("set STACKVIEW_REAL_FIXTURES to run tests on the full-size real movies")
    p = os.path.join(EXTERNAL, name)
    assert os.path.exists(p), f"external fixture missing: {p}"
    return p


class FakeMovie:
    """In-memory movie for logic tests; counts frame reads. `bad` frames raise on read."""

    def __init__(self, frames, name="fake", bad=()):
        self.frames = list(frames)
        self.n_frames = len(self.frames)
        self.height, self.width = self.frames[0].shape
        self.dtype = self.frames[0].dtype
        self.name = name
        self.warnings = []
        self.reads = 0
        self.bad = set(bad)

    def frame(self, i):
        self.reads += 1
        if i in self.bad:
            raise RuntimeError("error during blosc decompression: -1")
        return self.frames[i]

    def close(self):
        pass

    def describe(self):
        return "fake"


def settle(win, timeout=10.0):
    """Process Qt events until the window has drawn its current position: no open waiting
    for its metadata, slider move, planes, open-time Auto planes of channels not drawn, B&C
    statistics, pixel guess of the layout or plane read again after a pause (an open-time
    Auto, see AUTO_RETRY_S) still waiting. False on timeout."""
    import time

    from PySide6.QtWidgets import QApplication

    def busy():
        return (win._opening is not None or win._pending or win._view_req is not None or win._guess is not None
                or win._stats_req is not None or win._auto_req is not None or win._retry_timer.isActive())
    end = time.monotonic() + timeout
    while busy() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.001)
    QApplication.processEvents()
    return not busy()


def wait_until(cond, timeout=10.0):
    """Process Qt events until cond() is true. Returns cond()."""
    import time

    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.001)
    return cond()
