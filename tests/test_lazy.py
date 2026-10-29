"""Opening and browsing a big movie must touch only the frames that are shown."""
import ctypes
import os
import sys
import time

import numpy as np
import pytest

from make_data import write_inf
from stackview.document import AUTO_SEARCH, Document
from stackview.io_dax import DaxMovie

W = H = 1024
N = 400
FRAME_BYTES = W * H * 2


def working_set():
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize


@pytest.fixture(scope="module")
def big_dax(tmp_path_factory):
    """800 MB 1024x1024x400 little-endian .dax; extended with truncate (no data written),
    except the first two frames which hold a pattern."""
    d = tmp_path_factory.mktemp("big")
    path = str(d / "big.dax")
    with open(path, "wb") as f:
        for t in range(2):
            f.write(np.full((H, W), 1000 + t, "<u2").tobytes())
        f.truncate(N * FRAME_BYTES)
    write_inf(str(d / "big.inf"), w=W, h=H, n=N)
    yield path
    try:
        os.remove(path)  # pytest keeps recent tmp dirs; don't leave 800 MB behind
    except OSError:
        pass


class CountingDax(DaxMovie):
    def __init__(self, path):
        super().__init__(path)
        self.reads = []
        self.threads = set()

    def read_frame(self, i):
        import threading
        self.reads.append(i)
        self.threads.add(threading.current_thread().name)
        return super().read_frame(i)


def test_open_and_browse_reads_only_shown_frames(big_dax):
    before = working_set()
    t0 = time.perf_counter()
    m = CountingDax(big_dax)
    doc = Document(m)
    assert time.perf_counter() - t0 < 2.0
    assert m.n_frames == N and m.reads == [0]
    doc.to_hyperstack(2, 10, 20, "xyczt(default)", "Composite")
    doc.set_position(z=5, t=19)
    planes, _ = doc.render()
    assert sorted(m.reads[1:]) == sorted({doc.file_frame(c=0), doc.file_frame(c=1)})
    assert m.frame(1)[0, 0] == 1001 and not m.frame(N - 1).any()
    after = working_set()
    if before is not None:
        assert after - before < 120 * 2**20, f"working set grew by {(after - before) / 2**20:.0f} MB"
    m.close()


def test_gui_open_and_convert_is_lazy(qapp, big_dax, monkeypatch):
    """v2: nothing is read on the UI thread; the plane shown is read first, then the frames
    for the pixel guess of the layout (no HAL settings here) and a prefetch of the nearest
    frames that stays within the frame cache's budget."""
    from helpers import wait_until
    from stackview import ui_main
    from stackview.frame_cache import FrameCache
    from stackview.layout import sample_frames
    from stackview.presets import Settings

    opened = []

    def counting_open(path, array_path=None, choose=None):
        opened.append(CountingDax(path))
        return opened[-1]

    monkeypatch.setattr(ui_main, "open_movie", counting_open)
    budget = 20 * 2**20                               # 10 frames
    win = ui_main.MainWindow(Settings(), cache=FrameCache(budget=budget))
    win.show_error = lambda *a: pytest.fail(f"unexpected error {a}")
    t0 = time.perf_counter()
    assert win.open_path(big_dax)
    m = opened[0]
    assert m.reads[0] == N // 2                       # the middle plane, shown first
    assert win.convert(1, 20, 20, 0, "Grayscale")
    win.dims.sliders["t"].setValue(7)
    win.flush()
    win.contrast.auto()
    assert wait_until(lambda: not win.loader.busy())
    assert time.perf_counter() - t0 < 10
    limit = int(ui_main.PREFETCH_SHARE * budget // FRAME_BYTES)
    shown = {N // 2, 0, 7 * 20}                       # at open, after convert, at t=8
    near = {f + k for f in shown for k in range(-limit, limit + 1)}
    assert set(m.reads) <= set(sample_frames(N)) | near, m.reads
    # the middle plane is blank (zeros): the open-time Auto looks at the planes next to it
    # (within the guess's sample frames, which the small cache may have dropped meanwhile)
    search = 2 * AUTO_SEARCH
    assert len(m.reads) <= len(sample_frames(N)) + 3 * (limit + 1) + search, m.reads
    assert m.threads <= {f"frame-loader-{i}" for i in range(4)}     # never the UI thread
    assert win.cache.nbytes <= budget
    win.close()
