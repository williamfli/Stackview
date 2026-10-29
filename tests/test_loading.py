"""Background loading: the frame cache, the loader, the direct zarr chunk reads, and a
simulated network share (SlowMovie) to check the UI never waits on pixel I/O."""
import json
import os
import shutil
import sys
import time

import numpy as np
import pytest
import zarr
from numcodecs import Blosc

from helpers import FakeMovie, settle, wait_until
from make_data import expected, movie
from slow_movie import SlowMovie
from stackview.frame_cache import FrameCache, default_budget, movie_key, physical_memory
from stackview.io_zarr import ZarrError, ZarrMovie
from stackview.loader import OPEN, FrameLoader


def frames(n, h=32, w=32):
    return [np.full((h, w), i, np.uint16) for i in range(n)]


def poll(cond, pump, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        pump()
        time.sleep(0.002)
    return cond()


# ---- cache ------------------------------------------------------------------------------------
def test_budget_from_physical_memory():
    ram = physical_memory()
    assert ram is None or ram > 2**30
    b = default_budget()
    assert b == (4 * 2**30 if not ram else min(ram // 4, 8 * 2**30))


def test_cache_drops_least_recently_used_beyond_budget():
    c = FrameCache(budget=3 * 32 * 32 * 2)
    a = frames(4)
    for i in range(3):
        c.put(("m", i), a[i])
    assert c.get(("m", 0))[0] is a[0]          # 0 is now the most recent
    c.put(("m", 3), a[3])
    assert c.get(("m", 1)) is None and c.get(("m", 0)) is not None and len(c) == 3
    assert not a[0].flags.writeable            # shared: nobody may change it
    c.put(("big", 0), np.zeros((64, 64), np.uint16))   # larger than the budget: not kept
    assert c.get(("big", 0)) is None and c.nbytes <= c.budget


def test_cache_counts_statistics_in_the_budget():
    from stackview.contrast import plane_stats
    p = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32) * 60    # values up to 61380
    s = plane_stats(p)
    c = FrameCache(budget=10**9)
    c.put(("m", 0), p, s)
    assert c.nbytes == p.nbytes + s.counts.nbytes + s.histogram.nbytes > 200_000
    assert s.counts.dtype == np.int32                       # half the bytes of int64 counts


def test_movie_keys():
    a, b = FakeMovie(frames(2)), FakeMovie(frames(2))
    assert movie_key(a) == movie_key(a) != movie_key(b)


def test_reader_cache_keys_name_the_file_and_its_version(gen, tmp_path):
    from stackview.io_open import open_movie
    assert movie_key(open_movie(gen["hal_v2"])) == movie_key(open_movie(gen["hal_v2"]))
    assert movie_key(open_movie(gen["le"])) == movie_key(open_movie(gen["le"]))
    path = str(shutil.copy(gen["le"], tmp_path / "live.dax"))
    shutil.copy(gen["le"][:-4] + ".inf", tmp_path / "live.inf")
    before = movie_key(open_movie(path))
    with open(path, "r+b") as f:               # HAL records to the same name again
        f.write(b"\x01\x02")
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert movie_key(open_movie(path)) != before


def test_a_dax_rewritten_while_shown_is_shown_but_not_cached(gen, tmp_path):
    from stackview.io_dax import DaxMovie
    path = str(shutil.copy(gen["le"], tmp_path / "live.dax"))
    shutil.copy(gen["le"][:-4] + ".inf", tmp_path / "live.inf")
    m = DaxMovie(path)
    assert m.read_frame(1)[1] is True
    with open(path, "wb") as f:
        f.write(movie(10)[::-1].astype("<u2").tobytes())
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 10**9))
    a, cacheable = m.read_frame(0)
    assert np.array_equal(a, expected(9)) and cacheable is False


@pytest.mark.skipif(sys.platform != "win32", reason="POSIX never refuses the rename of an open file")
def test_a_file_being_read_can_be_renamed_and_deleted(tmp_path):
    from stackview.io_dax import open_shared
    p = tmp_path / "a.dax"
    p.write_bytes(b"0123456789")
    with open_shared(str(p)) as f:
        assert f.read(4) == b"0123"
        os.rename(p, tmp_path / "b.dax")
        assert f.read() == b"456789"
        os.remove(tmp_path / "b.dax")
    assert os.listdir(tmp_path) == []
    with pytest.raises(FileNotFoundError, match="a.dax"):
        open_shared(str(p))


def test_another_program_can_rename_a_movie_while_its_frame_is_read(tmp_path, gen, monkeypatch):
    """The prefetch reads frame after frame for seconds on a share: other programs must be
    able to rename (or delete) the .dax and the zarr chunk files meanwhile."""
    from stackview import io_dax, io_zarr
    dax = str(shutil.copy(gen["le"], tmp_path / "m.dax"))
    shutil.copy(gen["le"][:-4] + ".inf", tmp_path / "m.inf")
    store = shutil.copytree(gen["hal_v2"], str(tmp_path / "s.zarr"))
    real, moved = io_dax.open_shared, []

    def open_then_rename(path):
        f = real(path)
        os.rename(path, path + ".moved")         # while the file is open for the read
        os.rename(path + ".moved", path)
        moved.append(os.path.basename(path))
        return f
    monkeypatch.setattr(io_dax, "open_shared", open_then_rename)
    monkeypatch.setattr(io_zarr, "open_shared", open_then_rename)
    assert np.array_equal(io_dax.DaxMovie(dax).read_frame(3)[0], expected(3))
    assert np.array_equal(io_zarr.ZarrMovie(store).frame(2), expected(2))
    assert moved == ["m.dax", "2.0.0"]


# ---- loader -----------------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.done = []

    def __call__(self, req):
        self.done.append(req)


def make_loader(budget=2**30, workers=4, analyse=None):
    cache = FrameCache(budget)
    loader = FrameLoader(cache, workers, analyse=analyse)
    return cache, loader


def test_request_reads_in_parallel_and_delivers_on_deliver():
    m = SlowMovie(FakeMovie(frames(8)), latency=0.1, max_concurrent=8)
    cache, loader = make_loader()
    rec = Recorder()
    t0 = time.perf_counter()
    req = loader.request(m, [0, 1, 2, 3], rec)
    assert rec.done == []                      # never delivered inside request()
    assert poll(lambda: rec.done, loader.deliver)
    assert rec.done == [req] and sorted(req.results) == [0, 1, 2, 3] and not req.errors
    assert time.perf_counter() - t0 < 0.3 and m.peak == 4      # 4 reads at once, not one by one
    assert all(int(req.results[i][0, 0]) == i for i in range(4))
    cached = loader.request(m, [1, 2], rec)    # all in the cache: delivered by the next deliver()
    assert rec.done == [req]
    loader.deliver()
    assert rec.done == [req, cached] and len(m.log) == 4
    loader.shutdown()


def test_at_most_four_workers():
    m = SlowMovie(FakeMovie(frames(16)), latency=0.05, max_concurrent=16)
    cache, loader = make_loader(workers=8)
    rec = Recorder()
    loader.request(m, range(16), rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert m.peak == 4 and len(m.threads) <= 4
    loader.shutdown()


def test_requests_go_before_prefetch_and_cancel_drops_unstarted_reads():
    m = SlowMovie(FakeMovie(frames(40)), latency=0.05, max_concurrent=4)
    cache, loader = make_loader(workers=2)
    loader.prefetch(m, list(range(40)))
    time.sleep(0.02)
    rec = Recorder()
    old = loader.request(m, [30, 31, 32], rec)
    loader.cancel(old)
    new = loader.request(m, [35], rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert rec.done == [new]
    started = [f for f, _, _ in sorted(m.log, key=lambda x: x[1])]
    assert started.index(35) < 8               # before the prefetch (at ~0..3) reached it
    assert poll(lambda: not loader.busy(), loader.deliver)
    assert sorted(f for f, _, _ in m.log) == list(range(40))    # each frame read once
    loader.shutdown()


def test_view_requests_go_before_open_time_requests():
    m = SlowMovie(FakeMovie(frames(30)), latency=0.03, max_concurrent=4)
    cache, loader = make_loader(workers=1)
    rec = Recorder()
    loader.request(m, range(10, 30), rec, OPEN)
    time.sleep(0.01)
    view = loader.request(m, [3], rec)
    assert poll(lambda: len(rec.done) == 2, loader.deliver)
    assert rec.done[0] is view
    started = [f for f, _, _ in sorted(m.log, key=lambda x: x[1])]
    assert started.index(3) <= 1
    loader.shutdown()


def test_a_frame_being_read_is_not_read_twice():
    m = SlowMovie(FakeMovie(frames(4)), latency=0.1)
    cache, loader = make_loader()
    rec = Recorder()
    loader.prefetch(m, [2])
    time.sleep(0.02)
    loader.request(m, [2], rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert [f for f, _, _ in m.log] == [2]
    loader.shutdown()


def test_read_errors_reach_the_request_and_are_not_cached():
    m = FakeMovie(frames(4), bad={1})
    cache, loader = make_loader()
    rec = Recorder()
    req = loader.request(m, [0, 1], rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert 0 in req.results and "blosc" in str(req.errors[1])
    assert cache.get((movie_key(m), 1)) is None and cache.get((movie_key(m), 0)) is not None
    loader.shutdown()


def test_a_failed_analysis_still_delivers_the_plane():
    def bad_stats(a):
        raise MemoryError("no room")
    m = FakeMovie(frames(2))
    cache, loader = make_loader(analyse=bad_stats)
    rec = Recorder()
    req = loader.request(m, [1], rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert int(req.results[1][0, 0]) == 1 and req.stats[1] is None and not req.errors
    loader.shutdown()


def test_prefetch_respects_the_movies_read_concurrency():
    base = FakeMovie(frames(12))
    base.read_concurrency = 2                     # like a .dax: one stream is all a share gives
    m = SlowMovie(base, latency=0.03, max_concurrent=8)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(12)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    assert m.peak == 1                            # prefetch leaves one read for the view
    loader.shutdown()


def test_dax_prefetch_reads_the_next_frame_while_the_last_is_analysed():
    """One stream (a .dax on a share): the next read starts when the last one ends, not
    after statistics are computed (prefetched frames get none at all)."""
    def slow_stats(a):
        time.sleep(0.03)
    base = FakeMovie(frames(12))
    base.read_concurrency = 2
    m = SlowMovie(base, latency=0.03, max_concurrent=8)
    cache, loader = make_loader(analyse=slow_stats)
    loader.prefetch(m, list(range(12)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    log = sorted(m.log, key=lambda r: r[1])
    gaps = [b[1] - a[2] for a, b in zip(log, log[1:])]
    assert len(log) == 12 and m.peak == 1 and np.median(gaps) < 0.015, gaps
    loader.shutdown()


def test_prefetch_skips_unreadable_frames_and_goes_on():
    m = SlowMovie(FakeMovie(frames(30), bad={5, 12}), latency=0.005, max_concurrent=4)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(30)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    key = movie_key(m)
    assert [f for f in range(30) if (key, f) not in cache] == [5, 12]
    n = len(m.log)
    loader.prefetch(m, list(range(29, -1, -1)))  # replanned (the slider moved): not tried again
    assert poll(lambda: not loader.busy(), loader.deliver) and len(m.log) == n
    rec = Recorder()
    req = loader.request(m, [5], rec)             # the view still reads them
    assert poll(lambda: rec.done, loader.deliver) and 5 in req.errors and len(m.log) == n + 1
    loader.shutdown()


def test_a_network_blip_does_not_stop_the_prefetch():
    base = FakeMovie(frames(30))
    blips, read = {7}, base.frame

    def frame(i):
        if i in blips:
            blips.discard(i)
            raise OSError(64, "The specified network name is no longer available")
        return read(i)
    base.frame = frame
    m = SlowMovie(base, latency=0.005, max_concurrent=4)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(30)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    key = movie_key(m)
    assert [f for f in range(30) if (key, f) not in cache] == [7]
    rec = Recorder()
    req = loader.request(m, [7], rec)
    assert poll(lambda: rec.done, loader.deliver) and not req.errors and (key, 7) in cache
    loader.shutdown()


@pytest.mark.parametrize("error", [FileNotFoundError(2, "No such file or directory"),
                                   RuntimeError("error during blosc decompression: -1")])
def test_prefetch_stops_when_the_movie_is_gone_or_every_read_fails(error):
    base = FakeMovie(frames(60))

    def frame(i):
        raise error
    base.frame = frame
    m = SlowMovie(base, latency=0.005, max_concurrent=4)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(60)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    limit = 3 if isinstance(error, FileNotFoundError) else 3 + 4   # reads running + failures in a row
    assert len(m.log) <= limit, len(m.log)
    loader.shutdown()


def test_prefetch_none_stops_at_once():
    m = SlowMovie(FakeMovie(frames(60)), latency=0.02, max_concurrent=4)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(60)))
    time.sleep(0.05)
    loader.prefetch(None)
    stopped = time.perf_counter()
    assert poll(lambda: not loader.busy(), loader.deliver)
    assert all(start < stopped for _, start, _ in m.log) and len(m.log) < 30
    loader.shutdown()


def test_statistics_are_computed_on_the_loader_threads():
    from stackview.contrast import plane_stats
    m = FakeMovie([np.arange(1024, dtype=np.uint16).reshape(32, 32) + i for i in range(3)])
    cache, loader = make_loader(analyse=plane_stats)
    rec = Recorder()
    req = loader.request(m, [0, 2], rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert req.stats[2].min == 2 and req.stats[2].max == 1025
    assert cache.get((movie_key(m), 0))[1].pixel_count == 1024
    loader.shutdown()


def test_shutdown_does_not_wait_for_a_stuck_read():
    m = SlowMovie(FakeMovie(frames(4)), latency=5.0)
    cache, loader = make_loader()
    loader.request(m, [0], Recorder())
    time.sleep(0.05)
    t0 = time.perf_counter()
    loader.shutdown()
    assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize("error", [(FileNotFoundError, 53, "The network path was not found"),
                                   (OSError, 64, "The specified network name is no longer available")])
def test_the_prefetch_carries_on_by_itself_after_a_network_outage(error):
    """Every read fails for 0.3 s (the share is briefly unreachable): the prefetch pauses,
    then tries again by itself, frames that failed meanwhile included, with no new plan."""
    base = FakeMovie(frames(60))
    outage, failures, read = [0.0, 0.0], [], base.frame

    def frame(i):
        if outage[0] <= time.perf_counter() < outage[1]:
            failures.append(i)
            raise error[0](error[1], error[2])
        return read(i)
    base.frame = frame
    m = SlowMovie(base, latency=0.01, max_concurrent=4)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(60)))
    assert poll(lambda: len(cache) >= 10, loader.deliver)
    outage[:] = [time.perf_counter(), time.perf_counter() + 0.3]
    key = movie_key(m)
    assert poll(lambda: all((key, f) in cache for f in range(60)), loader.deliver, timeout=10)
    assert failures and len(failures) <= 3 + 2 * 4     # paused, not hammering the share
    assert poll(lambda: not loader.busy(), loader.deliver)
    loader.shutdown()


def test_a_view_read_after_a_long_outage_resumes_the_prefetch_at_once():
    """The prefetch paused again and again during an outage (the next pause would last
    seconds): once a read made during the pause succeeds (the view's, after the user stepped
    z), the share is back and the prefetch carries on at once, not when the pause ends."""
    base = FakeMovie(frames(60))
    down, read = [False], base.frame

    def frame(i):
        if down[0]:
            raise OSError(64, "The specified network name is no longer available")
        return read(i)
    base.frame = frame
    m = SlowMovie(base, latency=0.01, max_concurrent=4)
    cache, loader = make_loader()
    loader.prefetch(m, list(range(60)))
    assert poll(lambda: len(cache) >= 10, loader.deliver)
    down[0] = True
    assert poll(lambda: loader._backoff >= 2.0, loader.deliver, timeout=5)   # the 2nd pause: 2 s
    down[0] = False
    with loader._cond:
        pause_ends = loader._paused_until
    key = movie_key(m)
    rec = Recorder()
    f = next(f for f in range(60) if (key, f) not in cache)
    loader.request(m, [f], rec)
    assert poll(lambda: all((key, f) in cache for f in range(60)), loader.deliver, timeout=10)
    assert time.monotonic() < pause_ends - 1.0
    loader.shutdown()


def test_prefetched_frames_get_no_statistics_but_requested_ones_do():
    """Statistics hold the GIL: computing them for every prefetched frame halves the
    prefetch rate. Only frames a request asks for get them."""
    from stackview.contrast import plane_stats
    calls = []

    def stats(a):
        calls.append(int(a[0, 0]))
        return plane_stats(a)
    m = SlowMovie(FakeMovie(frames(30)), latency=0.01)
    cache, loader = make_loader(analyse=stats)
    loader.prefetch(m, list(range(25)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    key = movie_key(m)
    assert calls == [] and all(cache.get((key, f))[1] is None for f in range(25))
    rec = Recorder()
    req = loader.request(m, [27], rec)
    assert poll(lambda: rec.done, loader.deliver)
    assert calls == [27] and req.stats[27].min == 27 and cache.get((key, 27))[1] is req.stats[27]
    p = cache.get((key, 3))[0]
    cache.add_stats((key, 3), p, plane_stats(p))           # computed later, where the plane is shown
    assert cache.get((key, 3))[1].max == 3
    loader.shutdown()


def around(c, n):
    """Frames 0..n-1 nearest c first (c, c + 1, c - 1, ...)."""
    return sorted(range(n), key=lambda f: (abs(f - c), f < c))


def test_the_prefetch_keeps_the_frames_nearest_the_view_when_the_movie_does_not_fit():
    m = FakeMovie(frames(200, 8, 8))                       # 128 bytes a frame
    cache, loader = make_loader(budget=40 * 128)           # 40 frames
    key = movie_key(m)

    def held():
        return {f for f in range(200) if (key, f) in cache}
    loader.prefetch(m, around(100, 200))
    assert poll(lambda: not loader.busy(), loader.deliver)
    assert held() == set(around(100, 200)[:40]) and 40 <= loader.reads <= 43   # (3 reads at once)
    for c in (101, 102, 110, 125, 124):                    # the view moves on, and back
        loader.prefetch(m, around(c, 200))
        assert poll(lambda: not loader.busy(), loader.deliver)
        assert held() == set(around(c, 200)[:40]), c       # never a farther frame for a nearer one
    reads = loader.reads
    loader.prefetch(m, around(124, 200))                   # nothing left to do: nothing read again
    assert poll(lambda: not loader.busy(), loader.deliver) and loader.reads == reads
    loader.shutdown()


def test_a_plan_over_a_long_cached_movie_costs_the_ui_nothing():
    """The UI hands over a function (made on a loader thread) and cached frames leave the
    plan in one numpy step: no walk over 50000 cached frames on every step."""
    n = 50_000
    m = FakeMovie([np.zeros((2, 2), np.uint16)] * n)
    cache, loader = make_loader()
    key = movie_key(m)
    for f in range(n):
        cache.put((key, f), np.zeros((2, 2), np.uint16))
    from stackview.document import Document
    d = Document(m, reader=None)
    times = []
    for z in range(0, n, n // 20):
        d.set_position(z=z)
        t0 = time.perf_counter()
        loader.prefetch(m, d.prefetch_plan())
        times.append(time.perf_counter() - t0)
        assert poll(lambda: not loader.busy(), loader.deliver)
        assert loader._plan is not None and loader._plan[2].size == 0
    assert max(times) < 0.005, times
    assert loader.reads == 0
    loader.shutdown()


def test_prefetch_order_is_nearest_first_and_costs_o_limit():
    from stackview.document import Document
    d = Document(FakeMovie(frames(3 * 10 * 4, 2, 2)), reader=None)
    d.to_hyperstack(3, 10, 4, mode="Composite")
    d.set_position(1, 6, 2)
    order = d.prefetch_plan()().tolist()
    assert sorted(order) == list(range(120)) and d.prefetch_plan(7)().tolist() == order[:7]
    pos = {int(d.frame_map[k]): (k % 3, (k // 3) % 10, k // 30) for k in range(120)}
    assert [pos[f] for f in order[:9]] == [(c, z, 2) for z in (6, 7, 5) for c in range(3)]
    dist = [(abs(pos[f][2] - 2), abs(pos[f][1] - 6) if pos[f][2] == 2 else 0) for f in order]
    assert dist[:30] == sorted(dist[:30]) and [t for t, _ in dist] == sorted(t for t, _ in dist)

    class Huge:                                            # a 2-million-frame movie
        n_frames, dtype, name, width, height = 2_000_000, np.dtype(np.uint16), "huge", 1, 1
    big = Document(Huge(), reader=None)
    big.set_position(z=1_000_000)
    t0 = time.perf_counter()
    assert big.prefetch_plan(100)().tolist()[:3] == [1_000_000, 1_000_001, 999_999]
    assert time.perf_counter() - t0 < 0.01


# ---- zarr direct chunk reads ---------------------------------------------------------------
def write_variant(root, data, sep=".", dtype="<u2", compressor="blosc", missing=()):
    os.makedirs(os.path.join(root, "data"))
    with open(os.path.join(root, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f)
    n, h, w = data.shape
    comp = {"blocksize": 0, "clevel": 8, "cname": "lz4", "id": "blosc", "shuffle": 2} if compressor else None
    meta = {"chunks": [1, h, w], "compressor": comp, "dtype": dtype, "fill_value": 7, "filters": None,
            "order": "C", "shape": [n, h, w], "zarr_format": 2, "dimension_separator": sep}
    with open(os.path.join(root, "data", ".zarray"), "w") as f:
        json.dump(meta, f)
    codec = Blosc("lz4", 8, Blosc.BITSHUFFLE)
    for t in range(n):
        if t in missing:
            continue
        raw = np.ascontiguousarray(data[t], dtype=dtype).tobytes()
        path = os.path.join(root, "data", *f"{t}{sep}0{sep}0".split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(codec.encode(raw) if compressor else raw)
    return root


@pytest.mark.parametrize("sep,dtype,compressor", [(".", "<u2", True), ("/", "<u2", True),
                                                  (".", ">u2", True), (".", "<u2", False)])
def test_direct_reads_match_zarr(tmp_path, sep, dtype, compressor):
    data = movie(6)
    root = write_variant(str(tmp_path / "v.zarr"), data, sep, dtype, compressor, missing={4})
    m = ZarrMovie(root)
    assert m._direct is not None
    z = zarr.open(root, mode="r")["data"]
    for t in range(6):
        a, cacheable = m.read_frame(t)
        assert a.dtype == np.uint16 and a.dtype.isnative
        assert np.array_equal(a, np.asarray(z[t])) and cacheable == (t != 4)
    assert (m.read_frame(4)[0] == 7).all()         # a missing chunk reads as fill_value


def test_hal_stores_take_the_direct_path(gen):
    from stackview.io_open import open_movie
    m = open_movie(gen["hal_v2"])
    assert m._direct is not None and np.array_equal(m.frame(7), expected(7))
    calls = []
    m.array = type("NoZarr", (), {"__getitem__": lambda self, k: calls.append(k)})()
    m.frame(3)
    assert calls == []                             # zarr-python is not used for the pixels


def test_direct_read_of_a_damaged_chunk_raises(tmp_path):
    from make_data import damage_chunk, write_hal_v2
    root = write_hal_v2(str(tmp_path / "crash.zarr"), movie(4))
    damage_chunk(root, 2)
    m = ZarrMovie(root)
    with pytest.raises(Exception):
        m.read_frame(2)
    assert np.array_equal(m.frame(3), expected(3))


def test_a_chunk_cut_short_is_not_decoded(tmp_path):
    """Blosc decodes as many bytes as a chunk's header says, so a chunk cut short (an
    interrupted copy) would be read past its end, which can crash the app (it did in a test
    run): the size in the header is checked first."""
    from make_data import damage_chunk, write_hal_v2
    root = write_hal_v2(str(tmp_path / "cut.zarr"), movie(4))
    damage_chunk(root, 2)
    m = ZarrMovie(root)
    folder, sep, codec, disk = m._direct
    decoded = []

    class Spy:
        codec_id = codec.codec_id

        def decode(self, buf, out=None):
            decoded.append(len(buf))
            return codec.decode(buf, out=out)
    m._direct = (folder, sep, Spy(), disk)
    with pytest.raises(ZarrError, match="chunk 2 is incomplete"):
        m.read_frame(2)
    assert decoded == [] and np.array_equal(m.frame(3), expected(3)) and len(decoded) == 1


def test_direct_read_of_a_vanished_store(tmp_path, gen):
    root = shutil.copytree(gen["hal_v2"], str(tmp_path / "gone.zarr"))
    m = ZarrMovie(root)
    shutil.rmtree(root)
    with pytest.raises(ZarrError, match="no longer reachable"):
        m.read_frame(3)


def test_other_layouts_still_go_through_zarr(gen):
    for key in ("hal_v3", "root_v3"):
        m = ZarrMovie(gen[key])
        assert m._direct is None and np.array_equal(m.frame(3), expected(3))


def test_zarr_reads_are_thread_safe(gen, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from make_data import H, W, write_v3
    multi = write_v3(str(tmp_path / "c4.zarr"), {"data": movie(12)}, chunks=(4, H, W))
    for path in (gen["hal_v2"], gen["hal_v3"], multi):
        m = ZarrMovie(path)
        n = m.n_frames
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(m.frame, [t % n for t in range(80)]))
            m.close()                              # closing while others read is safe
            more = list(ex.map(m.frame, [t % n for t in range(16)]))
        assert all(np.array_equal(g, expected(t % n)) for t, g in enumerate(got))
        assert all(np.array_equal(g, expected(t % n)) for t, g in enumerate(more))


# ---- the window -------------------------------------------------------------------------------
def big_movie(nz, c=3, h=512, w=512):
    rng = np.random.default_rng(0)
    return FakeMovie([rng.poisson(300 + 400 * (i % c), (h, w)).astype(np.uint16) for i in range(c * nz)])


@pytest.fixture
def slow_win(qapp, monkeypatch):
    from stackview import ui_main
    from stackview.presets import Settings

    opened = []

    def open_slow(path, array_path=None, choose=None):
        opened.append(SlowMovie(open_slow.next_movie, **open_slow.params))
        return opened[-1]
    open_slow.params = dict(latency=0.27, max_concurrent=4)
    monkeypatch.setattr(ui_main, "open_movie", open_slow)
    w = ui_main.MainWindow(Settings())
    w.show_error = lambda *a: pytest.fail(str(a))
    w.resize(900, 700)
    w.show()
    w.open_slow, w.opened = open_slow, opened
    yield w
    w.close()


class Heartbeat:
    """Longest gap between 5 ms timer ticks: how long the event loop was blocked."""

    def __init__(self):
        from PySide6.QtCore import QTimer
        self.ticks = []
        self.timer = QTimer()
        self.timer.setInterval(5)
        self.timer.timeout.connect(lambda: self.ticks.append(time.perf_counter()))
        self.timer.start()

    def max_gap(self):
        return max(np.diff(self.ticks)) if len(self.ticks) > 1 else 0.0


def pump_for(seconds):
    from PySide6.QtWidgets import QApplication
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.001)


@pytest.mark.async_view
def test_open_returns_at_once_and_a_drag_never_blocks_the_ui(slow_win):
    win = slow_win
    win.open_slow.next_movie = big_movie(20)
    t0 = time.perf_counter()
    assert win.open_path("nas.dax")
    assert time.perf_counter() - t0 < 0.1                 # no pixel read on the UI thread
    assert win.convert(3, 20, 1, 0, "Composite")
    beat = Heartbeat()
    drawn = []
    orig = win.render

    def spy():
        orig()
        drawn.append((time.perf_counter(), win.doc.z))
    win.render = spy
    win.contrast.range_changed.disconnect()
    win.contrast.range_changed.connect(win.render)
    asked = []
    s = win.dims.sliders["z"]
    for z in list(range(20)) + list(range(18, 9, -1)):
        s.setValue(z)
        asked.append((time.perf_counter(), z))
        pump_for(0.8 if z == 6 else 0.03)       # a pause: that position is drawn meanwhile
    assert wait_until(lambda: win.shown is not None and win.shown[2] == 10 and win._view_req is None
                      and win._stats_req is None)
    print(f"\nMEASURED drag: max event-loop gap {beat.max_gap() * 1e3:.0f} ms, {len(drawn)} draws")
    assert len(drawn) >= 2
    assert beat.max_gap() < 0.1, f"event loop blocked {beat.max_gap() * 1e3:.0f} ms"
    for t, z in drawn:                                     # never a superseded position
        assert [a for a in asked if a[0] <= t][-1][1] == z
    assert win.doc.z == 10 and win.shown[1:4] == (win.doc.c, 10, 0)
    assert set(win.planes) == {0, 1, 2}
    assert all(win.planes[c] is win.doc.plane(c=c) for c in range(3))   # readout = shown planes
    assert win.contrast.stats is win.doc.plane_stats()                   # B&C = shown plane
    assert win.opened[0].threads and all(n.startswith("frame-loader") for n in win.opened[0].threads)


@pytest.mark.async_view
def test_a_position_still_loading_keeps_the_last_image(slow_win):
    win = slow_win
    win.open_slow.next_movie = big_movie(10, h=64, w=64)
    assert win.open_path("nas.dax") and win.convert(3, 10, 1, 0, "Composite")
    assert settle(win)
    before = win.canvas.image
    win.dims.sliders["z"].setValue(9)
    win.flush()
    assert win._view_req is not None and "loading..." in win.position_label.text()
    assert win.canvas.image is before and win.shown[2] == 0
    assert settle(win) and win.shown[2] == 9 and "loading" not in win.position_label.text()


@pytest.mark.async_view
def test_after_prefetch_a_z_step_is_quick_and_reopening_reads_nothing(slow_win):
    win = slow_win
    win.open_slow.params = dict(latency=0.05, max_concurrent=4)
    first = big_movie(4, h=2048, w=2048)
    win.open_slow.next_movie = first
    assert win.open_path("a.zarr") and win.convert(3, 4, 1, 0, "Composite")
    assert wait_until(lambda: not win.loader.busy() and win._guess is None)
    times = []
    for z in (1, 2, 3, 0, 1):
        t0 = time.perf_counter()
        win.dims.sliders["z"].setValue(z)
        win.flush()
        times.append(time.perf_counter() - t0)
        assert win.shown[2] == z and win._view_req is None
    print(f"\nMEASURED warm 2048x2048 composite z steps (ms): {[round(t * 1e3) for t in times]}")
    assert np.median(times) < 0.08, times
    slow_a = win.opened[0]
    win.open_slow.next_movie = big_movie(2, h=64, w=64)     # another movie, then back
    assert win.open_path("b.zarr") and settle(win)
    n = len(slow_a.log)
    win.open_slow.next_movie = first             # the same file again: a new reader, same cache key
    assert win.open_path("a.zarr") and win.convert(3, 4, 1, 0, "Composite")
    assert win._view_req is None and win.opened[-1].log == [] and len(slow_a.log) == n


_BIG = {}


def shared_big_movie():
    """One 2048x2048, 3 x 5 z movie for the tests below (made once: it takes a while)."""
    if not _BIG:
        _BIG["m"] = big_movie(5, h=2048, w=2048)
    return _BIG["m"]


def canvas_rgb(canvas):
    from PySide6.QtGui import QImage
    q = canvas.image.convertToFormat(QImage.Format_RGB888)
    b = np.frombuffer(q.constBits(), np.uint8, count=q.bytesPerLine() * q.height())
    return b.reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3].reshape(q.height(), q.width(), 3)


def assert_draws_what_is_shown(win):
    """The image holds the composite of the part of the frame the window shows (and a
    margin), every step-th pixel, as cut from the whole frame's composite."""
    c = win.canvas
    x0, y0, x1, y1 = c.area
    vx0, vy0, vx1, vy1 = c._visible()
    assert x0 <= vx0 and y0 <= vy0 and vx1 <= x1 and vy1 <= y1
    _, (_, whole) = win.doc.render(1)
    assert np.array_equal(canvas_rgb(c), whole[y0:y1:c.step, x0:x1:c.step])


@pytest.mark.async_view
@pytest.mark.parametrize("size,zoom", [((1200, 850), 1.0), ((1200, 850), 2.0), ((2560, 1400), None)],
                         ids=["1to1", "2to1", "large-window-fitted"])
def test_cached_z_steps_draw_only_what_the_window_shows(slow_win, size, zoom):
    from PySide6.QtCore import QPointF
    win = slow_win
    win.open_slow.params = dict(latency=0.0, max_concurrent=4)
    win.resize(*size)
    pump_for(0.05)
    win.open_slow.next_movie = shared_big_movie()
    assert win.open_path("a.zarr") and win.convert(3, 5, 1, 0, "Composite")
    assert wait_until(lambda: not win.loader.busy() and win._guess is None and win._view_req is None)
    c = win.canvas
    if zoom:
        c._zoom_about(QPointF(c.rect().center()), zoom / c.zoom)
    pump_for(0.05)
    assert c.step == 1 and c.zoom >= 0.5
    if zoom:
        x0, y0, x1, y1 = c.area
        assert (x1 - x0) * (y1 - y0) < 0.5 * 2048 * 2048        # not the whole frame
    assert_draws_what_is_shown(win)
    beat = Heartbeat()
    times, steps = [], []
    s = win.dims.sliders["z"]
    for z in (1, 2, 3, 4, 0, 1, 2):         # 30 ms apart, like a held arrow key
        t0 = time.perf_counter()
        s.setValue(z)
        win.flush()
        times.append(time.perf_counter() - t0)
        steps.append(c.step)
        assert win.shown[2] == z
        pump_for(0.03)
    gap = beat.max_gap()
    pump_for(0.3)
    print(f"\nMEASURED cached z steps at {size}, zoom {c.zoom:.2f} (ms): {[round(t * 1e3) for t in times]}, "
          f"steps {steps}, max event-loop gap {gap * 1e3:.0f} ms")
    assert np.median(times) < 0.08, times
    assert gap < 0.15
    if c.zoom < 1:                          # zoomed out: rapid steps drawn at the preview step
        assert steps[1:] == [2] * 6
    assert c.step == 1 and win.shown[2] == 2 and win.doc.z == 2     # exact once the steps pause
    assert_draws_what_is_shown(win)


@pytest.mark.async_view
def test_panning_draws_the_part_that_comes_into_view(slow_win):
    from PySide6.QtCore import QPointF
    win = slow_win
    win.open_slow.params = dict(latency=0.0, max_concurrent=4)
    win.resize(1200, 850)
    pump_for(0.05)
    win.open_slow.next_movie = shared_big_movie()
    assert win.open_path("a.zarr") and win.convert(3, 5, 1, 0, "Composite")
    assert wait_until(lambda: not win.loader.busy() and win._guess is None and win._view_req is None)
    c = win.canvas
    c._zoom_about(QPointF(0, 0), 2.0 / c.zoom)
    pump_for(0.05)
    before = c.area
    for _ in range(12):                     # drag the image to the left and up, in small moves
        c.offset += QPointF(-60, -40)
        c.fitting = False
        c._view_moved()
        pump_for(0.01)
        vx0, vy0, vx1, vy1 = c._visible()
        x0, y0, x1, y1 = c.area
        assert x0 <= vx0 and y0 <= vy0 and vx1 <= x1 and vy1 <= y1   # never shows what is not drawn
    assert c.area != before
    assert_draws_what_is_shown(win)


@pytest.mark.async_view
def test_opening_another_movie_stops_the_old_prefetch(slow_win):
    win = slow_win
    win.open_slow.next_movie = big_movie(30, h=64, w=64)
    assert win.open_path("a.dax")
    pump_for(0.3)
    old = win.opened[0]
    win.open_slow.next_movie = big_movie(2, h=64, w=64)
    assert win.open_path("b.dax")
    t_switch = time.perf_counter()
    assert wait_until(lambda: not win.loader.busy())
    assert all(start < t_switch for _, start, _ in old.log)  # nothing of a.dax started after
    assert len(old.log) < 90


@pytest.mark.async_view
def test_unreadable_frame_is_reported_once_loaded(slow_win):
    win = slow_win
    win.open_slow.params = dict(latency=0.01, max_concurrent=4)
    win.open_slow.next_movie = FakeMovie(frames(6, 48, 64), bad={4})
    assert win.open_path("x.zarr")
    assert settle(win)
    win.dims.sliders["frame"].setValue(4)
    win.flush()
    assert settle(win)
    assert "unreadable" in win.position_label.text() and win.planes == {}
    assert "could not be read" in win.canvas.message


@pytest.mark.async_view
def test_zero_limits_of_a_preset_apply_when_the_planes_arrive(slow_win):
    win = slow_win
    win.open_slow.params = dict(latency=0.1, max_concurrent=4)
    win.open_slow.next_movie = big_movie(30, h=64, w=64)
    assert win.open_path("x.dax")                 # frames 0-2 are far from the middle: not read yet
    assert win.convert(3, 30, 1, 0, "Composite", limits=[[0, 0], [10, 20], [0, 0]])
    assert win._view_req is not None and set(win.doc.pending_ranges) == {0, 2}
    assert settle(win)
    m = win.opened[0]
    assert win.doc.display_range(0) == (int(m.frames[0].min()), int(m.frames[0].max()))
    assert win.doc.display_range(1) == (10, 20)
    assert win.doc.display_range(2) == (int(m.frames[2].min()), int(m.frames[2].max()))
    assert win.doc.pending_ranges == {}


def test_a_slider_drag_is_previewed_at_half_resolution(qapp):
    from PySide6.QtCore import QPointF

    from stackview import ui_main
    from stackview.presets import Settings
    win = ui_main.MainWindow(Settings())
    win.resize(1500, 1300)
    win.show()
    big = FakeMovie(frames(3, 1024, 1024))
    ui_open = ui_main.open_movie
    ui_main.open_movie = lambda *a, **k: big
    try:
        assert win.open_path("big.dax")
    finally:
        ui_main.open_movie = ui_open
    assert 0.5 < win.canvas.zoom < 1 and win.canvas.step == 1
    s = win.dims.sliders["frame"]
    s.setSliderDown(True)
    s.setValue(0)
    win.flush()
    assert win.canvas.step == 2 and win.canvas.image.width() == 512   # every 2nd pixel
    s.setSliderDown(False)                                            # released: exact again
    assert win.canvas.step == 1 and win.canvas.image.width() == 1024
    win.canvas._zoom_about(QPointF(win.canvas.rect().center()), 0.3)  # zoomed out: step 3+
    assert settle(win) and wait_until(lambda: win.canvas.step >= 3)
    assert win.canvas.size_px.width() == 1024 and win.canvas.image_pos(win.canvas.offset) == (0, 0)
    win.close()


def test_frames_that_cannot_be_kept_are_not_read_again_at_every_step(monkeypatch):
    """A zarr whose later chunks are not written yet: they read as fill planes that must not
    be kept. Once the rest is cached, a moving view (a new plan at every step) reads nothing
    more; they are tried again after MISSING_RETRY, and the view reads them whenever asked."""
    from stackview import loader as L
    monkeypatch.setattr(L, "MISSING_RETRY", 1.0)

    class Partial(FakeMovie):
        def read_frame(self, i):
            return self.frame(i), i < 30
    m = Partial(frames(40))
    cache, loader = make_loader()
    loader.prefetch(m, list(range(40)))
    assert poll(lambda: not loader.busy(), loader.deliver)
    key = movie_key(m)
    assert [f for f in range(40) if (key, f) not in cache] == list(range(30, 40)) and m.reads == 40
    t0 = time.monotonic()
    for c in (5, 6, 7, 8, 7):
        loader.prefetch(m, around(c, 40))
        assert poll(lambda: not loader.busy(), loader.deliver)
    assert m.reads == 40 and time.monotonic() - t0 < 0.9
    rec = Recorder()
    req = loader.request(m, [35], rec)
    assert poll(lambda: rec.done, loader.deliver) and 35 in req.results and m.reads == 41
    time.sleep(1.1)
    loader.prefetch(m, around(9, 40))                       # after a while: tried again
    assert poll(lambda: not loader.busy(), loader.deliver) and m.reads == 51
    loader.shutdown()


def test_a_share_that_stops_answering_holds_up_only_its_own_movies():
    """Every read (and the change check) of movie A hangs: its share stopped answering while
    A was prefetched and viewed, so all 4 workers are stuck. Movie B, elsewhere, opens: it is
    read at once, still at most 4 reads at a time, and prefetched completely."""
    import threading
    gate = threading.Event()

    class Dead(FakeMovie):
        def read_frame(self, i):
            gate.wait(30)
            raise OSError(64, "The specified network name is no longer available")

        def check_changed(self):
            return self.read_frame(0)
    a = Dead(frames(40))
    b = SlowMovie(FakeMovie(frames(40)), latency=0.02, max_concurrent=8)
    cache, loader = make_loader()
    try:
        loader.prefetch(a, list(range(40)))
        view = loader.request(a, [20], Recorder())
        time.sleep(0.05)
        loader.check(a)
        loader.cancel(view)                                 # B opens
        loader.prefetch(None)
        rec = Recorder()
        t0 = time.perf_counter()
        req = loader.request(b, [0, 1, 2], rec)
        loader.prefetch(b, list(range(40)))
        assert poll(lambda: rec.done, loader.deliver, timeout=5)
        assert time.perf_counter() - t0 < 0.5 and sorted(req.results) == [0, 1, 2]
        assert poll(lambda: all((movie_key(b), f) in cache for f in range(40)), loader.deliver, timeout=5)
        assert 3 <= b.peak <= 4
    finally:
        gate.set()
        loader.shutdown()


EXIT_HOOK = r'''import os, sys, time
if sys.orig_argv[1:3] == ["-m", "stackview"]:
    import zarr.storage._local as local
    from PySide6.QtCore import QTimer
    from stackview import ui_main
    real_get, reads = local._get, [0]

    def stuck_get(path, *a, **k):
        if "/c/" in str(path).replace("\\", "/"):
            reads[0] += 1
            if reads[0] > 4:                    # then the share stops answering
                time.sleep(60)
        return real_get(path, *a, **k)
    local._get = stuck_get
    show = ui_main.MainWindow.show

    def show_and_close_soon(self):
        show(self)

        def close():
            with open(os.environ["SV_CLOSED"], "w") as f:
                f.write(repr(time.time()))
            self.close()
        QTimer.singleShot(1500, close)
    ui_main.MainWindow.show = show_and_close_soon
'''


@pytest.mark.skipif(sys.platform != "win32", reason="the app's Windows environment")
def test_closing_while_a_zarr_read_is_stuck_ends_the_process(tmp_path):
    """zarr reads stores other than HAL's v2 layout in asyncio's executor threads, which
    Python waits for at exit: closing the window while such a read hangs on a dead share must
    still end the process at once."""
    import subprocess
    from make_data import H, W, write_v3
    store = write_v3(str(tmp_path / "v3.zarr"), {"data": movie(30)}, chunks=(1, H, W))
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(EXIT_HOOK)
    closed = tmp_path / "closed.txt"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(hook), root]), "SV_CLOSED": str(closed),
           "QT_QPA_PLATFORM": "offscreen", "STACKVIEW_CONFIG_DIR": str(tmp_path / "config")}
    res = subprocess.run([sys.executable, "-m", "stackview", store], cwd=root, env=env, timeout=45,
                         capture_output=True, text=True)
    ended = time.time()
    assert closed.exists(), res.stderr
    assert ended - float(closed.read_text()) < 3.0, res.stderr


@pytest.mark.async_view
def test_the_bc_statistics_of_a_new_plane_never_delay_its_image(slow_win, monkeypatch):
    """A cached z step is drawn at once; the B&C statistics of its plane are made on a loader
    thread after it (never on the UI thread), and the panel then describes the plane shown."""
    import threading
    from stackview import document
    win = slow_win
    win.open_slow.params = dict(latency=0.01, max_concurrent=4)
    win.open_slow.next_movie = big_movie(4, h=2048, w=2048)
    assert win.open_path("a.zarr") and win.convert(3, 4, 1, 0, "Composite")
    assert wait_until(lambda: not win.loader.busy() and settle(win), 30)
    where = []

    def spy(fn):
        def f(a):
            where.append(threading.current_thread().name)
            return fn(a)
        return f
    monkeypatch.setattr(document, "plane_stats", spy(document.plane_stats))
    win.loader.analyse = spy(win.loader.analyse)
    pending = []
    for z in (1, 2, 3, 1):
        win.dims.sliders["z"].setValue(z)
        win.flush()
        assert win.shown[2] == z and win._view_req is None
        pending.append(win.contrast.stats is None)                  # drawn before they are made
        assert settle(win) and win.contrast.stats is win.doc.plane_stats()
        assert win.contrast.stats.max == win.doc.plane().max() and win.contrast.auto_button.isEnabled()
    assert pending == [True, False, True, False]     # z 2: planes of the open-time Auto; z 1 again: kept
    assert where == ["frame-stats"] * 2
