"""Small synthetic movies in the on-disk layouts HAL writes (and a few odd ones).

Pattern: v(t, y, x) = 4096*t + 64*y + x (uint16), W=64, H=48, N=10 by default.
"""
import json
import os

import numpy as np
import zarr
from numcodecs import Blosc

W, H, N = 64, 48, 10
INF_LINES = ["binning = 1 x 1", "data type = 16 bit integers (binary, {endian})",
             "frame dimensions = {w} x {h}", "number of frames = {n}",
             "x_start = 1", "x_end = {w}", "y_start = 1", "y_end = {h}"]


def expected(t, h=H, w=W):
    y, x = np.mgrid[0:h, 0:w]
    return (4096 * t + 64 * y + x).astype(np.uint16)


def movie(n=N, h=H, w=W):
    return np.stack([expected(t, h, w) for t in range(n)])


def write_inf(path, w=W, h=H, n=N, endian="little endian", newline="\r\n", extra=(), drop_type=False):
    lines = [s.format(w=w, h=h, n=n, endian=endian) for s in INF_LINES]
    if drop_type:
        lines = [s for s in lines if not s.startswith("data type")]
    lines[4:4] = list(extra)
    with open(path, "w", newline="") as f:
        f.write(newline.join(lines) + newline)


def write_dax(base, data, big=False, **inf_kw):
    data.astype(">u2" if big else "<u2").tofile(base + ".dax")
    n, h, w = data.shape
    write_inf(base + ".inf", w=w, h=h, n=n, endian="big endian" if big else "little endian", **inf_kw)
    return base + ".dax"


def write_hal_v2(root, data, chunk_missing=()):
    """The zarr-2.x layout HAL (Python 3.9, zarr 2) writes: .zgroup + data/.zarray, sorted keys,
    no .zattrs, no dimension_separator, one Blosc(lz4, 8, bitshuffle) chunk per frame."""
    os.makedirs(os.path.join(root, "data"))
    with open(os.path.join(root, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f, indent=4)
    n, h, w = data.shape
    meta = {"chunks": [1, h, w], "compressor": {"blocksize": 0, "clevel": 8, "cname": "lz4",
                                               "id": "blosc", "shuffle": 2},
            "dtype": "<u2", "fill_value": 0, "filters": None, "order": "C", "shape": [n, h, w],
            "zarr_format": 2}
    with open(os.path.join(root, "data", ".zarray"), "w") as f:
        json.dump(meta, f, indent=4, sort_keys=True)
    codec = Blosc("lz4", 8, Blosc.BITSHUFFLE)
    for t in range(n):
        if t not in chunk_missing:
            with open(os.path.join(root, "data", f"{t}.0.0"), "wb") as f:
                f.write(codec.encode(np.ascontiguousarray(data[t], dtype="<u2")))
    return root


def write_v3(root, arrays, chunks=None):
    """A v3 group with the given {path: array}; '' writes a root array."""
    if "" in arrays:
        a = arrays[""]
        z = zarr.create_array(root, shape=a.shape, dtype=a.dtype, chunks=chunks or (1,) + a.shape[1:],
                              zarr_format=3)
        z[...] = a
        return root
    g = zarr.open_group(root, mode="w", zarr_format=3)
    for path, a in arrays.items():
        ch = chunks if (chunks and a.ndim == 3) else ((1,) + a.shape[1:] if a.ndim >= 3 else a.shape)
        g.create_array(path, shape=a.shape, dtype=a.dtype, chunks=ch)[...] = a
    return root


def write_v2_by_zarr3(root, data):
    """A HAL-style v2 group written by zarr-python 3 (as a HAL on a newer Python would)."""
    g = zarr.open_group(root, mode="w", zarr_format=2)
    g.create_array("data", shape=data.shape, dtype="<u2", chunks=(1,) + data.shape[1:],
                   compressors=Blosc("lz4", 8, Blosc.BITSHUFFLE))[...] = data
    return root


def damage_chunk(root, t):
    """Cut chunk data/t.0.0 to half its size, as an interrupted write leaves it."""
    p = os.path.join(root, "data", f"{t}.0.0")
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) // 2)


def write_root_v2(root, data):
    z = zarr.create_array(root, shape=data.shape, dtype=data.dtype, chunks=(1,) + data.shape[1:],
                          zarr_format=2)
    z[...] = data
    return root


def make_all(d):
    """Write every fixture into directory d; returns {name: path}."""
    os.makedirs(d, exist_ok=True)
    m = movie()
    p = {}
    p["le"] = write_dax(os.path.join(d, "pattern_le"), m)
    p["be"] = write_dax(os.path.join(d, "pattern_be"), m, big=True, newline="\n", extra=["Lock Target = 0.0"])
    p["noendian"] = write_dax(os.path.join(d, "pattern_noendian"), m, drop_type=True)
    trunc = write_dax(os.path.join(d, "pattern_truncated"), m)
    with open(trunc, "r+b") as f:
        f.truncate(46080)  # 7.5 frames; the .inf still says 10
    p["truncated"] = trunc
    p["hal_v2"] = write_hal_v2(os.path.join(d, "hal_like_v2.zarr"), m)
    write_inf(os.path.join(d, "hal_like_v2.inf"))
    p["hal_v2_z3"] = write_v2_by_zarr3(os.path.join(d, "hal_like_v2_zarr3writer.zarr"), m)
    p["hal_v3"] = write_v3(os.path.join(d, "hal_like_v3.zarr"), {"data": m})
    write_inf(os.path.join(d, "hal_like_v3.inf"))
    p["root_v2"] = write_root_v2(os.path.join(d, "root_array_v2.zarr"), m)
    p["root_v3"] = write_v3(os.path.join(d, "root_array_v3.zarr"), {"": m})
    empty = os.path.join(d, "empty_group_v2.zarr")
    os.makedirs(empty)
    with open(os.path.join(empty, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f)
    p["empty"] = empty
    p["truncated_zarr"] = write_hal_v2(os.path.join(d, "truncated_v2.zarr"), m, chunk_missing={9})
    y, x = np.mgrid[0:H, 0:W]
    p["candidates"] = write_v3(os.path.join(d, "candidates_v3.zarr"), {
        "sub/movie": m, "thumb": np.stack([(64 * y + x + k) & 0xFF for k in range(2)]).astype(np.uint16),
        "bytes": movie(3).astype(np.uint8), "flat": expected(0), "vec": np.arange(100, dtype=np.float32),
        "floats": m.astype(np.float32)})
    return p
