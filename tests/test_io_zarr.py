import json
import os
import shutil

import warnings

import numpy as np
import pytest
import zarr

import stackview.io_zarr as io_zarr
from helpers import DATA
from make_data import H, W, damage_chunk, expected, movie, write_hal_v2, write_inf, write_v3
from stackview.io_open import OpenError, open_movie
from stackview.io_zarr import OpenCancelled, ZarrError, ZarrMovie, find_store_root

STORES = [  # fixture key, format, array path
    ("hal_v2", 2, "data"),
    ("hal_v2_z3", 2, "data"),
    ("hal_v3", 3, "data"),
    ("root_v2", 2, ""),
    ("root_v3", 3, ""),
]


@pytest.mark.parametrize("key,fmt,array", STORES)
def test_stores(gen, key, fmt, array):
    m = open_movie(gen[key])
    assert isinstance(m, ZarrMovie) and (m.zarr_format, m.array_path) == (fmt, array)
    assert (m.n_frames, m.height, m.width, m.dtype) == (10, 48, 64, np.uint16)
    assert all(np.array_equal(m.frame(t), expected(t)) for t in range(10))
    assert m.warnings == []
    m.close()


def test_store_root_from_inner_file_and_inf(gen):
    root = gen["hal_v2"]
    assert find_store_root(os.path.join(root, "data", ".zarray")) == root
    assert open_movie(os.path.join(root, "data", "3.0.0")).array_path == "data"
    m = open_movie(root[:-5] + ".inf")
    assert isinstance(m, ZarrMovie) and m.n_frames == 10


def test_plain_directory_with_metadata_is_a_store(tmp_path):
    root = write_v3(str(tmp_path / "movie_no_suffix"), {"data": movie(3)})
    assert open_movie(root).n_frames == 3


@pytest.mark.parametrize("version", [2, 3])
def test_metadata_file_of_a_store_not_named_zarr_opens_it(tmp_path, version):
    """File > Open offers .zgroup/.zarray/zarr.json: picking one opens the store, whatever
    its folder is called."""
    folder = tmp_path / "plainfolder"
    folder.mkdir()
    store = str(folder / "movie_store")
    if version == 2:
        write_hal_v2(store, movie(4))
        picks = [os.path.join(store, ".zgroup"), os.path.join(store, "data", ".zarray")]
    else:
        write_v3(store, {"data": movie(4)})
        picks = [os.path.join(store, "zarr.json"), os.path.join(store, "data", "zarr.json")]
    for pick in picks:
        assert find_store_root(pick) == store
        m = open_movie(pick)
        assert (m.path, m.array_path, m.n_frames) == (store, "data", 4)
    assert find_store_root(str(folder)) is None


def test_empty_group_is_a_clear_error(gen):
    with pytest.raises(ZarrError, match="No image data"):
        open_movie(gen["empty"])


def test_missing_chunk_in_a_reachable_store_reads_as_zeros(gen):
    m = open_movie(gen["truncated_zarr"])
    assert m.n_frames == 10
    assert np.array_equal(m.frame(8), expected(8))
    assert not m.frame(9).any()


def test_damaged_chunk_raises(tmp_path):
    root = write_hal_v2(str(tmp_path / "crash.zarr"), movie(6))
    damage_chunk(root, 3)
    m = open_movie(root)
    assert np.array_equal(m.frame(2), expected(2))
    with pytest.raises(Exception):
        m.frame(3)
    assert np.array_equal(m.frame(4), expected(4))


@pytest.mark.parametrize("key", ["hal_v2", "hal_v3"])
def test_vanished_store_is_an_error_and_does_not_poison_the_cache(gen, tmp_path, key):
    """A NAS that drops (or a moved folder) must not read as black frames, and the frames
    must read correctly once the store is back."""
    root = str(tmp_path / os.path.basename(gen[key]))
    shutil.copytree(gen[key], root)
    m = open_movie(root)
    assert np.array_equal(m.frame(1), expected(1))
    os.rename(root, root + ".away")
    with pytest.raises(ZarrError, match="no longer reachable"):
        m.frame(5)
    os.rename(root + ".away", root)
    assert np.array_equal(m.frame(5), expected(5))
    assert np.array_equal(m.frame(6), expected(6))


def test_only_3d_integer_arrays_are_movies_and_the_user_picks(gen):
    root = gen["candidates"]
    asked = []

    def choose(cands, default):
        asked.append(([p for p, _ in cands], default))
        return "thumb"

    m = open_movie(root, choose=choose)
    assert asked == [(["sub/movie", "thumb"], "sub/movie")]   # not 2-D, 1-D, uint8 or float arrays
    assert (m.array_path, m.n_frames, m.dtype) == ("thumb", 2, np.uint16)
    y, x = np.mgrid[0:H, 0:W]
    assert np.array_equal(m.frame(1), (64 * y + x + 1) & 0xFF)
    assert open_movie(root).array_path == "sub/movie"          # no chooser: default pick
    assert open_movie(root, array_path="thumb").array_path == "thumb"
    with pytest.raises(OpenCancelled):
        open_movie(root, choose=lambda c, d: None)
    for other in ("vec", "flat", "floats", "bytes"):
        with pytest.raises(ZarrError):
            open_movie(root, array_path=other)


def test_no_prompt_for_one_movie_plus_other_arrays(tmp_path):
    root = write_v3(str(tmp_path / "x.zarr"), {"movie": movie(3), "thumb": expected(0),
                                                "f": movie(2).astype(np.float32)})
    m = open_movie(root, choose=lambda c, d: pytest.fail("should not ask"))
    assert m.array_path == "movie"


def test_data_is_preselected_when_there_are_several_movies(tmp_path):
    root = write_v3(str(tmp_path / "x.zarr"), {"data": movie(2), "other": movie(3)})
    asked = []
    m = open_movie(root, choose=lambda c, d: asked.append(([p for p, _ in c], d)) or d)
    assert asked == [(["data", "other"], "data")] and m.array_path == "data"
    assert open_movie(root).array_path == "data"                 # no chooser: 'data'
    assert open_movie(root, choose=lambda c, d: "other").n_frames == 3


@pytest.mark.parametrize("version", [2, 3])
def test_picking_an_array_opens_that_array(tmp_path, version):
    """An array's folder, metadata file or chunk file (all offered by File > Open, Open Zarr
    Folder or a drop) opens that array without asking, even next to 'data'."""
    root = str(tmp_path / "two arrays.zarr")
    if version == 2:
        g = zarr.open_group(root, mode="w", zarr_format=2)
        for name, n in (("data", 6), ("camB", 9)):
            g.create_array(name, shape=(n, H, W), dtype="<u2", chunks=(1, H, W))[...] = movie(n)
        meta, chunk = ".zarray", ("4.0.0",)
    else:
        write_v3(root, {"data": movie(6), "camB": movie(9)})
        meta, chunk = "zarr.json", ("c", "4", "0", "0")
    no_ask = lambda c, d: pytest.fail("should not ask")         # noqa: E731
    for pick in (os.path.join(root, "camB"), os.path.join(root, "camB", meta),
                 os.path.join(root, "camB", *chunk)):
        m = open_movie(pick, choose=no_ask)
        assert (m.path, m.array_path, m.n_frames) == (root, "camB", 9)
        assert np.array_equal(m.frame(4), expected(4))
    assert open_movie(os.path.join(root, "data", meta), choose=no_ask).array_path == "data"


def test_picking_a_non_movie_array_falls_back_to_the_store(gen):
    asked = []
    m = open_movie(os.path.join(gen["candidates"], "flat", "zarr.json"),
                   choose=lambda c, d: asked.append(d) or d)
    assert asked == ["sub/movie"] and m.array_path == "sub/movie"
    assert open_movie(os.path.join(gen["candidates"], "sub", "movie")).array_path == "sub/movie"


def test_chunk_file_of_a_store_not_named_zarr_opens_it(tmp_path):
    v3 = write_v3(str(tmp_path / "movie_v3"), {"data": movie(5)})
    v2 = str(tmp_path / "movie_v2slash")
    g = zarr.open_group(v2, mode="w", zarr_format=2)
    g.create_array("data", shape=(5, H, W), dtype="<u2", chunks=(1, H, W),
                   chunk_key_encoding={"name": "v2", "separator": "/"})[...] = movie(5)
    for store, chunk in ((v3, ("data", "c", "3", "0", "0")), (v2, ("data", "3", "0", "0"))):
        pick = os.path.join(store, *chunk)
        assert os.path.isfile(pick)
        assert find_store_root(pick) == store
        m = open_movie(pick)
        assert (m.path, m.array_path, m.n_frames) == (store, "data", 5)
    os.makedirs(tmp_path / "plain" / "c" / "3")
    assert find_store_root(str(tmp_path / "plain" / "c" / "3")) is None


@pytest.mark.parametrize("key,meta", [("hal_v2", ".zarray"), ("hal_v3", "zarr.json")])
def test_missing_or_damaged_array_metadata_is_named(gen, tmp_path, key, meta):
    """An interrupted copy can leave all the frames but no (or half an) array metadata
    file: say so, rather than 'a recording that received no frames'."""
    for kind in ("missing", "empty", "truncated"):
        root = str(tmp_path / f"{kind}_{os.path.basename(gen[key])}")
        shutil.copytree(gen[key], root)
        f = os.path.join(root, "data", meta)
        if kind == "missing":
            os.remove(f)
        else:
            text = open(f, "rb").read()
            open(f, "wb").write(b"" if kind == "empty" else text[:len(text) // 2])
        with warnings.catch_warnings(), pytest.raises(ZarrError) as e:
            warnings.simplefilter("ignore")      # zarr: 'Object at data is not recognized ...'
            open_movie(root)
        msg = str(e.value)
        assert "received no frames" not in msg
        if kind == "missing":
            assert "array metadata of 'data' is missing" in msg and os.path.join(root, "data") in msg
        else:
            assert "damaged" in msg and f in msg
    root = str(tmp_path / "no_group_meta.zarr")
    shutil.copytree(gen[key], root)
    os.remove(os.path.join(root, ".zgroup" if key == "hal_v2" else "zarr.json"))
    with pytest.raises(ZarrError, match="group metadata"):
        open_movie(root)


def test_a_codec_zarr_does_not_know_is_reported_as_metadata_that_cannot_be_read(gen, tmp_path):
    """A v2 store with a codec that is not HAL's opens through zarr; one zarr does not know is
    reported as before (zarr opened every store then): the store named, its metadata unreadable
    and why, not zarr's own error."""
    root = shutil.copytree(gen["hal_v2"], str(tmp_path / "compressor_unknown.zarr"))
    meta = os.path.join(root, "data", ".zarray")
    with open(meta) as f:
        fields = json.load(f)
    fields["compressor"] = {"id": "no_such_codec"}
    with open(meta, "w") as f:
        json.dump(fields, f)
    with warnings.catch_warnings(), pytest.raises(ZarrError) as e:
        warnings.simplefilter("ignore")
        open_movie(root)
    assert str(e.value).startswith("Cannot open compressor_unknown.zarr: its metadata cannot be read ("), e.value
    assert "no_such_codec" in str(e.value)


def test_4d_arrays_are_not_movies(tmp_path):
    root = write_v3(str(tmp_path / "4d.zarr"), {"data": movie(6).reshape(2, 3, H, W)})
    with pytest.raises(ZarrError, match="No image data"):
        open_movie(root)


def test_missing_paths_are_not_created(tmp_path):
    missing = tmp_path / "nope.zarr"
    with pytest.raises(ZarrError):
        open_movie(str(missing))
    assert not missing.exists()
    plain = tmp_path / "plain.zarr"
    plain.mkdir()
    with pytest.raises(ZarrError):
        open_movie(str(plain))
    with pytest.raises(OpenError):
        open_movie(str(tmp_path))


def test_inf_frame_count_mismatch_warns(tmp_path):
    root = write_v3(str(tmp_path / "rec.zarr"), {"data": movie(4)})
    write_inf(str(tmp_path / "rec.inf"), n=120)
    m = open_movie(root)
    assert m.n_frames == 4 and len(m.warnings) == 1


class CountingArray:
    """Wraps a zarr array and counts the reads (each one decodes chunks)."""

    def __init__(self, a):
        self.a, self.reads = a, []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.a[key]

    def __getattr__(self, name):
        return getattr(self.a, name)


def test_multi_frame_chunks_are_cached_per_block(tmp_path):
    root = write_v3(str(tmp_path / "c.zarr"), {"data": movie(10)}, chunks=(4, H, W))
    m = open_movie(root)
    assert m._block == 4
    assert all(np.array_equal(m.frame(t), expected(t)) for t in (5, 4, 9, 0, 3))
    assert set(m._cache) == {0, 1, 2}


def test_big_multi_frame_chunk_is_decoded_once_while_stepping(tmp_path, monkeypatch):
    """Chunks bigger than the cache budget are still kept (two blocks), so stepping through
    their frames, or back and forth across a chunk boundary, decodes each chunk once."""
    monkeypatch.setattr(io_zarr, "CACHE_BYTES", 2 * H * W * 2)     # budget: 2 frames
    root = write_v3(str(tmp_path / "big.zarr"), {"data": movie(10)}, chunks=(8, H, W))
    m = open_movie(root)
    assert (m._block, m._max_blocks) == (8, 2)
    m.array = CountingArray(m.array)
    for t in list(range(10)) + [7, 8, 6, 9, 7]:
        assert np.array_equal(m.frame(t), expected(t))
    assert len(m.array.reads) == 2           # one read per chunk, not one per frame
    assert list(m._cache) == [1, 0]


def test_composite_redraws_across_a_chunk_boundary_decode_nothing(qapp, tmp_path, monkeypatch):
    """c=3 channels of one z straddle two multi-frame chunks. v2: the loader reads the frames
    in the background on several threads; each chunk is decoded once, and B&C changes,
    channel and z steps redraw from memory."""
    from helpers import wait_until
    from stackview.presets import Settings
    from stackview.ui_main import MainWindow

    decoded = []
    real = ZarrMovie._decode_block
    monkeypatch.setattr(ZarrMovie, "_decode_block", lambda self, b: decoded.append(b) or real(self, b))
    # (in a folder of its own, two deep: no sibling folder is taken for the next round, whose
    # same FOV would be read ahead, e.g. pytest's '<name>current' link to this very tmp_path)
    root = write_v3(str(tmp_path / "a" / "b" / "c4.zarr"), {"data": movie(12)}, chunks=(4, H, W))
    win = MainWindow(Settings())
    win.show_error = lambda *a: pytest.fail(str(a))
    assert win.open_path(root)
    assert win.convert(3, 4, 1, 0, "Composite")
    win.dims.sliders["z"].setValue(1)                 # frames 3, 4, 5: chunks 0 and 1
    win.flush()
    assert wait_until(lambda: not win.loader.busy())
    assert sorted(decoded) == [0, 1, 2]
    s = win.contrast.sliders["Maximum"]
    for v in (10, 20, 30, 40, 50):
        s.setValue(v)
    win.contrast.auto()
    win.contrast.reset()
    win.dims.sliders["c"].setValue(2)
    win.flush()
    win.dims.sliders["z"].setValue(2)                 # frames 6, 7, 8
    win.flush()
    win.dims.sliders["z"].setValue(1)                 # back to 3, 4, 5
    win.flush()
    assert sorted(decoded) == [0, 1, 2] and win.planes and win.doc.missing_frames() == []
    win.close()


# ---- v2 metadata read without zarr ------------------------------------------------------------
def _v2_variant(root, n=6, sep=".", dtype="<u2", compressor=True, fill=0):
    """A HAL-like v2 group whose data/.zarray has the given fields (chunks written by numcodecs)."""
    from numcodecs import Blosc
    os.makedirs(os.path.join(root, "data"))
    with open(os.path.join(root, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f)
    comp = {"blocksize": 0, "clevel": 8, "cname": "lz4", "id": "blosc", "shuffle": 2} if compressor else None
    meta = {"chunks": [1, H, W], "compressor": comp, "dtype": dtype, "fill_value": fill, "filters": None,
            "order": "C", "shape": [n, H, W], "zarr_format": 2}
    if sep != ".":
        meta["dimension_separator"] = sep
    with open(os.path.join(root, "data", ".zarray"), "w") as f:
        json.dump(meta, f)
    codec = Blosc("lz4", 8, Blosc.BITSHUFFLE)
    for t in range(n):
        raw = np.ascontiguousarray(expected(t), dtype=dtype).tobytes()
        path = os.path.join(root, "data", *f"{t}{sep}0{sep}0".split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(codec.encode(raw) if compressor else raw)
    return root


def _v2_stores(gen, tmp_path):
    """Every kind of v2 store StackView meets: HAL's (zarr 2 and zarr 3 writers), root arrays,
    stores with chunks missing or no array, several arrays (nested, not movies), the real crops,
    and the fields HAL's layout may vary in or not."""
    from numcodecs import Delta
    stores = {k: gen[k] for k in ("hal_v2", "hal_v2_z3", "root_v2", "truncated_zarr", "empty")}
    stores["real_crop"] = os.path.join(DATA, "real_hal_zarr_crop.zarr")
    stores["real_zscan"] = os.path.join(DATA, "zscan", "zarr_set", "Experiments", "H11C12", "Conv_zscan_000.zarr")
    many = str(tmp_path / "many.zarr")
    g = zarr.open_group(many, mode="w", zarr_format=2)
    y, x = np.mgrid[0:H, 0:W]
    for name, a in (("data", movie(6)), ("camB", movie(9)), ("sub/deeper/movie", movie(3)),
                    ("thumb", (64 * y + x).astype(np.uint16)), ("floats", movie(2).astype(np.float32)),
                    ("bytes", movie(3).astype(np.uint8)), ("vec", np.arange(10, dtype=np.float64))):
        g.create_array(name, shape=a.shape, dtype=a.dtype, chunks=a.shape if a.ndim < 3 else (1, H, W))[...] = a
    stores["many"] = many
    for name, kw in (("slash", dict(sep="/")), ("big_endian", dict(dtype=">u2")), ("raw", dict(compressor=False)),
                     ("fill7", dict(fill=7)), ("fill_null", dict(fill=None))):
        stores[name] = _v2_variant(str(tmp_path / f"{name}.zarr"), **kw)
    hidden = str(tmp_path / "hidden_member.zarr")              # a member named '.x' is one, as for zarr
    g = zarr.open_group(hidden, mode="w", zarr_format=2)
    for name, a in ((".hidden", movie(4)), ("data", movie(6))):
        g.create_array(name, shape=a.shape, dtype=a.dtype, chunks=(1, H, W))[...] = a
    stores["hidden_member"] = hidden
    other = str(tmp_path / "not_hal.zarr")                      # several frames per chunk, Fortran, a filter
    g = zarr.open_group(other, mode="w", zarr_format=2)
    g.create_array("data", shape=(8, H, W), dtype="<u2", chunks=(4, H, W), order="F",
                   filters=[Delta(dtype="<u2")])[...] = movie(8)
    stores["not_hal"] = other
    return stores


def _zarr_view(root):
    node = zarr.open(root, mode="r")
    arrays = [("", node)] if isinstance(node, zarr.Array) else \
        [(p, a) for p, a in node.members(max_depth=None) if isinstance(a, zarr.Array)]
    out = {}
    for p, a in arrays:
        md = a.metadata
        out[p] = (tuple(a.shape), np.dtype(a.dtype), tuple(a.chunks), md.order,
                  None if a.fill_value is None else a.fill_value.item(), md.compressor,
                  list(md.filters or []), md.dimension_separator)
    return out


def _our_view(root):
    out = {}
    for p, a in io_zarr.v2_members(root):
        out[p] = (a.shape, a.dtype, a.chunks, a.order, a.fill_value, io_zarr.get_codec(a.compressor),
                  [io_zarr.get_codec(f) for f in a.filters or []], a.dimension_separator)
    return out


def test_v2_metadata_are_read_as_zarr_reads_them(gen, tmp_path):
    """HAL's stores open without zarr (its import alone is ~2.4 s): the metadata read from the
    JSON files are zarr's, field by field (shape, dtype, chunks, order, fill_value, compressor,
    filters, separator), and so are the members of a group, nested ones included."""
    for name, root in _v2_stores(gen, tmp_path).items():
        assert _our_view(root) == _zarr_view(root), name


def test_movies_of_v2_stores_are_the_same_without_zarr(gen, tmp_path, monkeypatch):
    """Every movie array of those stores opens as through zarr (frame count, size, dtype, the
    choice of array, chunk blocks) and reads the same pixels; HAL's layout straight from the
    chunk files, the others (several frames per chunk, Fortran order, filters) through zarr."""
    for name, root in _v2_stores(gen, tmp_path).items():
        movies = sorted(p for p, a in io_zarr.v2_members(root) if io_zarr._is_movie(a))
        assert movies == [p for p, _ in io_zarr.list_arrays(zarr.open(root, mode="r"))], name
        z = zarr.open(root, mode="r")
        for p in movies:
            m = ZarrMovie(root, array_path=p)
            a = z if p == "" else z[p]
            assert (m.n_frames, m.height, m.width) == tuple(a.shape) and m.dtype == np.uint16, name
            assert (m._direct is None) == (name == "not_hal"), name
            assert all(np.array_equal(m.frame(t), np.asarray(a[t])) for t in range(m.n_frames)), (name, p)
    assert ZarrMovie(gen["hal_v2"]).cache_key[3] == os.stat(os.path.join(gen["hal_v2"], "data", ".zarray")).st_mtime_ns


def test_only_hal_like_v2_metadata_skip_zarr(gen, tmp_path, monkeypatch):
    """What is not read here opens through zarr, as before: v3 stores, consolidated metadata
    (.zmetadata), v2 metadata with fields this does not read; a HAL store never imports it."""
    opened = []
    real = io_zarr._zarr
    monkeypatch.setattr(io_zarr, "_zarr", lambda: opened.append(1) or real())
    m = open_movie(gen["hal_v2"])
    assert opened == [] and np.array_equal(m.frame(4), expected(4))
    consolidated = shutil.copytree(gen["hal_v2_z3"], str(tmp_path / "consolidated.zarr"))
    zarr.consolidate_metadata(consolidated)
    odd = shutil.copytree(gen["hal_v2"], str(tmp_path / "odd.zarr"))
    meta = os.path.join(odd, "data", ".zarray")
    with open(meta) as f:
        fields = json.load(f)
    fields["dtype"] = [["v", "<u2"]]                     # a structured dtype: zarr decides
    with open(meta, "w") as f:
        json.dump(fields, f)
    for root in (gen["hal_v3"], consolidated):
        assert io_zarr.v2_members(root) is None
        n = len(opened)
        assert open_movie(root).n_frames == 10 and len(opened) > n
    assert io_zarr.v2_members(odd) is None
    with pytest.raises(ZarrError):
        open_movie(odd)
    for k, dtype in enumerate(("uint16", "u2", "<H")):  # not as zarr writes a dtype: it knows no such type
        named = _v2_variant(str(tmp_path / f"named{k}.zarr"), dtype=dtype)
        assert io_zarr.v2_members(named) is None
        with pytest.raises(ZarrError, match="data type"):
            open_movie(named)


def test_opening_a_hal_movie_imports_neither_zarr_nor_numcodecs_until_its_codec(gen, tmp_path):
    """zarr is never imported for HAL's stores; numcodecs once the first chunk codec is needed
    (a store without a compressor needs none)."""
    import subprocess
    import sys
    raw = _v2_variant(str(tmp_path / "raw_frames.zarr"), compressor=False)
    code = ("import sys, numpy as np; from stackview.io_open import open_movie; "
            f"m = open_movie({raw!r}); a = 'numcodecs' in sys.modules; "
            f"n = open_movie({gen['hal_v2']!r}); "
            "print(a, 'numcodecs' in sys.modules, 'zarr' in sys.modules, int(m.frame(3)[1, 2]), int(n.frame(3)[1, 2]))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root)
    v = int(expected(3)[1, 2])
    assert out.stdout.split() == ["False", "True", "False", str(v), str(v)]


def test_a_root_array_of_many_chunks_is_opened_without_listing_its_folder(gen, tmp_path, monkeypatch):
    """A v2 root array keeps its chunks in the store folder itself (one file per frame): opening
    it reads its .zgroup (missing), .zarray and looks up zarr's own files by name, never listing
    that folder (on a share ~1000 entries never listed take 0.4-1 s, holding every request up).
    A HAL store lists its folder only (3-4 entries), never its array's."""
    from make_data import write_root_v2
    root = write_root_v2(str(tmp_path / "root_array_300.zarr"), movie(300))
    assert len(os.listdir(root)) > 300
    listed = []
    real = os.scandir

    def scandir(path="."):
        listed.append(os.path.normcase(os.path.abspath(path)))
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    members = io_zarr.v2_members(root)
    assert [p for p, _ in members] == [""] and members[0][1].shape[0] == 300
    assert listed == []
    m = ZarrMovie(root)
    assert m.n_frames == 300 and np.array_equal(m.frame(299), expected(299)) and listed == []
    hal = gen["hal_v2"]
    assert [p for p, _ in io_zarr.v2_members(hal)] == ["data"]
    assert listed == [os.path.normcase(os.path.abspath(hal))]
