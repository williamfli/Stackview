"""Zarr movies (v2 and v3). HAL's ZarrFile writes a group holding a (T, Y, X) uint16
array named 'data' with one chunk per frame. Frames are read one chunk at a time; HAL's
layout straight from the chunk file (numcodecs), anything else through zarr, with multi-frame
chunks kept in a small LRU cache. The whole array is never loaded. Only uint16 arrays are
movies. Frames may be read from several threads at once.

A v2 store's metadata (.zgroup, .zarray: JSON) are read here, not by zarr-python: importing
zarr takes ~2.4 s on the lab PC (it was half of StackView's launch), and opening a store
through it asks the share for several more files (.zattrs, zarr.json, .zmetadata, ...). So a
HAL movie never imports zarr, and numcodecs (~0.5 s to import: its codec registry reads the
metadata of every installed package) only when its first chunk codec is needed, on the
metadata thread (or ahead, see preload). zarr is imported, on that thread, only for what is
not read here: v3 stores (zarr.json), consolidated metadata (.zmetadata), v2 metadata this
does not understand, and the frames of v2 arrays whose chunks are not HAL's (several frames
per chunk, Fortran order, filters)."""
import json
import os
import sys
import threading
import time
from collections import OrderedDict

import numpy as np

from .io_dax import open_shared, parse_inf

CACHE_BYTES = 128 * 2**20
MAX_BLOCK_BYTES = 512 * 2**20     # larger multi-frame chunks are read one frame at a time
_META_FILES = ("zarr.json", ".zgroup", ".zarray")
_GROUP_META = ("zarr.json", ".zgroup")
_ZARR_ONLY = ("zarr.json", ".zmetadata")     # in a store folder: zarr opens the store (see above)
MOVIE_DTYPE = np.dtype(np.uint16)


def _zarr():
    """zarr-python, imported on first use (see the module docstring)."""
    import zarr
    return zarr


def _zarr_errors():
    """(zarr's error class,) once zarr is imported, else (): no error can be one of its."""
    zarr = sys.modules.get("zarr")
    errors = getattr(zarr, "errors", None)
    return (errors.BaseZarrError,) if errors is not None else ()


def preload():
    """Import numcodecs now (on a background thread), so that the first zarr movie opened
    does not wait for it."""
    import numcodecs  # noqa: F401


def get_codec(config):
    """The numcodecs codec of a v2 compressor (its JSON config), or None for no compressor."""
    if config is None:
        return None
    import numcodecs
    return numcodecs.get_codec(dict(config))


class ZarrError(ValueError):
    pass


class StoreGone(ZarrError):
    """The store (or the share holding it) is no longer reachable."""
    movie_gone = True           # the loader stops prefetching it


class OpenCancelled(Exception):
    """The user cancelled the choice of array."""


def _has_meta(d, names=_META_FILES):
    return any(os.path.isfile(os.path.join(d, m)) for m in names)


def _is_chunk_dir(name):
    """A folder that chunk keys create: 'c' (v3) or a chunk index (v3, or v2 with '/' keys)."""
    return name == "c" or name.isdigit()


def find_store_root(path):
    """The zarr store containing `path`: itself or the nearest ancestor named *.zarr, else
    the top of the metadata-bearing folders around it (so a store's .zgroup, .zarray,
    zarr.json or a chunk file opens the store whatever its folder is called). None if
    there is none."""
    p = os.path.abspath(path)
    cur = p
    while True:
        if os.path.basename(cur).lower().endswith(".zarr"):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    d = p if os.path.isdir(p) else os.path.dirname(p)
    while not _has_meta(d):   # a chunk file lies in folders such as data/c/3/0
        parent = os.path.dirname(d)
        if parent == d or not _is_chunk_dir(os.path.basename(d)):
            return None
        d = parent
    while True:  # climb to the top-level group
        parent = os.path.dirname(d)
        if parent == d or not _has_meta(parent, _GROUP_META):
            return d
        d = parent


def _is_array_dir(d):
    """Folder d holds array metadata: a .zarray, or a zarr.json describing an array."""
    if os.path.isfile(os.path.join(d, ".zarray")):
        return True
    try:
        with open(os.path.join(d, "zarr.json"), encoding="utf-8-sig") as f:
            return json.load(f).get("node_type") == "array"
    except (OSError, ValueError, AttributeError):
        return False


def array_path_of(root, path):
    """The path inside store `root` of the array that `path` lies in (the array's folder,
    its metadata or one of its chunks), or None when `path` is not inside an array below
    the root."""
    root, d = os.path.abspath(root), os.path.abspath(path)
    if not os.path.isdir(d):
        d = os.path.dirname(d)
    prefix = os.path.normcase(os.path.join(root, ""))
    while os.path.normcase(d).startswith(prefix) and len(d) > len(root):
        if _is_array_dir(d):
            return os.path.relpath(d, root).replace(os.sep, "/")
        d = os.path.dirname(d)
    return None


def _metadata_problem(root):
    """Why a store's arrays cannot be found or listed: a damaged metadata file, or a folder
    holding data without array metadata (as an interrupted copy leaves it). Looks only at
    the store folder and its direct subfolders, never at the chunks. None if neither."""
    folders = [root]
    try:
        with os.scandir(root) as it:
            folders += sorted(e.path for e in it if e.is_dir() and not e.name.startswith("."))
    except OSError:
        return None
    for d in folders:
        for m in _META_FILES:
            f = os.path.join(d, m)
            if not os.path.isfile(f):
                continue
            try:
                with open(f, encoding="utf-8-sig") as fh:
                    json.load(fh)
            except (OSError, ValueError) as e:
                return f"a metadata file is damaged:\n{f}\n({e})"
    if not _has_meta(root) and any(_has_meta(d) for d in folders[1:]):
        return f"its group metadata (.zgroup or zarr.json) is missing in {root}.\nIs this an incomplete copy?"
    for d in folders[1:]:
        if _has_meta(d) or _is_chunk_dir(os.path.basename(d)):   # a root array's chunks
            continue
        try:
            with os.scandir(d) as it:
                holds_data = next(it, None) is not None
        except OSError:
            holds_data = False
        if holds_data:
            return (f"the array metadata of '{os.path.basename(d)}' is missing (no .zarray or "
                    f"zarr.json in {d}).\nIts frames may still be there: is this an incomplete copy?")
    return None


def _open_error(root, e):
    """The ZarrError of a store that cannot be opened (e: why)."""
    problem = _metadata_problem(root) if os.path.isdir(root) else None
    if problem:
        return ZarrError(f"Cannot open {os.path.basename(root)}: {problem}")
    return ZarrError(f"Not a readable zarr store: {root}\n{e}")


def open_node(root):
    """The store's root group or array, opened by zarr (imported now)."""
    zarr = _zarr()
    # mode='r' is essential: zarr's default mode creates a group when the path is missing.
    try:
        return zarr.open(str(root), mode="r")
    except (FileNotFoundError, zarr.errors.BaseZarrError, ValueError, OSError) as e:
        raise _open_error(root, e) from e


class V2Array:
    """A zarr v2 array's .zarray as zarr reads it: the fields this module uses (zarr's
    ArrayV2Metadata names). Raises _NotRead for metadata it does not fully understand, which
    zarr then reads; mtime_ns: the file's modification time when it was read."""
    zarr_format = 2

    def __init__(self, meta, mtime_ns=None):
        try:
            if meta["zarr_format"] != 2:
                raise ValueError(meta["zarr_format"])
            self.shape = _dims(meta["shape"], 0)
            self.chunks = _dims(meta["chunks"], 1)
            if len(self.chunks) != len(self.shape) or not isinstance(meta["dtype"], str):
                raise ValueError("chunks or dtype")      # (a structured dtype: never a movie)
            self.dtype = np.dtype(meta["dtype"])
            if self.dtype.str != meta["dtype"]:          # ('uint16', 'u2', '<H': zarr says it knows no
                raise ValueError("dtype")                # such data type, which the open reports)
            self.order = meta["order"]
            self.fill_value = meta["fill_value"]
            self.compressor = meta["compressor"]          # a numcodecs config (get_codec), or None
            self.filters = meta["filters"]
            self.dimension_separator = meta.get("dimension_separator", ".")
            fill_ok = self.fill_value is None or self.dtype.kind not in "iu" or (
                type(self.fill_value) is int and np.iinfo(self.dtype).min <= self.fill_value <= np.iinfo(self.dtype).max)
            if (self.order not in ("C", "F") or not fill_ok or self.dimension_separator not in (".", "/")
                    or not (self.compressor is None or isinstance(self.compressor.get("id"), str))
                    or not (self.filters is None or isinstance(self.filters, list))):
                raise ValueError("a field")
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise _NotRead() from e
        self.mtime_ns = mtime_ns

    @property
    def ndim(self):
        return len(self.shape)


class _NotRead(Exception):
    """Metadata not read here: zarr opens the store."""


def _dims(value, least):
    if not isinstance(value, list) or not all(type(v) is int and v >= least for v in value):
        raise ValueError(value)
    return tuple(value)


def _read_json(path):
    """(object, modification time in ns) of a metadata file. Raises OSError if it cannot be
    read, ValueError if it is not JSON."""
    with open(path, "rb") as f:
        data = f.read()
        mtime = os.fstat(f.fileno()).st_mtime_ns
    return json.loads(data.decode("utf-8-sig")), mtime


def _subfolders(folder):
    """{name: is a folder} of a folder's entries (one listing). Raises OSError."""
    with os.scandir(folder) as it:
        return {e.name: e.is_dir() for e in it}


def v2_members(root):
    """[(path, V2Array)] of the arrays of a zarr v2 store ('' for a root array), read from its
    JSON metadata as zarr opens it: a group's members are its sub-folders holding a .zarray,
    and the members of those holding a .zgroup (sub-groups), at any depth; a sub-folder with
    neither is not one (zarr warns and skips it). An array's folder (its chunks: a root
    array's are in the store folder itself) is never listed: the store's .zgroup is read first,
    and without one its .zarray, zarr.json and .zmetadata are looked up by name (on a share, a
    folder of ~1000 chunks never listed takes ~1-2 s to list, holding every other request up).
    None when zarr must open the store (see the module docstring). Raises ZarrError for a store
    without metadata, OSError when its files cannot be read and ValueError for a metadata file
    that is not JSON."""
    try:
        group = _read_json(os.path.join(root, ".zgroup"))[0]
    except FileNotFoundError:
        group = None
    except (OSError, ValueError):      # (e.g. not a folder, or a damaged .zgroup: told by the listing below)
        group = _LISTED
    if group is None:                  # a root array (one request for its .zarray), or no v2 metadata
        try:
            meta = _read_json(os.path.join(root, ".zarray"))
        except FileNotFoundError:
            meta = None
        except (OSError, ValueError):
            meta = _LISTED
        if meta is not None and meta is not _LISTED:
            if any(os.path.exists(os.path.join(root, name)) for name in _ZARR_ONLY):
                return None
            try:
                return [("", V2Array(*meta))]
            except _NotRead:
                return None
    try:                               # a group: its listing names its members (a few entries)
        entries = _subfolders(root)
    except OSError as e:
        raise _open_error(root, e) from e
    if any(name in entries for name in _ZARR_ONLY):
        return None
    try:
        if ".zarray" in entries:
            if ".zgroup" in entries:
                return None
            return [("", V2Array(*_read_json(os.path.join(root, ".zarray"))))]
        if ".zgroup" not in entries:
            raise _open_error(root, "it holds no zarr metadata (.zgroup, .zarray or zarr.json)")
        members = []
        _group_members(root, "", members, entries, None if group is _LISTED else group)
        return members
    except _NotRead:
        return None


_LISTED = object()                     # (v2_members: a metadata file read otherwise than expected)


def _group_members(folder, prefix, out, entries=None, group=None):
    """Add the members of the v2 group in `folder` to out (group: its .zgroup, read already);
    FileNotFoundError: no .zgroup."""
    if group is None:
        group = _read_json(os.path.join(folder, ".zgroup"))[0]
    if not isinstance(group, dict) or group.get("zarr_format") != 2:
        raise _NotRead()
    if entries is None:
        entries = _subfolders(folder)
    for name in sorted(n for n, is_dir in entries.items() if is_dir):     # (a '.name' too, as zarr)
        sub = os.path.join(folder, name)
        try:      # (one request for an array: HAL's 'data')
            out.append((prefix + name, V2Array(*_read_json(os.path.join(sub, ".zarray")))))
            continue
        except FileNotFoundError:
            pass
        try:
            _group_members(sub, prefix + name + "/", out)
        except FileNotFoundError:     # neither: not a member
            pass


def _is_movie(a):
    try:
        return a.ndim == 3 and np.dtype(a.dtype).newbyteorder("=") == MOVIE_DTYPE
    except TypeError:
        return False


def list_arrays(node):
    """Candidate movies of a store opened by zarr, (path, array) sorted by path: 3-D uint16
    arrays; '' is a root array."""
    zarr = _zarr()
    if isinstance(node, zarr.Array):
        members = [("", node)]
    else:
        members = [(p, a) for p, a in node.members(max_depth=None) if isinstance(a, zarr.Array)]
    return sorted([(p, a) for p, a in members if _is_movie(a)], key=lambda pa: pa[0])


class ZarrMovie:
    read_concurrency = 4          # one chunk per frame: parallel reads pay off on a share

    def __init__(self, root, array_path=None, choose=None, prefer=None):
        """choose(candidates, default_path) -> path or None is called when the store has
        several movie arrays ('data' is the default); None cancels the open. prefer: the
        array the user picked (its folder or a file in it), opened without asking if it is
        a movie."""
        self.path = os.path.abspath(root)
        self.name = os.path.basename(self.path)
        self.warnings = []
        try:
            members = v2_members(self.path)          # a v2 store's metadata, read here
            if members is None:                      # anything else: zarr (imported now)
                node = open_node(self.path)
                self.zarr_format = node.metadata.zarr_format
                candidates = list_arrays(node)
            else:
                self.zarr_format = 2
                candidates = sorted([(p, a) for p, a in members if _is_movie(a)], key=lambda pa: pa[0])
        except ZarrError:
            raise
        except (ValueError, OSError, KeyError, TypeError) + _zarr_errors() as e:
            problem = _metadata_problem(self.path) or f"its metadata cannot be read ({e})"
            raise ZarrError(f"Cannot open {self.name}: {problem}") from e
        if not candidates:
            problem = _metadata_problem(self.path)
            if problem:
                raise ZarrError(f"No image data in {self.name}: {problem}")
            raise ZarrError(f"No image data in {self.name}: the store holds no 3-D uint16 image "
                            "array (a HAL recording that received no frames looks like this).")
        paths = [p for p, _ in candidates]
        if array_path is None and prefer in paths:
            array_path = prefer
        if array_path is None:
            largest = max(candidates, key=lambda pa: int(np.prod(pa[1].shape)))[0]
            array_path = "data" if "data" in paths else largest
            if choose is not None and len(candidates) > 1:
                array_path = choose(candidates, array_path)
                if array_path is None:
                    raise OpenCancelled()
        if array_path not in paths:
            raise ZarrError(f"No image array {array_path!r} in {self.name}; found {paths}")
        self.array_path = array_path
        self.array = dict(candidates)[array_path]
        meta = ".zarray" if self.zarr_format == 2 else "zarr.json"
        self._meta_path = os.path.join(self.path, *[s for s in array_path.split("/") if s], meta)
        fill = self.array.fill_value
        self._fill = 0 if fill is None else fill

        self.n_frames, self.height, self.width = (int(s) for s in self.array.shape)
        self.dtype = np.dtype(self.array.dtype).newbyteorder("=")

        frame_bytes = max(1, self.width * self.height * self.dtype.itemsize)
        # A chunk spanning several frames is decoded once and kept as a block, so stepping
        # through it does not decode it again for every frame. At least two blocks are kept:
        # the planes of one position (e.g. the channels of a composite) may straddle a chunk
        # boundary, and stepping back and forth across it must not decode both again.
        c0 = int(self.array.chunks[0])
        self._block = c0 if 1 < c0 and c0 * frame_bytes <= MAX_BLOCK_BYTES else 1
        self._max_blocks = max(2, CACHE_BYTES // (frame_bytes * self._block))
        self._cache = OrderedDict()
        self._lock = threading.Lock()      # frames are read by several loader threads at once
        self._decoding = {}                # block -> lock held while it is decoded
        self._direct = self._direct_layout()
        written = getattr(self.array, "mtime_ns", None)     # (read here: no second request)
        if self._direct is None and isinstance(self.array, V2Array):    # its frames through zarr
            try:
                node = open_node(self.path)
                self.array = node if array_path == "" else node[array_path]
            except ZarrError:
                raise
            except Exception as e:         # (e.g. a codec zarr does not know: said as for the metadata)
                problem = _metadata_problem(self.path) or f"its metadata cannot be read ({e})"
                raise ZarrError(f"Cannot open {self.name}: {problem}") from e
        self._opened_ns = time.time_ns()
        self.cache_key = ("zarr", os.path.normcase(self.path), self.array_path,
                          written if written is not None else _mtime(self._meta_path),
                          self.n_frames, self.height, self.width)
        self.stale = False                 # the store was written again since it was opened
        self._check_inf()

    def check_changed(self):
        """Whether the array was written again since it was opened (its metadata file is
        new: HAL recorded to the same name again); from then on the movie is `stale` and its
        frames are never cached. A store that cannot be reached just now has not changed."""
        m = _mtime(self._meta_path)
        if m is not None and m != self.cache_key[3] and not self.stale:
            self.stale = True
            with self._lock:
                self._cache.clear()
        return self.stale

    def _check_inf(self):
        inf = os.path.splitext(self.path)[0] + ".inf"
        if not os.path.isfile(inf):
            return
        try:
            n_inf = int(parse_inf(inf)[0].get("number of frames", ""))
        except (ValueError, OSError):
            return
        if n_inf != self.n_frames:
            self.warnings.append(f"{os.path.basename(inf)} says {n_inf} frames; "
                                 f"the zarr array holds {self.n_frames} (using the zarr shape).")

    def _direct_layout(self):
        """HAL's layout (v2, one C-order chunk per frame, no filters) is read straight from the
        chunk files: zarr-python adds ~30 ms per frame and serialises part of the work."""
        read_here = isinstance(self.array, V2Array)      # (its store folder was listed: a folder)
        md = self.array if read_here else self.array.metadata
        if (md.zarr_format != 2 or tuple(md.chunks) != (1, self.height, self.width) or md.order != "C"
                or md.filters or not (read_here or os.path.isdir(self.path))):
            return None
        sep = md.dimension_separator or "."
        folder = os.path.join(self.path, *[s for s in self.array_path.split("/") if s])
        try:
            codec = get_codec(md.compressor) if read_here else md.compressor
        except (ValueError, KeyError, TypeError):     # a codec numcodecs does not know: zarr decides
            return None
        return folder, sep, codec, np.dtype(self.array.dtype)

    def _check_reachable(self):
        if not (os.path.isdir(self.path) and os.path.isfile(self._meta_path)):
            raise StoreGone(f"{self.name} is no longer reachable:\n{self.path}")

    def _read_direct(self, i):
        folder, sep, codec, disk = self._direct
        try:
            with open_shared(os.path.join(folder, *f"{i}{sep}0{sep}0".split("/"))) as f:
                buf = f.read()
                written = os.fstat(f.fileno()).st_mtime_ns
            if written > self._opened_ns:      # written after the open: a new recording?
                self.check_changed()
        except FileNotFoundError:
            # a missing chunk reads as fill_value, as in zarr; but a store that vanished
            # looks the same, so say so, and never keep it (the data shows once it is back)
            self._check_reachable()
            return np.full((self.height, self.width), self._fill, self.dtype), False
        out = np.empty((self.height, self.width), disk)
        if codec is None:
            if len(buf) != out.nbytes:
                raise ZarrError(f"chunk {i} holds {len(buf)} bytes, expected {out.nbytes}")
            out[...] = np.frombuffer(buf, disk).reshape(out.shape)
        else:
            if getattr(codec, "codec_id", None) == "blosc":
                # Blosc decodes as many bytes as the chunk's header says: a chunk cut short (an
                # interrupted write or copy) would be read past its end, which can crash the app
                size = int.from_bytes(buf[12:16], "little") if len(buf) >= 16 else None
                if size != len(buf):
                    raise ZarrError(f"chunk {i} is incomplete ({len(buf)} bytes"
                                    + (f" of {size})" if size else ")"))
            codec.decode(buf, out=out)
        return out.astype(self.dtype, copy=False), True

    def _read_block(self, b):
        if self._block == 1:
            return self._decode_block(b)
        with self._lock:
            gate = self._decoding.setdefault(b, threading.Lock())
        with gate:   # the frames of one chunk are often wanted at once: decode it once
            with self._lock:
                if b in self._cache:
                    self._cache.move_to_end(b)
                    return self._cache[b], True
            try:
                return self._decode_block(b)
            finally:
                with self._lock:
                    self._decoding.pop(b, None)

    def _decode_block(self, b):
        data = np.asarray(self.array[b * self._block:(b + 1) * self._block])
        data = data.astype(data.dtype.newbyteorder("="), copy=False)
        if not np.any(data != self._fill):
            # zarr reads a missing chunk as fill_value, and so it reads every chunk of a
            # store that vanished (NAS dropped, folder moved). Tell the two apart, and never
            # cache such a block, so that the real data shows once the store is back.
            self._check_reachable()
            return data, False
        if self._block > 1:
            with self._lock:
                self._cache[b] = data
                while len(self._cache) > self._max_blocks:
                    self._cache.popitem(last=False)
        return data, True

    def read_frame(self, i):
        """(plane, cacheable); thread-safe. Nothing read once the movie is stale is kept."""
        if not 0 <= i < self.n_frames:
            raise IndexError(f"frame {i} out of range (0..{self.n_frames - 1})")
        if self._direct is not None:
            plane, cacheable = self._read_direct(i)
            return plane, cacheable and not self.stale
        b, k = divmod(i, self._block)
        block, cacheable = self._read_block(b)
        # a copy, so that a plane kept on screen does not keep its whole block alive
        return (block[k].copy() if self._block > 1 else block[k]), cacheable and not self.stale

    def frame(self, i):
        return self.read_frame(i)[0]

    def close(self):
        with self._lock:
            self._cache.clear()   # the array stays: a loader thread may still be reading

    def describe(self):
        where = f"array '{self.array_path}'" if self.array_path else "root array"
        return f"zarr v{self.zarr_format}, {where}"


def _mtime(path):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None
