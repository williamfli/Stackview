"""The last listing of each folder the Files dock listed, kept across sessions in
listings3.json in the settings folder (names and kinds only, and the folder's modification
time then: browse.folder_stamp), so that a folder on a slow share shows at once when
StackView starts or the folder is expanded; when its modification time is still the same,
its entries are too, and it needs no new listing. The MAX_FOLDERS folders listed last are kept:
enough for whole experiments (the Files dock lists every round of an experiment it shows),
e.g. 20 experiments of 100 rounds.

Several StackView windows may write the file: each save merges with what is in it (the
newer listing of a folder wins) and replaces it atomically, one window at a time (a named
mutex held from the read to the replace, on the saving thread: two windows saving at once
would each write what it read before the other's replace, losing the other's listings); a
listing the file lacks leaves the window's memory only when it is older than every one kept
(MAX_FOLDERS: dropped for its age, not because another window's save missed it). A corrupt
or foreign file is ignored (and replaced at the next save). The StackView before this one
kept VERSION 2 in listings.json, which it still writes (one may run beside this one) and
ignores any other version in: so this one never writes that file, and reads it once, when
listings3.json does not exist yet, as its starting content (its listings then are not lost;
they are kept as they are, without runs: a VERSION 2 listing is a VERSION 3 one without
runs, as no name holds '*', and the folder's next listing replaces it; packing ~300 of them
anew at the first save would hold Python's lock, the window's too, for ~0.25 s).

The file may hold ~600 000 names (2000 rounds of 210-300 FOVs): each folder's listing is one
string (kind letter and name, '/'-separated: '/' is in no file name), which JSON reads and
writes ~20 times faster than a list per name, and a run of names numbered one after the other
(Conv_zscan_000.dax ... Conv_zscan_299.dax: a round) is one item, 'xConv_zscan_*000*299*.dax'
('*' is in no file name either): 2000 rounds take ~0.5 MB instead of ~11 MB (VERSION 2: its
listings have no runs), read in ~12 ms and saved in ~10 ms on the lab PC (VERSION 2's ~11 MB:
~50 ms to read, holding Python's lock, the window's too). It is only read again when another
window wrote it since, so a save on its background thread never holds the lock for long.

The window reads the file on a thread once it is drawn (load_soon): reading it must not
delay the window's first paint. Until it is read, anything asking the cache waits for it."""
import json
import os
import re
import threading
import time

from .browse import DAX, DIR, TIFF, ZARR, path_key
from .presets import config_dir

FILE = "listings3.json"
OLD_FILE = "listings.json"      # the StackView before this one's (VERSION 2): read once, never written
FORMAT = "stackview-listings"
VERSION = 3
READ_VERSIONS = (2, 3)          # 2: the same without runs
MAX_FOLDERS = 2000
MAX_ITEMS = 20000               # a larger folder is not kept
MIN_RUN = 3                     # names numbered one after the other packed as one run, from this many
LOCK_WAIT_S = 2.0               # a save waits this long at most for another window's (then saves anyway)
_CODE = {DIR: "d", DAX: "x", ZARR: "z", TIFF: "t"}      # (a StackView without "t" takes such a listing as not kept)
_KIND = {c: k for k, c in _CODE.items()}
_NUMBERED = re.compile(r"^(.*?)(\d+)(\D*)$")     # prefix, the last number, the rest (Conv_zscan_ 007 .dax)


def _numbered(name):
    """(prefix, number, width, rest) of a name ending in a number (and a non-digit rest), or None."""
    m = _NUMBERED.match(name)
    return None if m is None else (m.group(1), int(m.group(2)), len(m.group(2)), m.group(3))


def pack(items):
    """[(name, kind)] as one string, or None if a name cannot be kept."""
    if any(not n or "/" in n or "*" in n or k not in _CODE for n, k in items):
        return None
    out, i, n = [], 0, len(items)
    while i < n:
        name, kind = items[i]
        num = _numbered(name)
        j = i + 1
        if num is not None:     # the run of names after it: same kind, prefix, width and rest, number + 1 each
            pre, first, width, rest = num
            while j < n and items[j][1] == kind and _numbered(items[j][0]) == (pre, first + j - i, width, rest):
                j += 1
        if j - i >= MIN_RUN:
            last = str(first + j - i - 1).zfill(width)
            out.append(f"{_CODE[kind]}{pre}*{str(first).zfill(width)}*{last}*{rest}")
            i = j
        else:
            out.append(_CODE[kind] + name)
            i += 1
    return "/".join(out)


def unpack(text):
    """[(name, kind)] of a packed listing, or None if it is not one."""
    if not text:
        return []
    out = []
    for s in text.split("/"):
        kind = _KIND.get(s[:1])
        if kind is None or len(s) < 2:
            return None
        if "*" not in s:
            out.append((s[1:], kind))
            continue
        parts = s[1:].split("*")            # a run: prefix, first, last (both zero-padded alike), rest
        if len(parts) != 4 or not (parts[1].isdigit() and parts[2].isdigit() and len(parts[1]) == len(parts[2])):
            return None
        pre, first, last, rest = parts
        a, b, width = int(first), int(last), len(first)
        if not 0 <= b - a < MAX_ITEMS:
            return None
        out.extend((f"{pre}{str(k).zfill(width)}{rest}", kind) for k in range(a, b + 1))
    return out


def _entries(data):
    """{key: (path, time, packed items, stamp or None)} of a file's contents (a VERSION 2
    listing as it is: see the module docstring); invalid entries are left out (a listing that
    cannot be unpacked is dropped when it is asked for)."""
    out = {}
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("version") not in READ_VERSIONS:
        return out
    folders = data.get("folders")
    for key, e in (folders.items() if isinstance(folders, dict) else ()):
        try:
            path, when, items, stamp = e["path"], float(e["time"]), e["items"], e.get("stamp")
            if isinstance(path, str) and isinstance(items, str) and path_key(path) == key:
                out[key] = (path, when, items, stamp if type(stamp) is int else None)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _file_lock(path):
    """A named mutex for the file, shared by the user's StackView processes (Windows; None
    elsewhere or if it cannot be made), as the gate's mutexes (jobs)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        import hashlib            # (OpenSSL's DLL: imported on the saving thread)
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateMutexW.restype = ctypes.c_void_p
        k.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
        k.WaitForSingleObject.restype = ctypes.c_uint32
        k.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        k.ReleaseMutex.argtypes = (ctypes.c_void_p,)
        name = hashlib.sha256(os.path.normcase(os.path.abspath(path)).encode()).hexdigest()[:24]
        h = k.CreateMutexW(None, False, f"Local\\stackview-listings-{name}")
        return (k, h) if h else None
    except (OSError, AttributeError):
        return None


def _stamp(path):
    """What tells whether the file was replaced since: (file id, size, modification time)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


class ListingCache:
    def __init__(self, directory=None, load=True):
        """load False: the file is read by load() or load_soon(), or when first needed."""
        self.path = os.path.join(directory or config_dir(), FILE)
        self.old_path = os.path.join(os.path.dirname(self.path), OLD_FILE)
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()      # held while the file is read (load)
        self._loaded = False
        self._changed = set()           # keys listed since the last save
        self._saving = None             # the thread saving, if any
        self._again = False
        self._file, self._seen = {}, None         # what the file holds, and its stamp then
        self._mutex = False             # (kernel32, handle) of the file's named mutex (_file_lock), once made
        self._d = {}                    # key -> (path, time, packed items, stamp)
        if load:
            self.load()

    def load(self):
        """Read the file, unless it was read (on any thread; another thread reading it is
        waited for)."""
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            file, seen = self._read()
            with self._lock:
                self._file, self._seen = file, seen
                self._d = dict(file)
                self._loaded = True

    def load_soon(self, done=None):
        """load() on a background thread, then done() (on that thread)."""
        def run():
            self.load()
            if done is not None:
                done()
        threading.Thread(target=run, daemon=True, name="stackview-listings-load").start()

    def _read(self):
        """({key: entry} of the file, its stamp); while the file does not exist, those of the
        previous StackView's file (OLD_FILE), its stamp None."""
        stamp = _stamp(self.path)
        try:
            with open(self.path, encoding="utf-8") as f:
                return _entries(json.loads(f.read())), stamp
        except FileNotFoundError:
            pass
        except Exception:               # unreadable, not JSON, too deep, ...
            return {}, stamp
        try:
            with open(self.old_path, encoding="utf-8") as f:
                return _entries(json.loads(f.read())), stamp
        except Exception:
            return {}, stamp

    def get(self, path):
        """[(name, kind)] of the folder's last listing, or None."""
        self.load()
        with self._lock:
            e = self._d.get(path_key(path))
        return None if e is None else unpack(e[2])

    def stamp(self, path):
        """The folder's modification time when its last listing was made (None: unknown)."""
        self.load()
        with self._lock:
            e = self._d.get(path_key(path))
        return None if e is None else e[3]

    def has(self, path):
        """Whether the folder's last listing is kept (get() would not be None, unless it is damaged)."""
        self.load()
        with self._lock:
            return path_key(path) in self._d

    def kinds(self, path):
        """The kinds (DIR, DAX, ZARR) of the entries of the folder's last listing kept (an empty
        set for an empty folder), or None if none is kept; without unpacking it."""
        self.load()
        with self._lock:
            e = self._d.get(path_key(path))
        if e is None:
            return None
        return {k for k in (_KIND.get(s[:1]) for s in e[2].split("/") if s) if k is not None}

    def touch(self, path, stamp):
        """The folder was found unchanged (its modification time `stamp`, that of its listing
        kept): it counts as listed now, so it stays among the folders kept."""
        key = path_key(path)
        self.load()
        with self._lock:
            old = self._d.get(key)
            if old is None or old[3] != stamp:
                return
            self._d[key] = (old[0], time.time(), old[2], stamp)
            if time.time() - old[1] > 3600:
                self._changed.add(key)

    def put(self, path, items, stamp=None):
        """The folder's listing, and its modification time (browse.folder_stamp) taken just
        before it was made (None: unknown)."""
        if len(items) > MAX_ITEMS:
            return
        packed = pack(items)
        if packed is None:
            return
        key = path_key(path)
        self.load()
        with self._lock:
            old = self._d.get(key)
            self._d[key] = (path, time.time(), packed, stamp)
            if old is None or old[2] != packed or old[3] != stamp or time.time() - old[1] > 3600:
                self._changed.add(key)

    def save(self):
        """Merge the folders listed since the last save into the file (atomic replace), the
        other windows' saves waited for (the file's mutex). Returns False if it could not be
        written."""
        with self._lock:
            if not self._changed:
                return True
            mine = {k: self._d[k] for k in self._changed}
            self._changed = set()
        if self._mutex is False:
            self._mutex = _file_lock(self.path)
        held = False
        if self._mutex is not None:
            k, h = self._mutex
            held = k.WaitForSingleObject(h, int(LOCK_WAIT_S * 1000)) in (0, 0x80)    # (0x80: its holder ended)
        try:
            return self._merge(mine)
        finally:
            if held:
                self._mutex[0].ReleaseMutex(self._mutex[1])

    def _merge(self, mine):
        """save() once the file is the window's: read (if another window wrote it), merged, written."""
        if _stamp(self.path) == self._seen:          # nobody wrote it since: no need to read it
            merged = dict(self._file)
        else:
            merged = self._read()[0]
        merged.update({k: e for k, e in mine.items() if k not in merged or merged[k][1] <= e[1]})
        keep = dict(sorted(merged.items(), key=lambda kv: kv[1][1])[-MAX_FOLDERS:])
        folders = {}
        for k, (p, t, items, stamp) in keep.items():
            folders[k] = {"path": p, "time": t, "items": items}
            if stamp is not None:
                folders[k]["stamp"] = stamp
        text = json.dumps({"format": FORMAT, "version": VERSION, "folders": folders}, separators=(",", ":"))
        tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            stamp = _stamp(tmp)                      # a rename keeps it
            for attempt in range(5):        # another window may be reading or replacing it
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass
            with self._lock:
                self._changed |= set(mine)
            return False
        self._file, self._seen = keep, stamp
        if len(keep) >= MAX_FOLDERS:    # the folders dropped from the file for their age leave memory too
            oldest = min(e[1] for e in keep.values())
            with self._lock:
                for k in [k for k, e in self._d.items() if k not in keep and k not in self._changed and e[1] < oldest]:
                    del self._d[k]
        return True

    def save_soon(self):
        """save() on a background thread (never on the UI thread)."""
        with self._lock:
            if self._saving is not None:
                self._again = True
                return
            self._saving = t = threading.Thread(target=self._save_loop, daemon=True, name="stackview-listings")
        t.start()

    def _save_loop(self):
        while True:
            self.save()
            with self._lock:
                if not self._again:
                    self._saving = None
                    return
                self._again = False

    def flush(self):
        """Save now (at exit), after a save running in the background."""
        t = self._saving
        if t is not None:
            t.join(2.0)
        self.save()
