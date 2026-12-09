r"""Folder listing for the file browser: folders and movies (*.dax files, *.zarr folders)
only, in natural order. One listing per folder (FindFirstFileExW, or os.scandir: LISTER);
file contents are never read, and on Windows an entry carries the file attributes, so
nothing is stat'ed per entry.

Experiments (is_experiment): HAL's layout is <share>\<YYYYMMDD_project>\Experiments\<round>\
<movie>; an Experiments folder holds the rounds of a project (H11C12, H1U2, ...), each round
the FOVs of one round of imaging. The Files dock lists every round of an experiment it shows
(ui_browser), so that moving through its rounds needs no listing. An experiment is told by
its listing, not by any name of a share or project: a folder of sub-folders only (no movie
in it: a round holds movies), not too many, one of which is named as HAL names rounds; or,
by what is known of its sub-folders (listed, or in the listing cache), at least two of them
hold movies, at least half of those known do, none known holds sub-folders only, and none is
named Experiments (HAL's own name of a project's folder of rounds). So a share root (projects:
folders of folders) and a project (its Experiments folder, analysis folders) are not
experiments, nor are they when a folder of movies sits among their sub-folders (beads beside
Experiments, a test folder in a share root, analysis outputs saved as .zarr)."""
import ctypes
import functools
import ntpath
import os
import re
import stat
import sys

DIR, DAX, ZARR, TIFF = "dir", "dax", "zarr", "tiff"
MOVIES = (DAX, ZARR, TIFF)
MOVIE_SUFFIXES = (".dax", ".zarr", ".inf", ".tif", ".tiff")     # paths that name a movie
_HIDDEN = stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM if hasattr(stat, "FILE_ATTRIBUTE_HIDDEN") else 0
_SKIP_PREFIX = (".", "$", "@", "#")     # dot files, $RECYCLE.BIN, NAS folders (@eaDir, #recycle)
_DIGITS = re.compile(r"(\d+)")
LISTER = "find"                # how folders are listed: "find" (FindFirstFileExW without short names, in
#                                large fetches) or "scandir"; the same entries and kinds (tests, and the lab NAS),
#                                as quick there (cold dax rounds: a median of 1125 ms each, 2026-10-27; "find"
#                                was ahead on 2026-10-26, 564 against 634 ms): kept
ROUND_NAME = re.compile(r"H\d+[A-Za-z]\d+")      # HAL's round folders: H11C12, H1U2 (the whole name)
EXPERIMENT_MAX = 500           # a folder of more sub-folders is not taken for an experiment (all would be listed)
EXPERIMENT_MOVIES = 2          # ... nor one whose rounds are not named as HAL's, unless this many are known to
#                                hold movies (one folder of movies among folders says little: beads, a test)
_DIRECTORY, _REPARSE, _SYMLINK_TAG = 0x10, 0x400, 0xA000000C    # FILE_ATTRIBUTE_*, IO_REPARSE_TAG_SYMLINK
_NO_MORE_FILES = 18


def natural_key(name):
    """H2C3 < H10C11, Conv_zscan_2 < Conv_zscan_10; case-insensitive; ties by the name."""
    parts = _DIGITS.split(name.casefold())
    parts[1::2] = [int(p) for p in parts[1::2]]
    return parts, name


def entry_kind(entry):
    """DIR, DAX or ZARR for an os.DirEntry the browser shows, else None."""
    name = entry.name
    if name.startswith(_SKIP_PREFIX):
        return None
    low = name.lower()
    try:
        if entry.is_dir():
            kind = ZARR if low.endswith(".zarr") else DIR
        elif low.endswith(".dax"):
            kind = DAX
        elif low.endswith((".tif", ".tiff")):
            kind = TIFF
        else:
            return None
        if _HIDDEN and entry.stat(follow_symlinks=False).st_file_attributes & _HIDDEN:
            return None
    except OSError:               # vanished meanwhile, broken link
        return None
    return kind


def list_folder(path):
    """[(name, kind)]: folders first, then movies, each in natural order. Raises OSError."""
    found = _find_entries(path) if LISTER == "find" else None
    if found is not None:
        items = [(name, k) for name, attrs, tag in found if (k := _kind(path, name, attrs, tag)) is not None]
    else:                           # (also any folder FindFirstFileExW cannot list: the same error then)
        with os.scandir(path) as it:
            items = [(e.name, k) for e in it if (k := entry_kind(e)) is not None]
    items.sort(key=lambda item: (item[1] != DIR, natural_key(item[0])))
    return items


def _kind(folder, name, attrs, tag):
    """entry_kind of an entry FindFirstFileExW found (its attributes and reparse tag), as
    os.scandir's entry has it: a symbolic link is followed to tell a folder (its target, one
    stat: as DirEntry.is_dir does), a junction is a folder."""
    if name.startswith(_SKIP_PREFIX) or (_HIDDEN and attrs & _HIDDEN):
        return None
    low = name.lower()
    is_dir = bool(attrs & _DIRECTORY)
    if attrs & _REPARSE and tag == _SYMLINK_TAG:
        is_dir = os.path.isdir(os.path.join(folder, name))
    if is_dir:
        return ZARR if low.endswith(".zarr") else DIR
    return DAX if low.endswith(".dax") else TIFF if low.endswith((".tif", ".tiff")) else None


@functools.lru_cache(maxsize=1)
def _find_api():
    """(WIN32_FIND_DATAW, FindFirstFileExW, FindNextFileW, FindClose, INVALID_HANDLE_VALUE)."""
    from ctypes import wintypes

    class FindData(ctypes.Structure):
        _fields_ = [("dwFileAttributes", wintypes.DWORD), ("ftCreationTime", wintypes.FILETIME),
                    ("ftLastAccessTime", wintypes.FILETIME), ("ftLastWriteTime", wintypes.FILETIME),
                    ("nFileSizeHigh", wintypes.DWORD), ("nFileSizeLow", wintypes.DWORD),
                    ("dwReserved0", wintypes.DWORD), ("dwReserved1", wintypes.DWORD),
                    ("cFileName", wintypes.WCHAR * 260), ("cAlternateFileName", wintypes.WCHAR * 14)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    first, nxt, close = k.FindFirstFileExW, k.FindNextFileW, k.FindClose
    first.argtypes = (wintypes.LPCWSTR, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    first.restype = ctypes.c_void_p
    nxt.argtypes, nxt.restype = (ctypes.c_void_p, ctypes.c_void_p), wintypes.BOOL
    close.argtypes = (ctypes.c_void_p,)
    return FindData, first, nxt, close, ctypes.c_void_p(-1).value


def _find_entries(path):
    """[(name, attributes, reparse tag)] of a folder's entries by FindFirstFileExW (basic
    information: no short names; large fetches), or None when it cannot list the folder (an
    error, a path too long for it, not Windows): os.scandir lists it then, and raises its error."""
    if sys.platform != "win32" or not path or len(path) > 240:
        return None
    try:
        FindData, first, nxt, close, invalid = _find_api()
    except (AttributeError, OSError):
        return None
    data = FindData()
    ref = ctypes.byref(data)
    h = first(path.rstrip("\\/") + "\\*", 1, ref, 0, None, 2)     # FindExInfoBasic, FIND_FIRST_EX_LARGE_FETCH
    if h is None or h == invalid:
        return None
    out = []
    add = out.append
    try:
        while True:
            add((data.cFileName, data.dwFileAttributes, data.dwReserved0))
            if not nxt(h, ref):
                break
        if ctypes.get_last_error() != _NO_MORE_FILES:
            return None
    finally:
        close(h)
    return [e for e in out if e[0] not in (".", "..")]


def is_round_name(name):
    """Whether a folder is named as HAL names its rounds (H11C12, H1U2)."""
    return ROUND_NAME.fullmatch(name) is not None


def is_experiment(items, known=lambda name: None):
    """Whether a folder listing [(name, kind)] is an experiment's (see the module docstring):
    sub-folders only, at most EXPERIMENT_MAX, one of them named as a round; else by what is
    known of them (known(name): the kinds of the entries of that sub-folder, from a listing
    of it or the listing cache, or None), EXPERIMENT_MOVIES of them at least holding movies,
    at least half of those known, none known holding sub-folders only, none named
    Experiments."""
    if not items or len(items) > EXPERIMENT_MAX or any(k != DIR for _, k in items):
        return False
    if any(is_round_name(n) for n, _ in items):
        return True
    if any(n.casefold() == "experiments" for n, _ in items):
        return False                  # a project (HAL's folder of its rounds, beside others)
    seen = [kinds for kinds in (known(n) for n, _ in items) if kinds is not None]
    if any(kinds and all(k == DIR for k in kinds) for kinds in seen):
        return False                  # a folder of folders in it (a project's, a share root's)
    movies = sum(any(k in MOVIES for k in kinds) for kinds in seen)
    return movies >= EXPERIMENT_MOVIES and 2 * movies >= len(seen)


def experiment_name(path):
    r"""What an experiment is called: its project's name (the folder above it) for a folder
    named Experiments (...\20261022_RPE1_hrct_full_3nM\Experiments), else its own name."""
    p = canon(path)
    name = ntpath.basename(p.rstrip("\\")) or p
    up = parent_dir(p) if name.casefold() == "experiments" else None
    return (ntpath.basename(up.rstrip("\\")) or name) if up else name


def folder_stamp(path):
    """What tells whether a folder's entries changed since: its modification time (ns), which
    a file created, deleted or renamed in it changes (NTFS, and the NAS's file system). One
    quick request on a share (2-4 ms on the lab NAS), unlike a listing (a round folder: ~2 s
    for a zarr round, ~1 s for a dax round, the first time). Raises OSError."""
    return os.stat(path).st_mtime_ns


def norm_path(text):
    r"""A typed or pasted path as an absolute Windows path, or None. Quotes from
    Explorer's 'Copy as path' and surrounding spaces are dropped; / becomes \; 'D:' is
    the drive root. Pure string work: nothing is accessed (safe for \\server paths)."""
    p = text.strip().strip('"').strip()
    if not p or "\0" in p:
        return None
    p = ntpath.normpath(p)
    if len(p) == 2 and p[1] == ":" and p[0].isalpha():
        p += "\\"
    if not ntpath.isabs(p) or (p.startswith("\\\\") and "\\" not in p[2:].rstrip("\\")):
        return None               # relative, drive-relative (D:foo) or a bare \\server
    return canon(p)


def path_key(path):
    r"""Comparison key: case-insensitive, \ separators, a trailing \ only at a root."""
    return ntpath.normcase(canon(path))


def canon(path):
    r"""normpath, with a trailing \ at a drive or share root (D:\, \\server\share\)."""
    p = ntpath.normpath(path)
    return p + "\\" if _is_root(p) and not p.endswith("\\") else p


def is_within(path, root):
    """path is root or lies below it (lexically)."""
    p, r = path_key(path), path_key(root)
    return p == r or p.startswith(r if r.endswith("\\") else r + "\\")


def relative_parts(path, root):
    """Components of path below root (path must be within root)."""
    p, r = canon(path), canon(root)
    rest = p[len(r):].strip("\\")
    return rest.split("\\") if rest else []


def parent_dir(path):
    r"""The folder above `path`, or None at a drive root or \\server\share root."""
    p = canon(path)
    up = canon(ntpath.dirname(p))
    return None if path_key(up) == path_key(p) else up


def _is_root(p):
    drive, rest = ntpath.splitdrive(p)
    return rest in ("", "\\", "/")


def is_network(path):
    r"""Whether `path` is on a network share: \\server\share\..., or a drive letter mapped
    to one. Pure string work for a UNC path; a drive letter asks Windows once."""
    drive = ntpath.splitdrive(path)[0]
    if drive.startswith(("\\\\?\\", "\\\\.\\")):            # \\?\C:\... or \\?\UNC\server\share
        return drive[4:].upper().startswith("UNC")
    if drive.startswith(("\\\\", "//")):
        return True
    return _remote_drive(drive.upper())


@functools.lru_cache(maxsize=32)
def _remote_drive(drive):
    if sys.platform != "win32" or len(drive) != 2 or drive[1] != ":":
        return False
    try:
        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4      # DRIVE_REMOTE
    except (AttributeError, OSError):
        return False


def default_root(movie_path):
    r"""The folder the browser shows for a movie opened from elsewhere: its grandparent
    (...\Experiments for ...\Experiments\H1C2\Conv_zscan_000.zarr), never above a drive
    or share root."""
    folder = canon(ntpath.dirname(ntpath.normpath(movie_path)))
    return parent_dir(folder) or folder


def _round_like(folder):
    """Whether a folder of movies is a round of an experiment by its place: named as HAL
    names rounds, or in a folder named Experiments."""
    p = canon(folder)
    up = parent_dir(p)
    return bool(is_round_name(ntpath.basename(p.rstrip("\\")))
                or (up and ntpath.basename(up.rstrip("\\")).casefold() == "experiments"))


def movie_root(movie_path):
    r"""The folder to show for a movie dropped on the Files dock, to move through what it
    belongs to: the experiment (the folder of its rounds) for a movie of a round
    (...\Experiments\H1C2\Conv_zscan_000.zarr), else the movie's own folder (its
    neighbours). Never above a drive or share root."""
    folder = canon(ntpath.dirname(ntpath.normpath(movie_path)))
    return (parent_dir(folder) or folder) if _round_like(folder) else folder


def place(path, is_store=lambda p: None, is_merfish=lambda p: False, lister=None):
    r"""Where something dropped on the Files dock belongs: {"kind", "root", "open", "select"}.
    root: the folder the dock shows, the level from which what was dropped is best moved
    through; open: the movie (or MERlin output folder) to open, or None; select: a folder to
    select and expand in the dock, or None.

        a movie (.dax, .inf, .tif, a zarr store or a file in one)   kind "movie": opened; root movie_root()
        a MERlin output folder                                      kind "merfish": opened; root: the folder above
        a round (a folder of movies)       kind "round": its first movie opened; root: the folder of the rounds
        an experiment (a folder of rounds) kind "experiment": root: itself
        a project (it holds Experiments)   kind "project": root: its Experiments folder
        any other folder                   kind "folder": root: itself
        any other file                     kind "file": root: its folder (nothing opened)

    is_store(path) -> the zarr store's root or None (io_zarr.find_store_root); is_merfish(path)
    (merfish.is_experiment). Reads the folder's listing (one listing; a few quick requests
    besides): run it off the UI thread. Raises OSError when the path cannot be reached."""
    lister = lister or list_folder
    p = canon(os.path.abspath(path))
    low = p.lower()
    if not os.path.isdir(p):
        if not os.path.exists(p):
            raise FileNotFoundError(2, "No such file or folder", p)
        store = is_store(p)
        if store:                      # a chunk or metadata file of a store
            return {"kind": "movie", "root": movie_root(store), "open": p, "select": None}
        if low.endswith(MOVIE_SUFFIXES):
            return {"kind": "movie", "root": movie_root(p), "open": p, "select": None}
        return {"kind": "file", "root": parent_dir(p) or p, "open": None, "select": None}
    store = is_store(p)
    if store:
        return {"kind": "movie", "root": movie_root(store), "open": p, "select": None}
    if is_merfish(p):
        return {"kind": "merfish", "root": parent_dir(p) or p, "open": p, "select": p}
    items = lister(p)
    movies = [n for n, k in items if k in MOVIES]
    if movies:                         # a round: its first movie (FOV 0), the rounds beside it listed
        up = parent_dir(p)
        root = up if up and _round_like(p) else p
        return {"kind": "round", "root": root, "open": ntpath.join(p, movies[0]), "select": None}
    names = [n for n, _ in items]
    if any(is_round_name(n) for n in names) or ntpath.basename(p.rstrip("\\")).casefold() == "experiments":
        return {"kind": "experiment", "root": p, "open": None, "select": None}
    exp = next((n for n in names if n.casefold() == "experiments"), None)
    if exp is not None:
        return {"kind": "project", "root": canon(ntpath.join(p, exp)), "open": None, "select": None}
    return {"kind": "folder", "root": p, "open": None, "select": None}
