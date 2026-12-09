r"""`stackctl find`: loose words ("FOV 9 of H11C12 in the hrct_h1 project") to movie paths,
without the app. The lab NAS keeps <share>\<YYYYMMDD_project>\Experiments\<round>\
Conv_zscan_NNN.zarr (or .dax); a round folder holds ~1270 entries (a dax round), which the
NAS takes ~1 s to list the first time (a zarr round of ~210 stores: ~2 s; warm: 27-80 ms),
answering nothing else meanwhile. So only the share roots and the matching projects'
Experiments folders are listed (a few ms each), and a FOV is found by its path; a round
folder is listed only when that name is not there, and only the one round folder in question.

Words: a project word is matched case-insensitively against the project folder names
(whole or part, e.g. "hrct_h1", "RPE1 3nM", a date 20261022 or 2026-10-22); a round is
its folder name (H11C12, H0U1), "H11" (H11C12, H11U12, ...; a project word only if a
project name has the part H11 itself) or "round 11" (H11C12 or H10C11: both are offered);
a FOV is "FOV 9", "fov9", "#9", "Conv_zscan_009", or a bare number. A bare number that,
joined to the word beside it, is (the start of) a part of a project name belongs to that
word ("3 nM" -> 3nm, "sample 7" -> sample7); a bare number beside a project word is only
read as the FOV with a note, never as a certain match. "NAS 6" (nas6, Lab_NAS_6, share
6) searches only the root of that share, "zarr" or "dax" only movies of that format; words
about how to show the movie ("in color", "grayscale", "channel 647", "all colours", "middle
z", "z 30") are left out with a note naming the open option; any other word no project name
has is left out (with a note) when others are not, and the match is then never certain.
Several matches are all returned: a guess is never presented as certain.
"""
import ntpath
import os
import re
import threading
import time

from .browse import natural_key
from .jobs import location

DEFAULT_ROOTS = ()             # no share is built in: settings.json's "find_roots" or --roots name them
NO_ROOTS = ("no folders to search: list your shares in settings.json as \"find_roots\" "
            "(e.g. [\"\\\\\\\\server\\\\share\"]) or give --roots")
PREFIX = "Conv_zscan_"
LIST_TIMEOUT_S = 20.0          # a share that does not answer is reported after this
PER_SHARE = 2                  # listings and path checks running at once on one share
MAX_PROJECTS = 8               # projects whose rounds are looked at (the best matches)
MAX_PAIRS = 16                 # (project, round) pairs whose FOV path is checked
MAX_SHOWN = 40                 # candidates returned at most
STOP = {"open", "show", "view", "load", "display", "please", "the", "a", "an", "of", "in", "at", "from", "for",
        "and", "to", "on", "me", "project", "projects", "experiment", "experiments", "movie", "file", "folder",
        "share", "data", "dataset", "fovs", "movies", "files", "image", "images", "stack", "stacks", "with", "only", "just", "nas",
        "showing", "shown", "shows", "displaying", "displayed", "viewing", "using"}
FOV_WORDS = {"fov", "field", "position", "pos", "#"}
ROUND_WORDS = {"round", "rnd", "hyb", "cycle"}
POSITION_WORDS = {"z": "z", "slice": "z", "t": "t"}
CHANNEL_WORDS = {"channel", "channels", "ch", "chan"}
# how to show the movie, not which one ("in color", "647 only", "middle z"): when no project name
# has the word as a part, it is left out with a note naming the open option, the match staying certain
_MODE = {"--mode color": ("color", "colour", "colored", "coloured"),
         "--mode composite": ("colors", "colours", "composite", "merged", "merge", "overlay", "tricolor",
                              "tricolour", "multicolor", "multicolour"),
         "--mode grayscale": ("gray", "grey", "grayscale", "greyscale", "mono", "monochrome", "bw"),
         "--channel C": ("channel", "ch", "chan", "red", "green", "blue", "cyan", "magenta", "yellow", "wavelength",
                         "far-red", "farred"),
         "--channels C,C": ("channels",),
         "--z N": ("z", "slice", "plane", "middle")}
VIEW_WORDS = {w: option for option, words in _MODE.items() for w in words}
VIEW_FILLER = {"all", "one", "single", "each", "every", "time", "both", "three", "far"}   # "all colours", "far red"
ALL_WORDS = {"all", "every", "both", "three"}   # "all channels": --mode composite (every channel drawn)
MAX_CHANNELS = 8               # "N channels" with N up to this is a count ("all 3 channels"), not channel N
_NM = re.compile(r"^(\d+)nm$")                              # 647nm: a channel's wavelength
_ROUND = re.compile(r"^h(\d+)([a-z]+)(\d+)$", re.I)       # H11C12, H0U1
_HPREFIX = re.compile(r"^h(\d+)$", re.I)                   # H11: a round prefix (or a project word)
_FOVNUM = re.compile(r"^#?(\d+)(?:\.(zarr|dax))?$", re.I)
_FOVWORD = re.compile(r"^(?:fov|field|pos)[_#-]?(\d+)$", re.I)
_CONV = re.compile(r"^conv_zscan_(\d+)(?:\.(?:zarr|dax|inf))?$", re.I)
_DATE = re.compile(r"^(19|20)\d{6}$")
_ISO_DATE = re.compile(r"^((?:19|20)\d\d)[-_./](\d\d)[-_./](\d\d)$")
_PROJECT = re.compile(r"^\d{8}_")
_NAS = re.compile(r"^(?:[a-z]+[_-])?nas[_-]?(\d+)$", re.I)      # nas6, NAS_6, Lab_NAS_6 (any share name ending so)
_ROOT_NAS = re.compile(r"nas[_\-\s]*0*(\d+)$", re.I)                # the share of a root: ...\Lab_NAS_6
FORMATS = ("zarr", "dax")
_SKIP = (".", "#", "@", "$")


class Query:
    def __init__(self):
        self.words = []          # project words
        self.word_at = {}        # token index -> index in words (a bare number may join its neighbour)
        self.hwords = []         # "H11": a project word if a project has it, else a round prefix
        self.rounds = []         # round folder names (casefolded)
        self.numbers = []        # "round 11"
        self.bare = []           # (token index, text) of bare numbers: see settle_numbers
        self.fov = None          # given by a FOV word (or, once settled, a bare number)
        self.fov_unsure = False  # a bare number beside a project word was taken as the FOV
        self.shares = []         # "NAS 6": search only that share's root
        self.formats = set()     # "zarr", "dax": only movies of that format
        self.dropped = []        # words no project name has, left out (the match is then not certain)
        self.view = []           # words about how to show the movie, left out (the match stays certain)
        self.problems = []
        self.notes = []

    def as_dict(self):
        return {"project": self.words + self.hwords, "round": self.rounds + [f"H{n}" for n in self.hwords_n()]
                + [f"round {n}" for n in self.numbers], "fov": self.fov, "share": [f"NAS {n}" for n in self.shares],
                "format": self.ext(), "view": self.view}

    def ext(self):
        """The movie format asked for ("zarr" or "dax"), or None (either)."""
        return next(iter(self.formats)) if len(self.formats) == 1 else None

    def hwords_n(self):
        return [int(_HPREFIX.match(h).group(1)) for h in self.hwords]


def parse(words):
    """The Query of a list of loose words."""
    q = Query()
    tokens = [t.strip("\"'()[]{}.") for t in re.split(r"[\s,;]+", " ".join(words)) if t.strip()]
    tokens = [t for t in tokens if t]
    i = 0

    def set_fov(n):
        if q.fov is not None and q.fov != n:
            q.problems.append(f"two FOV numbers: {q.fov} and {n}")
        q.fov = n
    while i < len(tokens):
        t, low = tokens[i], tokens[i].casefold()
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if low.startswith("#") and low[1:].isdigit():
            set_fov(int(low[1:]))
        elif low in FOV_WORDS and (m := _FOVNUM.match(nxt)):     # FOV 9, fov #9, FOV 9.zarr
            set_fov(int(m.group(1)))
            if m.group(2):
                q.formats.add(m.group(2).casefold())
            i += 1
        elif low in ROUND_WORDS and nxt.isdigit():
            q.numbers.append(int(nxt))
            i += 1
        elif low in POSITION_WORDS and nxt.isdigit():          # "at z 30": where to look, not what
            q.notes.append(f"'{t} {nxt}' is a position in the image stack, not used to find it (give it to open: "
                           f"--{POSITION_WORDS[low]} {nxt}).")
            i += 1
        elif low.isdigit() and nxt.casefold() == "channels" and int(low) <= MAX_CHANNELS:
            q.view.append(f"{t} {nxt}")                            # "all 3 channels": a count, not channel 3
            q.notes.append(f"'{t} {nxt}' is about how to show the image stack, not used to find it (give it to open: "
                           f"--mode composite).")
            i += 1
        elif (low in CHANNEL_WORDS and nxt.isdigit()) or (low.isdigit() and nxt.casefold() in CHANNEL_WORDS):
            number = low if low.isdigit() else nxt                 # "channel 647", "the 647 channel"
            several = "channels" in (low, nxt.casefold())          # "the 647 and 488 channels"
            q.view.append(f"{t} {nxt}")
            q.notes.append(f"'{t} {nxt}' is about how to show the image stack, not used to find it (give it to open: "
                           + ("--channels C,C)." if several else f"--channel {number})."))
            i += 1
        elif low in ("nas", "share") and nxt.isdigit():
            q.shares.append(int(nxt))
            i += 1
        elif m := _NAS.match(low):
            q.shares.append(int(m.group(1)))
        elif low == "lab" and nxt.casefold().startswith("nas"):
            pass                                            # "Lab NAS 6"
        elif low in FORMATS:
            q.formats.add(low)
        elif m := _FOVWORD.match(low) or _CONV.match(low):
            set_fov(int(m.group(1)))
            if low.endswith((".zarr", ".dax")):
                q.formats.add(low.rsplit(".", 1)[1])
        elif _ROUND.match(low):
            q.rounds.append(low)
        elif _HPREFIX.match(low):
            q.hwords.append(low)
        elif _DATE.match(low):
            q.words.append(low)
        elif m := _ISO_DATE.match(low):
            q.words.append("".join(m.groups()))
        elif low.isdigit():
            q.bare.append((i, low))
        elif low in STOP or low in FOV_WORDS or low in ROUND_WORDS:
            pass
        else:
            q.word_at[i] = len(q.words)
            q.words.append(low)
        i += 1
    return q


def settle_numbers(q, names):
    """Place the query's bare numbers, knowing the project folder names: one that, joined to
    the project word before or after it, makes (the start of) a part of a name is part of
    that word ("sample 7" -> sample7, "3 nM" -> 3nm). Of the others, without a FOV word,
    the only one is the FOV (unsure if it stands beside a project word: it may describe the
    project), several are a problem; with a FOV word they are project words if a name has a
    part starting with them (e.g. 2026; not a number inside a date: "z 30" is not 20260301),
    else left out with a note."""
    left = []
    for pos, text in q.bare:
        for other, join in ((pos - 1, lambda w: w + text), (pos + 1, lambda w: text + w)):
            k = q.word_at.get(other)
            if k is not None and any(word_score(join(q.words[k]), n) >= 2 for n in names):
                q.words[k] = join(q.words[k])
                break
        else:
            k = q.word_at.get(pos + 1)
            if k is not None and q.words[k] == "nm":
                q.words[k] = text + "nm"      # "647 nm": a wavelength (see set_view_aside)
            else:
                left.append((pos, text))
    if q.fov is not None:
        for _, text in left:
            if any(word_score(text, n) >= 2 for n in names):
                q.words.append(text)
            else:
                q.notes.append(f"{text!r} was left out: no part of a project name starts with it "
                               f"(the FOV is {q.fov}).")
    elif len(left) == 1:
        pos, text = left[0]
        q.fov = int(text)
        q.fov_unsure = pos - 1 in q.word_at or pos + 1 in q.word_at
    elif left:
        q.problems.append("two FOV numbers: " + " and ".join(t for _, t in left)
                          + " (give the FOV as 'FOV N')")


def set_view_aside(q, names):
    """Leave out, with a note naming the open option, the project words about how to show
    the movie ("in color", "grayscale", "all colours", "just the red", "middle z") that no
    project name has as a part: they say nothing of which movie, so the match stays certain.
    So are a wavelength ("647nm") and, beside such words or the phrases parse set aside
    ("channel 647", "3 channels"), the fillers of "all colours", "far red", "one at a time"."""
    def option(w):
        m = _NM.match(w)
        return f"--channel {m.group(1)}" if m else VIEW_WORDS.get(w)
    view = [w for w in q.words if option(w) and not any(word_score(w, n) == 3 for n in names)]
    if not view and not q.view:
        return
    view += [w for w in q.words if w in VIEW_FILLER and not any(word_score(w, n) for n in names)]
    view = [w for w in q.words if w in view]          # (in the order given)
    if not view:
        return
    q.words = [w for w in q.words if w not in view]
    q.view += view
    options = list(dict.fromkeys(option(w) for w in view if option(w)))
    if ALL_WORDS & set(view):                          # "all channels", "both colours": every channel drawn
        options = ["--mode composite" if o == "--channels C,C" else o for o in options]
        options = list(dict.fromkeys(options)) or ["--mode composite"]
    q.notes.append(f"{', '.join(map(repr, view))} {'is' if len(view) == 1 else 'are'} about how to show the image stack, "
                   f"not used to find it" + (f" (give it to open: {' or '.join(options)})." if options else "."))


def _norm(s):
    return re.sub(r"[\s_\-.]+", "_", s.casefold()).strip("_")


def word_score(word, name):
    """How well a project word matches a folder name: 3 a whole part (between _), 2 the
    start of one, 1 inside one (or every part of the word inside the name), 0 none."""
    w, n = _norm(word), _norm(name)
    if not w:
        return 0
    if re.search(rf"(?:^|_){re.escape(w)}(?:_|$)", n):
        return 3
    if re.search(rf"(?:^|_){re.escape(w)}", n):
        return 2
    if w in n:
        return 1
    parts = [p for p in w.split("_") if p]
    return 1 if len(parts) > 1 and all(p in n for p in parts) else 0


def _round_match(name, q, hprefix):
    """Why round folder `name` matches the query's round, or None."""
    low = name.casefold()
    m = _ROUND.match(low)
    if low in q.rounds:
        return name
    if m is None:
        return None
    first, second = int(m.group(1)), int(m.group(3))
    for n in (q.hwords_n() if hprefix else []):
        if first == n:
            return f"{name} (H{n}...)"
    for n in q.numbers:
        if first == n:
            return f"{name} (round {n}: H{n}...)"
        if second == n:
            return f"{name} (round {n}: ...{m.group(2).upper()}{n})"
    return None


class Fs:
    """Folder listings and path checks, at most PER_SHARE at once per share, each given up
    after `timeout` (a share that stopped answering). Counts the folders listed."""

    def __init__(self, timeout=LIST_TIMEOUT_S):
        self.timeout = timeout
        self.listed = []
        self._sems = {}
        self._lock = threading.Lock()

    def _sem(self, path):
        with self._lock:
            return self._sems.setdefault(location(path), threading.Semaphore(PER_SHARE))

    def scandir(self, path):
        """[(name, is_dir)] of a folder; raises OSError."""
        with os.scandir(path) as it:
            return [(e.name, e.is_dir()) for e in it]

    def isdir(self, path):
        return os.path.isdir(path)

    def isfile(self, path):
        return os.path.isfile(path)

    def run(self, calls):
        """Run [(fn, path)] in threads; [(result, error)] in the same order. A call still
        running after the timeout gives a TimeoutError (its thread is left to finish)."""
        out = [None] * len(calls)

        def work(k, fn, path):
            with self._sem(path):
                try:
                    out[k] = (fn(path), None)
                except Exception as e:     # OSError, ValueError (bad path), ...
                    out[k] = (None, e)
        threads = [threading.Thread(target=work, args=(k, fn, p), daemon=True) for k, (fn, p) in enumerate(calls)]
        for th in threads:
            th.start()
        end = time.monotonic() + self.timeout
        for k, th in enumerate(threads):
            th.join(max(0.0, end - time.monotonic()))
            if out[k] is None:
                out[k] = (None, TimeoutError(f"no answer within {self.timeout:g} s"))
        return out

    def list_dirs(self, paths):
        """{path: ([(name, is_dir)] or None, error text or None)} for several folders."""
        self.listed += list(paths)
        res = self.run([(self.scandir, p) for p in paths])
        return {p: (None if e else [(n, d) for n, d in r if not n.startswith(_SKIP)], _why(e))
                for p, (r, e) in zip(paths, res)}


def _why(e):
    if e is None:
        return None
    return (e.strerror if isinstance(e, OSError) and e.strerror else None) or str(e) or type(e).__name__


def _share_number(root):
    r"""6 for a root named like \\server\Lab_NAS_6, else None."""
    m = _ROOT_NAS.search(_tail(root))
    return int(m.group(1)) if m else None


def _tail(root):
    # (not ntpath.basename: for \\server\share it is '', the whole path being the "drive")
    return re.split(r"[\\/]", root.rstrip("\\/"))[-1]


def _join(folder, name):
    return folder.rstrip("\\/") + "\\" + name if "\\" in folder or ":" in folder else os.path.join(folder, name)


def find(words, roots=DEFAULT_ROOTS, fs=None):
    """{"ok", "unique", "path", "query", "candidates", "listed", "notes"} for loose words; see
    the module docstring. ok is False (with "error") when nothing matches; "unique" says
    whether exactly one movie matches (its path is then "path")."""
    fs = fs or Fs()
    q = parse(words)
    t0 = time.perf_counter()
    out = {"ok": True, "unique": False, "path": None, "query": q.as_dict(), "candidates": [], "notes": list(q.problems)}

    def done(**extra):
        out.update(extra)
        out["candidates"] = out["candidates"][:MAX_SHOWN]
        out["listed"] = len(fs.listed)
        out["seconds"] = round(time.perf_counter() - t0, 3)
        return out

    def fail(error, **extra):
        out["ok"] = False
        return done(error=error, **extra)
    if q.problems:
        return fail("; ".join(q.problems))
    roots = [r for r in roots if r]
    if not roots:
        return fail("no roots to search (give --roots)")
    if q.shares:                   # "NAS 6": that share only
        picked = [r for r in roots if _share_number(r) in q.shares]
        if not picked:
            hint = ""
            like = next((r for r in roots if _share_number(r) is not None), None)
            if like is not None and len(q.shares) == 1:     # e.g. ...\Lab_NAS_7 beside ...\Lab_NAS_6
                n = _ROOT_NAS.search(_tail(like)).group(1)
                hint = f", e.g. --roots {like.rstrip(chr(92) + '/')[:-len(n)]}{q.shares[0]}"
            return fail(f"no root searched is NAS {' or '.join(map(str, q.shares))} ({'; '.join(roots)}): "
                        f"give it with --roots{hint}")
        roots = picked
    listings = fs.list_dirs(roots)
    projects = []                  # (root, name)
    for r in roots:
        items, err = listings[r]
        if err:
            out["notes"].append(f"{r} could not be listed: {err}")
        for name, is_dir in items or ():
            if is_dir and _PROJECT.match(name):
                projects.append((r, name))
    if not projects:
        return fail("no project folders (YYYYMMDD_name) found in " + "; ".join(roots))
    settle_numbers(q, [name for _, name in projects])
    set_view_aside(q, [name for _, name in projects])
    unknown = [w for w in q.words if not any(word_score(w, n) for _, n in projects)]
    if unknown and len(unknown) < len(q.words):     # e.g. "now": left out, but then nothing is certain
        q.dropped = unknown
        q.words = [w for w in q.words if w not in unknown]
        q.notes.append(f"{', '.join(map(repr, unknown))} left out: no project folder name has "
                       f"{'it' if len(unknown) == 1 else 'them'} (so no match is certain).")
    out["query"] = q.as_dict()
    out["notes"] += q.notes
    if q.problems:
        return fail("; ".join(q.problems))

    def matching(words, hwords=()):
        found = []
        for r, name in projects:
            # an H-word ("H1") names a project only as a whole part of its name (not the H19 of one)
            scores = [word_score(w, name) for w in words] + [3 * (word_score(h, name) == 3) for h in hwords]
            if all(scores):
                found.append((sum(scores), name, r))
        found.sort(key=lambda s: natural_key(s[1]), reverse=True)     # the best match, then the newest
        found.sort(key=lambda s: -s[0])
        return found
    hprefix = False
    found = matching(q.words, q.hwords)
    if q.hwords and not found:
        hprefix = True              # "H11" is not in a project's name: a round prefix
        found = matching(q.words)
        if not (q.words or q.rounds or q.numbers):
            found = []
    words = q.words + ([] if hprefix else q.hwords)
    if not words:
        found = [(0, name, r) for r, name in sorted(projects, key=lambda p: natural_key(p[1]), reverse=True)]
        out["candidates"] = [{"kind": "project", "path": _join(r, n), "project": n, "reason": "no project word given"}
                             for _, n, r in found]
        out["notes"].append("Name the project: a word of its folder name, or its date.")
        return done()
    if not found:
        close = sorted(((sum(word_score(w, n) for w in words), n, r) for r, n in projects), reverse=True)
        out["candidates"] = [{"kind": "project", "path": _join(r, n), "project": n,
                              "reason": "matches some of the words"} for s, n, r in close if s > 0]
        return fail(f"no project folder matches {' '.join(words)!r} in " + "; ".join(roots))
    if len(found) > MAX_PROJECTS:
        out["notes"].append(f"{len(found)} projects match; only the {MAX_PROJECTS} best are searched.")
    found = found[:MAX_PROJECTS]
    why_project = {name: f"project {name} matches " + ", ".join(repr(w) for w in words) for _, name, _ in found}
    has_round = bool(q.rounds or q.numbers or (hprefix and q.hwords))
    if not has_round:
        if len(found) == 1 and q.fov is None:
            out["notes"].append("Give the round (e.g. H11C12) and the FOV number.")
        elif len(found) == 1:
            out["notes"].append("Give the round (e.g. H11C12).")
        else:
            out["notes"].append("Several projects match: give more of the project name.")
        if len(found) > 1:
            out["candidates"] = [{"kind": "project", "path": _join(r, n), "project": n, "reason": why_project[n]}
                                 for _, n, r in found]
            return done()
    # the rounds of the projects found: <project>\Experiments (else the project folder itself)
    exp = {(r, n): _join(_join(r, n), "Experiments") for _, n, r in found}
    listings = fs.list_dirs(list(exp.values()))
    missing = [k for k, p in exp.items() if listings[p][0] is None]
    if missing:
        more = fs.list_dirs([_join(r, n) for r, n in missing])
        for k in missing:
            items, err = more[_join(*k)]
            if items is not None:
                exp[k] = _join(*k)
                listings[exp[k]] = (items, None)
            else:
                out["notes"].append(f"{_join(*k)} could not be listed: {listings[exp[k]][1]}")
    rounds = []                    # (project, folder, round name, why)
    for _, n, r in found:
        items = listings[exp[(r, n)]][0] or []
        dirs = sorted((name for name, is_dir in items if is_dir and not name.lower().endswith(".zarr")),
                      key=natural_key)
        if not has_round:
            out["candidates"] = [{"kind": "round", "path": _join(exp[(r, n)], d), "project": n, "round": d,
                                  "reason": why_project[n]} for d in dirs]
            return done()
        for d in dirs:
            why = _round_match(d, q, hprefix)
            if why:
                rounds.append((n, exp[(r, n)], d, why))
    if not rounds:
        names = [n for _, n, _ in found]
        return fail(f"no round matching {', '.join(q.as_dict()['round'])} in {', '.join(names)}",
                    candidates=[{"kind": "project", "path": _join(r, n), "project": n, "reason": why_project[n]}
                                for _, n, r in found])

    def cand(kind, path, n, d, why, **extra):
        return {"kind": kind, "path": path, "project": n, "round": d, **extra,
                "reason": f"{why_project[n]}; round {why}" + (f"; FOV {q.fov} = {ntpath.basename(path)}"
                                                               if kind == "movie" else "")}
    if q.fov is None:
        out["candidates"] = [cand("round", _join(f, d), n, d, why) for n, f, d, why in rounds]
        out["notes"].append("Give the FOV number.")
        return done()
    if len(rounds) > MAX_PAIRS:
        out["notes"].append(f"{len(rounds)} rounds match; the FOV is looked for in the first {MAX_PAIRS}.")
    rounds = rounds[:MAX_PAIRS]
    stem = f"{PREFIX}{q.fov:03d}"
    exts = [q.ext()] if q.ext() else list(FORMATS)
    checks, owners = [], []
    for rnd in rounds:
        folder = _join(rnd[1], rnd[2])
        for ext in exts:
            checks.append((fs.isdir if ext == "zarr" else fs.isfile, _join(folder, f"{stem}.{ext}")))
            owners.append(rnd)
    res = fs.run(checks)
    movies = [cand("movie", path, n, d, why, fov=q.fov)
              for (fn, path), (ok, err), (n, f, d, why) in zip(checks, res, owners) if ok]
    errors = sorted({_why(err) for _, err in res if err is not None})
    if errors:
        out["notes"].append("Some paths could not be checked: " + "; ".join(errors))
    if not movies and len(rounds) == 1:
        # not under the usual name: list that one round folder for a movie numbered so
        n, f, d, why = rounds[0]
        folder = _join(f, d)
        items, err = fs.list_dirs([folder])[folder]
        if err:
            out["notes"].append(f"{folder} could not be listed: {err}")
        num = re.compile(rf"(?:^|[_-])0*{q.fov}\.({'|'.join(exts)})$", re.I)
        for name, is_dir in sorted(items or [], key=lambda it: natural_key(it[0])):
            if num.search(name) and is_dir == name.lower().endswith(".zarr"):
                movies.append(cand("movie", _join(folder, name), n, d, why, fov=q.fov))
    if not movies:
        where = [_join(f, d) for _, f, d, _ in rounds]
        return fail(f"no FOV {q.fov} ({stem}.{' or .'.join(exts)}) in " + "; ".join(where),
                    candidates=[cand("round", w, n, d, why) for w, (n, f, d, why) in zip(where, rounds)])
    out["candidates"] = movies
    if q.fov_unsure:                # e.g. "rpe1 9": perhaps part of the project's description
        out["notes"].append(f"{q.fov} was read as the FOV number; say 'FOV {q.fov}' if it is.")
        return done()
    if q.dropped:                   # words were left out: perhaps not this project
        return done()
    if len(movies) == 1:
        return done(unique=True, path=movies[0]["path"])
    out["notes"].append(f"{len(movies)} image stacks match: choose one.")
    return done()
