"""Saved hyperstacking presets and app settings, stored as JSON.

Location: %APPDATA%\\StackView\\settings.json, or $STACKVIEW_CONFIG_DIR/settings.json.
A missing or corrupt file never stops the app: it falls back to defaults (a corrupt
file is kept as settings.json.corrupt) and invalid presets are skipped.

Several StackView windows may run at once, so every change re-reads the file and
writes back only that change (merge, then atomic replace).
"""
import json
import math
import os
import time

from .hyperstack import (MODES, ORDERS, STACK_REQUIRED, HyperstackError, auto_size, check_dims,
                         mode_index, order_index)

AUTO = "auto"
LAST_USED = "Last used"
MAX_DIM = 999_999_999            # the dialog's spin boxes go up to this


def config_dir():
    d = os.environ.get("STACKVIEW_CONFIG_DIR")
    if d:
        return d
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "StackView")


def _positive_int(v):
    if (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            or v != int(v) or not 1 <= v <= MAX_DIM):
        raise ValueError(f"not an integer from 1 to {MAX_DIM}: {v!r}")
    return int(v)


def _size(v):
    return AUTO if isinstance(v, str) and v.lower() == AUTO else _positive_int(v)


def normalize_preset(d):
    """A clean preset dict from loaded/user data; raises ValueError if it is unusable.
    Slices or frames (not both) may be "auto": the file's frame count divided by the rest."""
    if not isinstance(d, dict):
        raise ValueError("preset is not an object")
    slices = _size(d.get("slices", 1))
    frames = _size(d.get("frames", 1 if slices == AUTO else AUTO))
    if slices == AUTO and frames == AUTO:
        raise ValueError("slices and frames cannot both be auto")
    p = {
        "channels": _positive_int(d.get("channels", 1)),
        "slices": slices,
        "frames": frames,
        "order": ORDERS[order_index(d.get("order", ORDERS[0]))],
        "mode": MODES[mode_index(d.get("mode", "Color")) - 1],
    }
    limits = d.get("limits")
    if limits is not None:
        clean = []
        for pair in limits:
            lo, hi = (float(x) for x in pair)
            if not (math.isfinite(lo) and math.isfinite(hi) and hi >= lo):
                raise ValueError(f"bad contrast limits {pair!r}")
            clean.append([lo, hi])
        p["limits"] = clean
    return p


def resolve(preset, stack_size):
    """(c, z, t, order_index, mode) for a stack of `stack_size` planes. Raises HyperstackError
    with ImageJ's messages, checking 'Stack required' first as ImageJ does."""
    if stack_size <= 1:
        raise HyperstackError(*STACK_REQUIRED)
    c, z, t = preset["channels"], preset["slices"], preset["frames"]
    if z == AUTO:
        z = auto_size(stack_size, c, t)
    elif t == AUTO:
        t = auto_size(stack_size, c, z)
    check_dims(stack_size, c, z, t)
    return c, z, t, order_index(preset["order"]), mode_index(preset["mode"])


class _Corrupt(Exception):
    pass


_KEYS = ("version", "remember_last", "last_dir", "browser_root", "last_used", "presets")


class Settings:
    def __init__(self, directory=None):
        self.path = os.path.join(directory or config_dir(), "settings.json")
        self.presets = {}
        self.last_used = None        # only kept while 'Remember last used' is ticked
        self.remember_last = True
        self.last_dir = ""           # folder of the last movie opened
        self.browser_root = ""       # folder shown in the Files dock
        self.other = {}              # keys used elsewhere (e.g. find_roots, see remote.py): kept as they are
        self.problems = []
        self.load()

    # ---- reading -------------------------------------------------------------------------
    def _read(self):
        """The file's contents as a dict, or None if there is no file. Raises OSError when
        it cannot be read just now, and _Corrupt when its contents are unusable."""
        for attempt in range(5):
            try:
                with open(self.path, encoding="utf-8-sig") as f:   # Notepad/PowerShell may add a BOM
                    text = f.read()
                break
            except FileNotFoundError:
                return None
            except PermissionError:   # another window is replacing the file just now
                if attempt == 4:
                    raise
                time.sleep(0.05)
            except UnicodeDecodeError as e:
                raise _Corrupt(e) from e
        try:
            data = json.loads(text)
        except Exception as e:   # ValueError, RecursionError (deep nesting), ...
            raise _Corrupt(e) from e
        if not isinstance(data, dict):
            raise _Corrupt("top level is not an object")
        return data

    def _set_aside(self):
        try:
            os.replace(self.path, self.path + ".corrupt")
        except OSError:
            pass

    def _apply(self, data, report):
        presets = {}
        raw = data.get("presets")
        for name, p in (raw.items() if isinstance(raw, dict) else []):
            try:
                presets[str(name)] = normalize_preset(p)
            except Exception as e:  # ValueError, TypeError, OverflowError, ...
                if report:
                    self.problems.append(f"Preset {name!r} skipped: {e}")
        self.presets = presets
        self.remember_last = bool(data.get("remember_last", True))
        try:
            last = data.get("last_used")
            self.last_used = None if last is None or not self.remember_last else normalize_preset(last)
        except Exception:
            self.last_used = None
        last_dir = data.get("last_dir")
        self.last_dir = last_dir if isinstance(last_dir, str) else ""
        root = data.get("browser_root")
        self.browser_root = root if isinstance(root, str) else ""
        self.other = {k: v for k, v in data.items() if k not in _KEYS}

    def load(self):
        try:
            data = self._read()
        except (OSError, _Corrupt) as e:
            self.problems.append(f"Settings file unreadable ({e}); using defaults.")
            if isinstance(e, _Corrupt):
                self._set_aside()
            return
        if data is not None:
            self._apply(data, report=True)

    def reload(self):
        """Pick up what other StackView windows saved (quietly; the current values stay
        if the file cannot be read)."""
        try:
            data = self._read()
        except (OSError, _Corrupt):
            return
        if data is not None:
            self._apply(data, report=False)

    # ---- changing ------------------------------------------------------------------------
    def _update(self, change):
        """Re-read the file, apply `change` to that state and write it back, so that what
        other windows saved in the meantime is kept. Returns False (and notes a problem)
        when the settings could not be saved."""
        try:
            data = self._read()
        except OSError as e:
            self.problems.append(f"Could not save settings (file unreadable: {e})")
            return False
        except _Corrupt:
            self._set_aside()
            data = None
        if data is not None:
            self._apply(data, report=False)
        stored = (dict(self.presets), self.last_used, self.remember_last)
        change()
        if self._write():
            return True
        # not saved: the presets offered stay what is stored (e.g. a preset that could not
        # be deleted is still listed); the last folder is still used for this session
        self.presets, self.last_used, self.remember_last = stored
        return False

    def _write(self):
        data = {**self.other, "version": 1, "remember_last": self.remember_last,
                "last_dir": self.last_dir, "browser_root": self.browser_root,
                "last_used": self.last_used, "presets": self.presets}
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            for attempt in range(5):  # another window may be reading the file just now
                try:
                    os.replace(tmp, self.path)
                    return True
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
        except OSError as e:
            self.problems.append(f"Could not save settings: {e}")
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False

    def set_preset(self, name, preset):
        preset = normalize_preset(preset)
        return self._update(lambda: self.presets.__setitem__(name, preset))

    def delete_preset(self, name):
        return self._update(lambda: self.presets.pop(name, None))

    def set_last_used(self, remember, preset=None):
        """The dialog's OK: 'Remember last used' and, when it is ticked, the values used.
        Unticked, the last used values are forgotten (so a stale "Last used" is never offered)."""
        preset = None if preset is None else normalize_preset(preset)

        def change():
            self.remember_last = bool(remember)
            if not remember:
                self.last_used = None
            elif preset is not None:
                self.last_used = preset
        return self._update(change)

    def set_browser_root(self, folder):
        return self._update(lambda: setattr(self, "browser_root", folder))

    def set_folders(self, last_dir, browser_root):
        """Both folders an open remembers, in one write."""
        def change():
            self.last_dir, self.browser_root = last_dir, browser_root
        return self._update(change)

    def get(self, name):
        return self.last_used if name == LAST_USED else self.presets.get(name)
