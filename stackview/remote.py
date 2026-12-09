r"""Remote control of the StackView window from a shell (e.g. by Claude Code):

    python -m stackview.remote <command> [args]        (or stackctl.bat <command> [args])

One JSON object on stdout for every command, errors included ({"ok": false, "error": ...});
exit code 0 on success, 1 on failure. Positions are numbered as in the window (from 1); a
channel is a number or a name (647). See the README's "Remote control" section.

Every StackView window serves commands (ui_remote.py) on a local pipe that only this user
can open, one JSON request and one JSON reply per connection. Its name derives from the
user, the config dir (STACKVIEW_CONFIG_DIR) and the window, so a test instance with its own
config dir never talks to the user's window. Each window keeps a small file in
<config dir>\remote\ (pipe name, when it was last activated); commands go to the window
activated last, or to --pid P. Entries whose pipe is gone (the window was killed) are
skipped and removed.
"""
import argparse
import ctypes
import getpass
import hashlib
import json
import ntpath
import os
import socket
import subprocess
import sys
import threading
import time
import uuid

from . import locate

PROTOCOL = 1
REGISTRY = "remote"                     # folder of the config dir: one file per window
LAUNCH_LOCK = "launch.lock"             # ... and the lock of a stackctl starting StackView
LAUNCH_ENV = "STACKVIEW_LAUNCH_TOKEN"   # set for a StackView started by stackctl: in its entry
LAUNCH_TIMEOUT_S = 30.0                 # a StackView started by `open` must take commands by then
EXTRA_WAIT_S = 5.0                      # the CLI waits this much longer than the command's timeout
TIMEOUTS = {"open": 60.0, "beside": 60.0, "next": 60.0, "prev": 60.0, "snapshot": 60.0, "goto": 30.0, "contrast": 30.0,
            "status": 10.0, "genes": 180.0, "view": 180.0}
# change the image: refused while a dialog is open
CHANGES = ("open", "goto", "next", "prev", "contrast", "beside", "genes", "view")
MODES = ("composite", "color", "grayscale")
_ERROR_FILE_NOT_FOUND, _ERROR_PIPE_BUSY = 2, 231


class RemoteError(Exception):
    pass


class NotRunning(RemoteError):
    pass


def config_dir():
    """presets.config_dir(), without importing numpy (0.7 s) for every command."""
    d = os.environ.get("STACKVIEW_CONFIG_DIR")
    if d:
        return d
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "StackView")


def name_prefix(directory=None):
    """The pipe names of this user's windows with this config dir start with this."""
    d = os.path.normcase(os.path.abspath(directory or config_dir()))
    user = os.environ.get("USERNAME") or os.environ.get("USER") or getpass.getuser()
    return "stackview-" + hashlib.sha256(f"{user.casefold()}|{d}".encode("utf-8")).hexdigest()[:16]


# ---- registry: <config dir>\remote\<window id>.json -----------------------------------------
def registry_dir(directory=None):
    return os.path.join(directory or config_dir(), REGISTRY)


def write_entry(entry, directory=None):
    """Write a window's entry (atomically). Returns an error text, or None."""
    d = registry_dir(directory)
    path = os.path.join(d, f"{entry['id']}.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(d, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entry, f)
        for attempt in range(5):        # a CLI may be reading it just now
            try:
                os.replace(tmp, path)
                return None
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    except OSError as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return str(e)


def remove_entry(window_id, directory=None):
    try:
        os.remove(os.path.join(registry_dir(directory), f"{window_id}.json"))
    except OSError:
        pass


def entries(directory=None):
    """The registered windows (valid entries only), activated last first."""
    d = registry_dir(directory)
    try:
        names = os.listdir(d)
    except OSError:
        return []
    out = []
    for name in names:
        if not name.endswith(".json"):
            continue
        e = None
        for attempt in range(3):
            try:
                with open(os.path.join(d, name), encoding="utf-8") as f:
                    e = json.load(f)
                break
            except PermissionError:     # being replaced just now
                time.sleep(0.02)
            except (OSError, ValueError):
                break                   # gone, or not ours
        if (isinstance(e, dict) and e.get("app") == "stackview" and e.get("protocol") == PROTOCOL
                and isinstance(e.get("pid"), int) and isinstance(e.get("server"), str)
                and isinstance(e.get("activated"), (int, float)) and e.get("id") == name[:-5]):
            out.append(e)
    out.sort(key=lambda e: -e["activated"])
    return out


def _reachable(server):
    """Whether a window's pipe exists (without connecting to it)."""
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if k32.WaitNamedPipeW(server, 1):
            return True
        return ctypes.get_last_error() != _ERROR_FILE_NOT_FOUND    # busy or timed out: it is there
    return os.path.exists(server)


def live_windows(directory=None):
    """Entries of the windows running now, activated last first; stale ones are removed."""
    out = []
    for e in entries(directory):
        if _reachable(e["server"]):
            out.append(e)
        else:
            remove_entry(e["id"], directory)
    return out


# ---- transport ------------------------------------------------------------------------------
def _connect(server, deadline):
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        while True:
            try:
                return open(server, "r+b", buffering=0)
            except FileNotFoundError:
                raise NotRunning("the StackView window is gone") from None
            except OSError as e:
                if getattr(e, "winerror", None) != _ERROR_PIPE_BUSY or time.monotonic() > deadline:
                    raise
                k32.WaitNamedPipeW(server, 200)
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(server)
    except (FileNotFoundError, ConnectionRefusedError):
        raise NotRunning("the StackView window is gone") from None
    return s.makefile("rwb", buffering=0)


def send(server, request, timeout):
    """Send one request to a window's pipe and return its reply (a dict). Raises
    RemoteError when there is no reply within `timeout` seconds (a hung window)."""
    box = {}

    def talk():
        try:
            f = _connect(server, time.monotonic() + timeout)
            try:
                data = memoryview(json.dumps(request).encode("utf-8") + b"\n")
                while data:
                    data = data[f.write(data) or 0:]
                reply = bytearray()
                while b"\n" not in reply:
                    try:
                        chunk = f.read(65536)
                    except OSError:     # the window dropped the pipe (Windows: EINVAL): as its end
                        break
                    if not chunk:
                        break
                    reply += chunk
            finally:
                f.close()
            box["reply"] = bytes(reply)
        except BaseException as e:      # handed to the caller
            box["error"] = e
    th = threading.Thread(target=talk, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        raise RemoteError(f"StackView did not reply within {timeout:g} s")
    if "error" in box:
        e = box["error"]
        raise e if isinstance(e, RemoteError) else RemoteError(f"cannot talk to StackView: {e}")
    line = box["reply"].split(b"\n", 1)[0]
    if not line:
        raise RemoteError("StackView closed the connection without replying (was the window closed?)")
    try:
        reply = json.loads(line)
    except ValueError:
        raise RemoteError("StackView sent a reply that is not JSON") from None
    if not isinstance(reply, dict):
        raise RemoteError("StackView sent a reply that is not a JSON object")
    return reply


def request(entry, cmd, args=None, timeout=None):
    timeout = TIMEOUTS.get(cmd, 30.0) if timeout is None else timeout
    return send(entry["server"], {"protocol": PROTOCOL, "cmd": cmd, "args": args or {}, "timeout": timeout},
                timeout + EXTRA_WAIT_S)


# ---- choosing or starting a window ----------------------------------------------------------
def target(directory=None, pid=None):
    """The window a command goes to: the one activated last, or the last of process `pid`."""
    wins = live_windows(directory)
    if pid is not None:
        mine = [e for e in wins if e["pid"] == pid]
        if not mine:
            running = ", ".join(str(e["pid"]) for e in wins) or "none"
            raise NotRunning(f"no StackView window with pid {pid} (running: {running})")
        return mine[0]
    if not wins:
        raise NotRunning("no StackView window is running")
    return wins[0]


def _launch_lock(directory, timeout):
    """Take <registry>\\launch.lock: one stackctl at a time starts StackView. A lock older
    than a launch can take was left by a stackctl that died: it is taken over."""
    d = registry_dir(directory)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, LAUNCH_LOCK)
    end = time.monotonic() + timeout
    while True:
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return path
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(path) > LAUNCH_TIMEOUT_S + EXTRA_WAIT_S:
                    os.remove(path)
                    continue
            except OSError:
                continue
        except PermissionError:         # (Windows: being deleted just now)
            pass
        if time.monotonic() > end:
            raise RemoteError("another stackctl is still starting StackView")
        time.sleep(0.1)


def launch(directory=None, timeout=LAUNCH_TIMEOUT_S):
    """Start StackView (pythonw -m stackview, with this environment) and return its entry
    once it takes commands. Several stackctl at once start one StackView: the others wait
    for it and use it."""
    lock = _launch_lock(directory, timeout + EXTRA_WAIT_S)
    try:
        try:
            return target(directory)    # started meanwhile by another stackctl
        except NotRunning:
            return _start(directory, timeout)
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass


def _start(directory, timeout):
    token = uuid.uuid4().hex            # the window it starts says so in its registry entry
    exe = sys.executable
    w = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if sys.platform == "win32" and os.path.exists(w):
        exe = w
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    kw = dict(cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
              close_fds=True, env={**os.environ, LAUNCH_ENV: token})
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        try:        # outlive the shell that ran this command, if its job allows it
            proc = subprocess.Popen([exe, "-m", "stackview"], creationflags=flags | 0x01000000, **kw)
        except OSError:                 # (CREATE_BREAKAWAY_FROM_JOB refused)
            proc = subprocess.Popen([exe, "-m", "stackview"], creationflags=flags, **kw)
    else:
        proc = subprocess.Popen([exe, "-m", "stackview"], start_new_session=True, **kw)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        for e in live_windows(directory):
            if e.get("launch") == token or e["pid"] == proc.pid:      # that one only
                return e
        if proc.poll() is not None:
            raise RemoteError(f"StackView exited as it started (exit code {proc.returncode})")
        time.sleep(0.1)
    raise RemoteError(f"StackView did not start taking commands within {timeout:g} s")


def allow_foreground(pid):
    """Let the window's process come to the front (Windows allows it only when this process
    may itself: e.g. it was started by the program in front, where the user typed)."""
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.AllowSetForegroundWindow(int(pid))
        except (AttributeError, OSError):
            pass


# ---- command line ---------------------------------------------------------------------------
class UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def _positive(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"numbers start at 1: {text!r}")
    return v


def _number(text):
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if v != v or v in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError(f"not a finite number: {text!r}")
    return v


def _seconds(text):
    v = _number(text)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"not a positive number of seconds: {text!r}")
    return v


def _mode(text):
    if text.lower() not in MODES:
        raise argparse.ArgumentTypeError(f"mode must be one of {', '.join(MODES)}")
    return text.lower()


def _channels(text):
    items = [s.strip() for s in text.split(",") if s.strip()]
    if not items:
        raise argparse.ArgumentTypeError("give channels as C,C (numbers or names)")
    return items


def parser():
    common = _Parser(add_help=False)
    common.add_argument("--pid", type=int, help="the window of this process (default: the one activated last)")
    common.add_argument("--timeout", type=_seconds, help="seconds to wait for the window (default: per command)")
    view = _Parser(add_help=False)
    view.add_argument("--z", type=_positive, help="z (a plain stack: the frame), from 1")
    view.add_argument("--t", type=_positive, help="time point, from 1")
    view.add_argument("--channel", help="current channel: number from 1, or name (e.g. 647)")
    view.add_argument("--mode", type=_mode, help="display mode: composite, color or grayscale")
    view.add_argument("--channels", type=_channels, help="channels drawn, e.g. 1,3 or 750,488")
    view.add_argument("--no-raise", action="store_true", help="leave the window where it is")
    p = _Parser(prog="stackctl", description="Remote control of the StackView window; prints one JSON object.")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    s = sub.add_parser("open", parents=[common, view], help="open an image stack (starts StackView if needed)")
    s.add_argument("path", help=".dax, .zarr, .inf, or a file inside a store")
    s.add_argument("--launch-timeout", type=_seconds, default=LAUNCH_TIMEOUT_S, help=argparse.SUPPRESS)
    sub.add_parser("goto", parents=[common, view], help="move to a position, change the display")
    for name, word in (("next", "next"), ("prev", "previous")):
        s = sub.add_parser(name, parents=[common], help=f"{word} image stack in the folder of the image stack shown "
                                                        f"(--round: the same FOV in the {word} round)")
        s.add_argument("--round", action="store_true",
                       help=f"the same FOV (file name) in the {word} round of the experiment, as the Files dock "
                            f"lists its rounds (rounds without it are skipped)")
        s.add_argument("--no-raise", action="store_true", help="leave the window where it is")
    s = sub.add_parser("contrast", parents=[common], help="B&C: Auto, Reset or Set on a channel")
    s.add_argument("--channel", help="channel (default: the current one); it becomes current")
    s.add_argument("--auto", action="store_true", help="press Auto (again: the next step of ImageJ's sequence)")
    s.add_argument("--reset", action="store_true", help="press Reset")
    s.add_argument("--min", type=_number, help="Set: minimum displayed value")
    s.add_argument("--max", type=_number, help="Set: maximum displayed value")
    s.add_argument("--no-raise", action="store_true", help="leave the window where it is")
    s = sub.add_parser("beside", parents=[common], help="show an image stack beside the image stack shown, at its position and "
                                                         "with its display (--close: no image stack beside)")
    s.add_argument("path", nargs="?", help=".dax, .zarr, .inf, or a file inside a store")
    s.add_argument("--close", action="store_true", help="close the image stack beside")
    s.add_argument("--no-raise", action="store_true", help="leave the window where it is")
    s = sub.add_parser("genes", parents=[common],
                       help="MERFISH: which genes' transcripts are drawn over the image, and how (waits until "
                            "the transcripts are read); with nothing to change, lists every gene")
    s.add_argument("--off", action="store_true", help="turn the genes off again (the image alone)")
    s.add_argument("--only", nargs="+", metavar="GENE", help="draw these genes only")
    s.add_argument("--show", nargs="+", metavar="GENE", help="draw these genes too")
    s.add_argument("--hide", nargs="+", metavar="GENE", help="do not draw these genes")
    s.add_argument("--all", action="store_true", help="draw every gene (blanks stay as they are)")
    s.add_argument("--none", action="store_true", help="draw no gene")
    s.add_argument("--blanks", choices=("on", "off"), help="draw the blank barcodes")
    s.add_argument("--transcripts", choices=("on", "off"), help="draw transcripts at all")
    s.add_argument("--fovs", choices=("on", "off"), help="FOV outlines and numbers")
    s.add_argument("--cells", choices=("on", "off"), help="cell boundaries (zoomed in)")
    s.add_argument("--z-only", choices=("on", "off"), help="only the transcripts of the z shown")
    s.add_argument("--size", type=int, help="dot size in screen pixels (1-30)")
    s.add_argument("--opacity", type=_number, help="0.05-1")
    s.add_argument("--list", action="store_true", help="list every gene with its count in the reply")
    s.add_argument("--no-raise", action="store_true", help="leave the window where it is")
    s = sub.add_parser("view", parents=[common], help="zoom and pan the image")
    s.add_argument("--fit", action="store_true", help="fit the image to the window")
    s.add_argument("--zoom", type=_number, help="screen pixels per image pixel")
    s.add_argument("--x", type=_number, help="image pixel to centre on")
    s.add_argument("--y", type=_number)
    s.add_argument("--fov", type=int, help="MERFISH: show this FOV (numbered from 0, as MERlin does)")
    s.add_argument("--no-raise", action="store_true", help="leave the window where it is")
    sub.add_parser("status", parents=[common], help="the window, its image stack, layout, position, contrast")
    s = sub.add_parser("snapshot", parents=[common], help="PNG of what the image area shows")
    s.add_argument("out", help="the .png file to write")
    sub.add_parser("windows", help="the StackView windows running")
    s = sub.add_parser("find", help="image stack paths from loose words (without the app)")
    s.add_argument("terms", nargs="+", help='e.g. FOV 9 H11C12 hrct_h1')
    s.add_argument("--roots", help="share roots to search, separated by ; (default: settings.json find_roots)")
    return p


def _abs(path, hosts=None):
    """A path argument as an absolute path (relative to the folder stackctl was run from).
    hosts: see _lost_backslash (default: those of the find roots)."""
    path = path.strip().rstrip('"')       # "X.zarr\" reaches Python as X.zarr"
    if len(path) == 2 and path[1] == ":" and path[0].isalpha():
        path += "\\"
    base = os.environ.get("STACKCTL_CWD") or os.getcwd()
    unc = _lost_backslash(path, _share_hosts() if hosts is None else hosts, base)
    return unc or os.path.abspath(os.path.join(base, path))


def _lost_backslash(path, hosts, base):
    """The share path `path` was before Git Bash (Claude Code's Bash tool) turned its leading
    \\\\ into \\, else None: it starts with one backslash, its first part is an IP address or
    one of `hosts` (lower case), and no such folder is on the drive of `base`."""
    if path[:1] != "\\" or path[1:2] in ("\\", "/"):
        return None
    host = path[1:].replace("/", "\\").split("\\", 1)[0]
    parts = host.split(".")
    ip = len(parts) == 4 and all(p.isdigit() and int(p) < 256 for p in parts)
    if not (ip or host.lower() in hosts) or os.path.exists(os.path.join(base, path)):
        return None
    return ntpath.normpath("\\" + path)


def _share_hosts(directory=None):
    """The hosts of the find roots (\\\\host\\share), in lower case."""
    roots = find_roots(directory) + list(locate.DEFAULT_ROOTS)
    return {r[2:].split("\\", 1)[0].lower() for r in roots if r.startswith("\\\\")}


def _not_found(path, given):
    hint = ""
    if given.strip()[:1] == "\\" and not path.startswith("\\\\"):
        hint = (" (a \\\\server\\share path given in Git Bash, Claude Code's Bash tool, loses a backslash: "
                "write it //server/share/...)")
    return {"ok": False, "error": f"not found: {path}{hint}"}


def find_roots(directory=None, given=None):
    """--roots, else settings.json's "find_roots", else locate.DEFAULT_ROOTS (none)."""
    if given:
        hosts, base = _share_hosts(directory), os.environ.get("STACKCTL_CWD") or os.getcwd()
        return [_lost_backslash(r, hosts, base) or ntpath.normpath(r)
                for r in (r.strip() for r in given.split(";")) if r]
    try:
        with open(os.path.join(directory or config_dir(), "settings.json"), encoding="utf-8-sig") as f:
            roots = json.load(f).get("find_roots")
        if isinstance(roots, list) and roots and all(isinstance(r, str) and r for r in roots):
            return [ntpath.normpath(r) for r in roots]
    except (OSError, ValueError, AttributeError):
        pass
    return list(locate.DEFAULT_ROOTS)


def _view_args(a):
    out = {k: getattr(a, k) for k in ("z", "t", "channel", "mode", "channels") if getattr(a, k, None) is not None}
    return out


def run(argv, directory=None):
    """Run one command; returns the JSON-able reply."""
    a = parser().parse_args(argv)
    if a.cmd == "find":
        roots = find_roots(directory, a.roots)
        return locate.find(a.terms, roots) if roots else {"ok": False, "error": locate.NO_ROOTS}
    if a.cmd == "windows":
        wins = live_windows(directory)
        out = []
        for k, e in enumerate(wins):
            w = {"pid": e["pid"], "id": e["id"], "default": k == 0,
                 "activated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["activated"]))}
            try:
                st = request(e, "status", timeout=3.0)
                w.update(responding=True, title=st.get("window", {}).get("title"),
                         movie=(st.get("movie") or {}).get("path"))
            except RemoteError as err:
                w.update(responding=False, error=str(err))
            out.append(w)
        return {"ok": True, "windows": out}
    args = {}
    if a.cmd == "open":
        path = _abs(a.path, _share_hosts(directory))
        if not os.path.exists(path):
            return _not_found(path, a.path)
        args = {"path": path, **_view_args(a)}
    elif a.cmd == "beside":
        if a.close == bool(a.path):
            raise UsageError("give the path of an image stack, or --close")
        if a.close:
            args = {"close": True}
        else:
            path = _abs(a.path, _share_hosts(directory))
            if not os.path.exists(path):
                return _not_found(path, a.path)
            args = {"path": path}
    elif a.cmd == "genes":
        if a.all and a.none:
            raise UsageError("give one of --all and --none")
        args = {k: getattr(a, k) for k in ("only", "show", "hide", "size", "opacity") if getattr(a, k) is not None}
        for k in ("blanks", "transcripts", "fovs", "cells", "z_only"):
            if getattr(a, k) is not None:
                args[k] = getattr(a, k) == "on"
        args.update({k: True for k in ("all", "none", "off") if getattr(a, k)})
        if a.list or not args:
            args["list"] = True
    elif a.cmd == "view":
        args = {k: getattr(a, k) for k in ("zoom", "x", "y", "fov") if getattr(a, k) is not None}
        if a.fit:
            args = {"fit": True}
        elif not args:
            raise UsageError("give --fit, --fov N, or --zoom Z and/or --x X --y Y")
    elif a.cmd == "goto":
        args = _view_args(a)
        if not args:
            raise UsageError("give at least one of --z, --t, --channel, --mode, --channels")
    elif a.cmd in ("next", "prev") and a.round:
        args = {"round": True}
    elif a.cmd == "contrast":
        actions = [a.auto, a.reset, a.min is not None or a.max is not None]
        if sum(actions) != 1 or (actions[2] and (a.min is None or a.max is None)):
            raise UsageError("give one of --auto, --reset, or --min A --max B")
        if actions[2] and a.max < a.min:
            raise UsageError("--max must not be below --min")
        args = {"action": "auto" if a.auto else "reset" if a.reset else "set"}
        if actions[2]:
            args.update(min=a.min, max=a.max)
        if a.channel is not None:
            args["channel"] = a.channel
    elif a.cmd == "snapshot":
        out = _abs(a.out, _share_hosts(directory))
        if not out.lower().endswith(".png"):
            raise UsageError("the snapshot file must end in .png")
        if not os.path.isdir(os.path.dirname(out)):
            return {"ok": False, "error": f"no such folder: {os.path.dirname(out)}"}
        args = {"path": out}
    if a.cmd in CHANGES:
        args["raise"] = not a.no_raise
    try:
        entry = target(directory, a.pid)
    except NotRunning:
        if a.cmd != "open" or a.pid is not None:
            raise
        entry = launch(directory, a.launch_timeout)
    if args.get("raise"):
        allow_foreground(entry["pid"])
    reply = request(entry, a.cmd, args, a.timeout)
    return reply


def execute(argv, directory=None):
    """run(), its errors as replies too."""
    try:
        return run(argv, directory)
    except UsageError as e:
        return {"ok": False, "error": f"{e} (stackctl -h for help)"}
    except NotRunning as e:
        return {"ok": False, "running": False, "error": str(e)}
    except RemoteError as e:
        return {"ok": False, "error": str(e)}


def main(argv=None):
    reply = execute(sys.argv[1:] if argv is None else argv)
    print(json.dumps(reply, indent=2, ensure_ascii=True, default=str))
    return 0 if reply.get("ok") else 1


def _exit(rc):
    """End at once: a listing stuck on a share that stopped answering must not keep the
    command waiting (its thread is a daemon, but the interpreter's shutdown may still wait)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass
    os._exit(rc)


if __name__ == "__main__":
    _exit(main())
