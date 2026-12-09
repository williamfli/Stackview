"""Run StackView: python -m stackview [stack.dax | stack.zarr | stack.inf]

The window comes first. On the lab PC every .py/.pyc file Python opens costs ~2 ms (it is
scanned on access; numpy's are opened twice, its .pyc files being checked against their
sources), so the imports are most of the launch: numpy (~1 s) is imported on a thread while
the main thread imports Qt and makes the QApplication (both mostly wait on those opens, side
by side), zarr is not imported at all for HAL's stores (io_zarr), and the window does after
its first paint what it does not need to be drawn (MainWindow._start: numcodecs, on a thread
from the paint on; the listing cache, then the gate's sharing and the remote control)."""
import os
import sys
import threading
import time
import traceback

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")  # before numpy (see __init__)
REMOTE_WAIT_S = 2.0               # the remote control starts once the image is drawn, or after this
REMOTE_POLL_MS = 25
TRUST_NUMPY_PYCS = True           # numpy's .pyc files (conda's) are "checked" ones: at every import Python
#                                   reads each module's source again and compares its hash (~0.2 s of
#                                   the launch here). They are trusted while numpy is imported at launch
#                                   (Python's --check-hash-based-pycs never; they are numpy's own, in its
#                                   RECORD: replaced or removed with it); False: checked as usual


def _preload(movie):
    """The window's heaviest import, numpy, on a thread of its own; then, for a movie given on
    the command line, what its open needs and the window does not (the XML parser of HAL's
    settings, numcodecs for a zarr movie: ~0.5 s; the window also imports them from its first
    paint on: ui_main.preload_openers). A failure is left to the window's own import
    of the module, which reports it."""
    try:
        import _imp
        check = getattr(_imp, "check_hash_based_pycs", None)
        if TRUST_NUMPY_PYCS and check == "default":
            _imp.check_hash_based_pycs = "never"
        try:
            import numpy  # noqa: F401
        finally:
            if check is not None:
                _imp.check_hash_based_pycs = check
        if movie is not None:
            from . import io_zarr, layout     # (not ui_main: Qt's modules are the main thread's)
            layout.preload()
            if not movie.lower().endswith(".dax"):
                io_zarr.preload()
    except Exception:
        pass


def _movie_arg(argv):
    if not argv:
        return None
    # "X.zarr\" on a Windows command line reaches Python as X.zarr" (the \" is read as an
    # escaped quote); file names cannot contain '"', so it is never part of the path.
    # A drive root "D:\" arrives as D: the same way; D: alone would be D's current folder.
    path = argv[0].rstrip('"')
    if len(path) == 2 and path[1] == ":" and path[0].isalpha():
        path += "\\"
    return path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = _movie_arg(argv)
    threading.Thread(target=_preload, args=(path,), daemon=True, name="stackview-preload").start()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("StackView")
    if sys.platform == "win32":        # the taskbar shows StackView's icon, not python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StackView.Viewer")
        except Exception:
            pass
    from .icon import app_icon
    app.setWindowIcon(app_icon())
    from .ui_main import MainWindow    # (waits for numpy, if the thread has not imported it yet)
    win = MainWindow()

    def excepthook(etype, value, tb):  # an unexpected error in a Qt slot: say so, keep running
        traceback.print_exception(etype, value, tb)
        try:
            win.show_error("StackView", f"Unexpected error:\n{etype.__name__}: {value}")
        except Exception:
            pass

    sys.excepthook = excepthook
    win.show()
    servers = []
    shown = time.monotonic()

    def start_remote():           # stackctl (python -m stackview.remote); off, with a note, if it cannot start
        if (win.loading() or not win.started()) and time.monotonic() - shown < REMOTE_WAIT_S:
            QTimer.singleShot(REMOTE_POLL_MS, start_remote)
            return
        try:
            from .ui_remote import RemoteServer
            servers.append(RemoteServer(win))
        except Exception as e:
            win.add_session_note(f"Remote control is off: {e}.")
    # after the window's first paint, once the movie given is drawn (and the Files dock shows
    # the folder remembered): starting the server must delay neither (its imports, ~0.15 s, are
    # made on a thread from the first paint on: ui_main.preload_started; then ~10 ms here)
    win.when_started(start_remote)
    if path is not None:
        win.open_path(path)
    rc = app.exec()
    for server in servers:
        server.stop()             # (already stopped when the window closed)
    from .jobs import gate
    gate.unshare(every=True)      # (likewise: its file in gate\ is removed before os._exit)
    return rc


def _exit(rc):
    """End the process at once: interpreter shutdown would wait for any zarr read still stuck
    on a share that stopped answering (zarr reads in asyncio's executor threads, which are
    joined at exit). The settings are already saved; only the output streams need flushing."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):   # pythonw: no console
            pass
    os._exit(rc if isinstance(rc, int) else 1)


if __name__ == "__main__":
    _exit(main())
