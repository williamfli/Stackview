"""A StackView window for the remote-control tests, run as a process of its own:

    python tests/remote_app.py [--dialog] [movie]

It runs `python -m stackview [movie]` (the test sets STACKVIEW_CONFIG_DIR and offscreen Qt),
and with --dialog opens a modal message box ("Test dialog") at start, once the movie given is
shown (a fixed delay raced the open: the window is drawn ~1.7 s after the launch now, and the
movie's metadata come a moment after the event loop starts). The test steers it with files in
the config dir: `close-dialog` closes the box, `close-window` closes the window."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from stackview import __main__ as app_main  # noqa: E402
from stackview.ui_main import MainWindow  # noqa: E402


def main(argv):
    dialog = "--dialog" in argv
    argv = [a for a in argv if a != "--dialog"]
    app = QApplication(sys.argv[:1])
    cfg = os.environ["STACKVIEW_CONFIG_DIR"]

    def window():
        return next(w for w in app.topLevelWidgets() if isinstance(w, MainWindow))

    def show_dialog():
        win = window()
        if argv and win.doc is None and win.opening_name is not None:
            QTimer.singleShot(50, show_dialog)          # (the movie given first)
            return
        box = QMessageBox(QMessageBox.Information, "Test dialog", "A modal dialog", parent=window())
        poll = QTimer(box)
        poll.timeout.connect(lambda: os.path.exists(os.path.join(cfg, "close-dialog")) and box.done(0))
        poll.start(50)
        box.exec()

    def maybe_close():
        if os.path.exists(os.path.join(cfg, "close-window")):
            window().close()
    if dialog:
        QTimer.singleShot(200, show_dialog)
    closer = QTimer()
    closer.timeout.connect(maybe_close)
    closer.start(50)
    return app_main.main(argv)


if __name__ == "__main__":
    app_main._exit(main(sys.argv[1:]))
