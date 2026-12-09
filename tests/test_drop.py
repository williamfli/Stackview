"""Files and folders dropped on the Files dock: the dock shows the level from which what was
dropped is best moved through (browse.place), and the movie it names opens."""
import os

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent

import make_data
import make_merfish as mm
from helpers import settle, wait_until
from stackview import browse, io_zarr, merfish
from stackview.presets import Settings
from stackview.ui_main import MainWindow


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    r"""<d>\Project\Experiments\H0C1, H1C2 (2 dax movies each), \Project\Analysis, a loose
    folder of movies, a zarr store in a round, a MERlin output, and a text file."""
    d = str(tmp_path_factory.mktemp("drops"))
    p = {"d": d}
    data = make_data.movie()
    exp = os.path.join(d, "Project", "Experiments")
    for rnd in ("H0C1", "H1C2"):
        os.makedirs(os.path.join(exp, rnd))
        for i in range(2):
            make_data.write_dax(os.path.join(exp, rnd, f"Conv_zscan_{i:03d}"), data + i)
    make_data.write_hal_v2(os.path.join(exp, "H1C2", "Conv_zscan_009.zarr"), data)
    os.makedirs(os.path.join(d, "Project", "Analysis"))
    os.makedirs(os.path.join(d, "loose"))
    make_data.write_dax(os.path.join(d, "loose", "beads_1"), data)
    make_data.write_dax(os.path.join(d, "loose", "beads_2"), data)
    with open(os.path.join(d, "loose", "notes.txt"), "w") as f:
        f.write("hello")
    os.makedirs(os.path.join(d, "runs"))
    mm.write(os.path.join(d, "runs", "20220101-merlin"), n=50)
    os.makedirs(os.path.join(d, "empty"))
    p.update(project=os.path.join(d, "Project"), exp=exp, h0=os.path.join(exp, "H0C1"), h1=os.path.join(exp, "H1C2"),
             loose=os.path.join(d, "loose"), merlin=os.path.join(d, "runs", "20220101-merlin"),
             runs=os.path.join(d, "runs"), empty=os.path.join(d, "empty"))
    return p


def place(path):
    return browse.place(path, io_zarr.find_store_root, merfish.is_experiment)


def same(a, b):
    return a is not None and b is not None and browse.path_key(a) == browse.path_key(b)


# ---------------------------------------------------------------------------------- browse.place
def test_a_movie_of_a_round_shows_its_experiment(tree):
    movie = os.path.join(tree["h1"], "Conv_zscan_001.dax")
    w = place(movie)
    assert w["kind"] == "movie" and same(w["root"], tree["exp"]) and same(w["open"], movie)
    inf = os.path.join(tree["h1"], "Conv_zscan_001.inf")
    assert place(inf)["kind"] == "movie" and same(place(inf)["root"], tree["exp"])


def test_a_zarr_store_or_a_file_in_it_is_its_movie(tree):
    store = os.path.join(tree["h1"], "Conv_zscan_009.zarr")
    w = place(store)
    assert w["kind"] == "movie" and same(w["root"], tree["exp"]) and same(w["open"], store)
    inside = next(os.path.join(dp, f) for dp, _, fs in os.walk(store) for f in fs)
    w = place(inside)
    assert w["kind"] == "movie" and same(w["root"], tree["exp"]) and same(w["open"], inside)


def test_a_loose_movie_shows_its_own_folder(tree):
    movie = os.path.join(tree["loose"], "beads_2.dax")
    w = place(movie)
    assert w["kind"] == "movie" and same(w["root"], tree["loose"])


def test_a_round_opens_its_first_movie_among_its_rounds(tree):
    w = place(tree["h1"])
    assert w["kind"] == "round" and same(w["root"], tree["exp"])
    assert same(w["open"], os.path.join(tree["h1"], "Conv_zscan_000.dax"))
    w = place(tree["loose"])                      # a folder of movies that is no round: itself
    assert w["kind"] == "round" and same(w["root"], tree["loose"]) and same(w["open"], os.path.join(tree["loose"], "beads_1.dax"))


def test_an_experiment_a_project_and_other_folders(tree):
    w = place(tree["exp"])
    assert w["kind"] == "experiment" and same(w["root"], tree["exp"]) and w["open"] is None
    w = place(tree["project"])
    assert w["kind"] == "project" and same(w["root"], tree["exp"]) and w["open"] is None
    w = place(tree["empty"])
    assert w["kind"] == "folder" and same(w["root"], tree["empty"]) and w["open"] is None
    w = place(tree["d"])
    assert w["kind"] == "folder" and same(w["root"], tree["d"])


def test_a_merlin_output_and_other_files(tree):
    w = place(tree["merlin"])
    assert w["kind"] == "merfish" and same(w["root"], tree["runs"]) and same(w["open"], tree["merlin"])
    mosaic = os.path.join(tree["merlin"], "GenerateMosaic", "images", "mosaic.tif")
    assert place(mosaic)["kind"] == "movie"
    w = place(os.path.join(tree["loose"], "notes.txt"))
    assert w["kind"] == "file" and w["open"] is None and same(w["root"], tree["loose"])
    with pytest.raises(OSError):
        place(os.path.join(tree["d"], "nothing_here"))


def test_movie_root():
    S = "\\\\server\\share"
    assert browse.movie_root(S + "\\P\\Experiments\\H1C2\\m.zarr") == S + "\\P\\Experiments"
    assert browse.movie_root(S + "\\P\\Experiments\\beads\\m.dax") == S + "\\P\\Experiments"   # in Experiments
    assert browse.movie_root(S + "\\Exp\\H11U12\\m.dax") == S + "\\Exp"                        # named as a round
    assert browse.movie_root(S + "\\tests\\m.dax") == S + "\\tests"
    assert browse.movie_root(S + "\\m.dax") == S + "\\"
    assert browse.movie_root("D:\\H1C2\\m.dax") == "D:\\"


# ------------------------------------------------------------------------------------ the window
@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1200, 800)
    w.show()
    yield w
    w.close()


def drop(win, path, on=None):
    """Drop `path` on the Files dock (as Explorer does) and wait until it is shown."""
    target = win.browser if on is None else on
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(path)])
    at = QPointF(target.rect().center())
    enter = QDragEnterEvent(at.toPoint(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    target.dragEnterEvent(enter)
    assert enter.isAccepted()
    done = []
    gen = win._drop_gen
    target.dropEvent(QDropEvent(at, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    assert wait_until(lambda: win._drop_gen > gen)
    win.browser.model.call(lambda: None, path, lambda job: done.append(1))     # (after the placing job)
    assert wait_until(lambda: bool(done))
    wait_until(lambda: False, 0.05)
    settle(win)


def selected(win):
    return win.browser.tree.currentIndex().data(Qt.DisplayRole)


def test_a_movie_dropped_on_the_dock_opens_in_its_experiment(win, tree):
    movie = os.path.join(tree["h1"], "Conv_zscan_001.dax")
    drop(win, movie)
    assert win.doc is not None and same(win.doc.movie.path, movie)
    assert same(win.browser.root, tree["exp"])
    assert wait_until(lambda: selected(win) == "Conv_zscan_001.dax")
    rounds = [win.browser.model.index(r, 0).data() for r in range(win.browser.model.rowCount())]
    assert rounds == ["H0C1", "H1C2"]
    assert not win.errors


def test_a_round_dropped_on_the_dock_opens_its_first_movie(win, tree):
    win.browser.set_root(tree["d"])               # a root above it: the experiment is the better level
    drop(win, tree["h0"])
    assert same(win.browser.root, tree["exp"])
    assert win.doc is not None and same(win.doc.movie.path, os.path.join(tree["h0"], "Conv_zscan_000.dax"))
    assert wait_until(lambda: selected(win) == "Conv_zscan_000.dax")
    assert np.array_equal(win.planes[0], win.doc.movie.frame(win.doc.file_frame()))


def test_a_project_or_experiment_dropped_shows_the_rounds(win, tree):
    drop(win, tree["project"])
    assert same(win.browser.root, tree["exp"]) and win.doc is None
    assert wait_until(lambda: win.browser.model.rowCount() == 2)
    assert win.browser.path_edit.text() == win.browser.root
    drop(win, tree["loose"])
    assert same(win.browser.root, tree["loose"]) and win.doc.movie.name == "beads_1.dax"
    drop(win, tree["exp"])
    assert same(win.browser.root, tree["exp"])
    assert win.doc.movie.name == "beads_1.dax"    # nothing else opened
    assert same(win.settings.browser_root, tree["exp"])       # remembered for the next session


def test_a_merlin_folder_dropped_opens_with_its_transcripts(win, tree):
    win.merfish.set_enabled(True)
    drop(win, tree["merlin"])
    assert wait_until(lambda: win.merfish.ds is not None and not win.merfish.loading)
    assert same(win.merfish.ds.root, tree["merlin"]) and len(win.spot_layer.spots) == 50
    assert same(win.browser.root, tree["runs"])
    assert wait_until(lambda: selected(win) == "20220101-merlin")


def test_what_cannot_be_shown_leaves_a_note(win, tree):
    drop(win, os.path.join(tree["loose"], "notes.txt"))
    assert win.doc is None and any("notes.txt is not an image stack" in n for n in win.notes())
    assert same(win.browser.root, tree["loose"])
    drop(win, os.path.join(tree["d"], "gone.dax"))
    assert any("gone.dax could not be shown" in n for n in win.notes())
    assert not win.errors


def test_the_path_bar_takes_no_drops_itself(win):
    assert not win.browser.path_edit.acceptDrops() and win.browser.acceptDrops()


def test_a_folder_dropped_on_the_image_is_shown_in_the_dock(win, tree):
    win._open_dropped(tree["project"], QPointF(5, 5))
    assert wait_until(lambda: same(win.browser.root, tree["exp"]))
    assert not win.errors and win.doc is None
    store = os.path.join(tree["h1"], "Conv_zscan_009.zarr")
    win._open_dropped(store, QPointF(5, 5))       # a store is a movie: opened as before
    assert win.doc is not None and same(win.doc.movie.path, store)
