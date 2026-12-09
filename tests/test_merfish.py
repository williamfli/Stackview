"""MERFISH experiments (MERlin output folders): the data layer, TIFF movies, the overlay, the
Genes dock and the remote commands, on a synthetic experiment (make_merfish)."""
import os

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor

import make_merfish as mm
from helpers import settle, wait_until
from stackview import merfish
from stackview.io_open import OpenError, open_movie
from stackview.io_tiff import BlankMovie, TiffMovie
from stackview.presets import Settings
from stackview.ui_main import MainWindow


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("merlin") / "20220101-test")
    return root, mm.write(root)


@pytest.fixture
def win(qapp):
    w = MainWindow(Settings())
    w.merfish.set_enabled(True)        # View > MERFISH Genes (off in a new window)
    w.errors = []
    w.show_error = lambda title, msg: w.errors.append((title, msg))
    w.resize(1200, 800)
    w.show()
    yield w
    w.close()


def opened(win, root):
    assert win.open_path(root) is True
    assert wait_until(lambda: not win.merfish.loading)
    settle(win)
    return win.spot_layer.spots


# ------------------------------------------------------------------------------ the data layer
def test_a_merlin_folder_is_told_by_its_positions_and_export(exp, tmp_path):
    root, _ = exp
    assert merfish.is_experiment(root)
    assert not merfish.is_experiment(os.path.join(root, "GenerateMosaic"))
    assert not merfish.is_experiment(str(tmp_path))
    assert merfish.find_root(os.path.join(root, "GenerateMosaic", "images", "mosaic.tif")) == root
    assert merfish.find_root(str(tmp_path)) is None


def test_dataset_reads_the_small_files(exp):
    root, _ = exp
    ds = merfish.open_dataset(root)
    assert ds.name == "20220101-test"
    assert ds.positions.tolist() == mm.POSITIONS.tolist()
    assert ds.microns_per_pixel == mm.MPP
    assert ds.codebooks == {0: mm.GENES}
    assert ds.mosaic_channels == mm.CHANNELS
    assert ds.mask_kind == "npy"
    assert ds.image_microns_per_pixel == pytest.approx(mm.MOSAIC_UM)
    px, py = ds.to_image(np.array([mm.ORIGIN[0] + 4.0]), np.array([mm.ORIGIN[1] + 6.0]))
    assert (px[0], py[0]) == pytest.approx((2.0, 3.0))


def test_transcripts_are_placed_on_the_mosaic_and_cached(exp):
    root, t = exp
    ds = merfish.open_dataset(root)
    movie = merfish.open_image(ds)
    assert ds.size == mm.SIZE
    said = []
    sp = merfish.load_spots(ds, lambda f, text: said.append(text))
    assert len(sp) == len(t["x"])
    assert [g.name for g in sp.genes] == ["G1", "G2", "G3", "Blank-1"]      # blanks last
    assert [g.blank for g in sp.genes] == [False, False, False, True]
    counts = np.bincount(t["barcode_id"], minlength=4)
    assert [g.count for g in sp.genes] == [counts[0], counts[1], counts[3], counts[2]]
    # every transcript where make_merfish put it (the arrays are sorted by grid cell)
    px, py = mm.to_mosaic(t["global_x"], t["global_y"])
    want = sorted(zip(np.round(px, 3), np.round(py, 3)))
    assert sorted(zip(np.round(sp.px.astype(float), 3), np.round(sp.py.astype(float), 3))) == pytest.approx(want)
    assert sp.z_values.tolist() == [0.0, 1.0]
    # a G1 transcript lies on its bright DAPI pixel
    g1 = np.flatnonzero(sp.gene == 0)[:20]
    dapi = [movie.frame(1 * mm.NZ + z) for z in range(mm.NZ)]
    for i in g1:
        assert dapi[int(sp.zi[i])][int(sp.py[i]), int(sp.px[i])] == 5000
    # the FOV placement is found from the transcripts, flips and all
    a, b, res = sp.affine
    assert a == pytest.approx(mm.A, abs=1e-6) and b == pytest.approx(mm.B, abs=1e-4) and res < 1e-3
    assert sp.fov_size == (mm.FOV, mm.FOV)
    assert any("barcodes.csv" in s for s in said)
    # the second time they come from the cache on this PC (never from the experiment's folder)
    said.clear()
    sp2 = merfish.load_spots(ds, lambda f, text: said.append(text))
    assert said == ["Reading the transcripts kept on this PC"]
    assert np.array_equal(sp2.px, sp.px) and [g.name for g in sp2.genes] == [g.name for g in sp.genes]
    assert sp2.affine[0] == pytest.approx(mm.A, abs=1e-6)
    assert not [n for n in os.listdir(root) if "cache" in n.lower()]


def test_grid_queries(exp):
    root, _ = exp
    ds = merfish.open_dataset(root)
    merfish.open_image(ds)
    sp = merfish.load_spots(ds)
    everything = sp.cells_in(0, 0, *mm.SIZE)
    assert len(sp.sample(everything)) == len(sp)
    shown = np.array([True, False, False, False])
    assert sp.count_in(everything, shown) == sp.genes[0].count
    part = sp.cells_in(10, 10, 20, 20)
    idx = sp.sample(part)
    inside = (sp.px >= 10) & (sp.px < 20) & (sp.py >= 10) & (sp.py < 20)
    assert set(np.flatnonzero(inside)) <= set(idx.tolist())
    half = sp.sample(everything, 0.5)
    assert 0.5 * len(sp) <= len(half) < len(sp) and len(set(half.tolist())) == len(half)   # (rounded up a cell)
    i = 7
    assert sp.nearest(float(sp.px[i]) + 0.5, float(sp.py[i]) + 0.5, 0.01, np.ones(4, bool)) is not None
    assert sp.nearest(-50, -50, 1, np.ones(4, bool)) is None
    text = sp.describe(i)
    assert sp.genes[int(sp.gene[i])].name in text and "FOV" in text and "global" in text


def test_two_codebooks_keep_their_blanks_apart(tmp_path):
    root = str(tmp_path / "two")
    t = mm.write(root, layout="cb", mosaic=False, masks=False, n=200)
    ds = merfish.open_dataset(root)
    assert [cb for cb, _ in ds.exports] == [0, 1] and set(ds.codebooks) == {0, 1}
    movie = merfish.open_image(ds)
    assert isinstance(movie, BlankMovie) and movie.n_frames == 1 and not movie.frame(0).any()
    sp = merfish.load_spots(ds)
    names = [g.name for g in sp.genes]
    assert {"G1", "G2", "G3", "H1", "H2", "H3", "Blank-1 [CB0]", "Blank-1 [CB1]"} >= set(names)
    assert "Blank-1 [CB0]" in names and "Blank-1 [CB1]" in names
    assert len(sp) == len(t["x"])
    # without a mosaic the transcripts lie on a blank image of the experiment's extent
    assert 0 <= sp.px.min() and sp.px.max() < movie.width and 0 <= sp.py.min() and sp.py.max() < movie.height


def test_a_csv_without_global_positions_says_so(tmp_path):
    root = str(tmp_path / "bad")
    mm.write(root, mosaic=False, masks=False, n=10)
    with open(os.path.join(root, "ExportBarcodes", "barcodes.csv"), "w") as f:
        f.write("barcode_id,x,y,fov\n1,2,3,0\n")
    ds = merfish.open_dataset(root)
    merfish.open_image(ds)
    with pytest.raises(merfish.MerfishError, match="no column for gx, gy"):
        merfish.load_spots(ds)


def test_cell_boundaries_of_a_mask(exp):
    root, _ = exp
    ds = merfish.open_dataset(root)
    labels, nz = merfish.read_mask(ds, 2, 1)
    assert nz == mm.NZ and labels.shape == (mm.FOV, mm.FOV) and labels.max() == 3
    x, y = merfish.boundary_pixels(labels)
    assert len(x) == 2 * 20 + 2 * 10 - 4                   # the rim of a 20 x 10 rectangle
    assert x.min() == 30 and x.max() == 49 and y.min() == 10 and y.max() == 19


# ---------------------------------------------------------------------------------- TIFF movies
def test_a_plain_tiff_opens_as_a_movie(tmp_path):
    import tifffile
    data = (np.arange(5 * 6 * 7, dtype=np.uint16) * 3).reshape(5, 6, 7)
    p = str(tmp_path / "stack.tif")
    tifffile.imwrite(p, data)
    m = open_movie(p)
    assert isinstance(m, TiffMovie) and (m.n_frames, m.height, m.width) == (5, 6, 7)
    assert not hasattr(m, "merfish") and not hasattr(m, "layout")
    for i in range(5):
        assert np.array_equal(m.frame(i), data[i])
    assert m.describe() == "tiff"


def test_an_imagej_hyperstack_tells_its_layout(tmp_path):
    import tifffile
    data = np.arange(2 * 3 * 2 * 4 * 5, dtype=np.uint16).reshape(2, 3, 2, 4, 5)        # T Z C Y X
    p = str(tmp_path / "hyper.tif")
    tifffile.imwrite(p, data, imagej=True, metadata={"axes": "TZCYX"})
    m = open_movie(p)
    assert (m.layout.c, m.layout.z, m.layout.t, m.layout.source) == (2, 3, 2, "tiff")
    assert np.array_equal(m.frame(7), data.reshape(-1, 4, 5)[7])


def test_a_compressed_or_8_bit_tiff_is_decoded(tmp_path):
    import tifffile
    data = (np.arange(3 * 8 * 9) % 251).astype(np.uint8).reshape(3, 8, 9)
    p = str(tmp_path / "small.tif")
    tifffile.imwrite(p, data, compression="zlib")
    m = open_movie(p)
    assert m.describe() == "tiff, compressed" and m.dtype == np.uint16
    assert np.array_equal(m.frame(2), data[2])


def test_what_is_not_a_movie_says_so(tmp_path):
    p = tmp_path / "notes.tif"
    p.write_bytes(b"not a tiff at all")
    with pytest.raises(ValueError, match="could not be read as a TIFF"):
        open_movie(str(p))
    with pytest.raises(OpenError, match="MERlin output folder"):
        open_movie(str(tmp_path))


def test_the_mosaic_opens_as_its_experiment(exp):
    root, _ = exp
    for path in (root, os.path.join(root, "GenerateMosaic", "images", "mosaic.tif")):
        m = open_movie(path)
        assert m.merfish.root == root and m.name == "mosaic.tif"
        lay = m.layout
        assert (lay.c, lay.z, lay.t, lay.order, lay.source) == (3, 2, 1, 2, "merlin")
        assert lay.names == mm.CHANNELS and lay.shown == (1,) and lay.colors[1] == (255, 255, 255)
        assert lay.describe() == "MERlin mosaic: 3 channels (bit1/DAPI/polyT), 2 z"


# ------------------------------------------------------------------------------------ the window
def test_an_experiment_opens_with_its_transcripts(win, exp):
    root, t = exp
    sp = opened(win, root)
    d = win.doc
    assert (d.nc, d.nz, d.nt) == (3, 2, 1) and d.channel_names() == mm.CHANNELS
    assert d.active == [False, True, False] and d.c == 1            # the nuclei, in grey
    assert d.channels[1].color == (255, 255, 255)
    # z fastest in the file: channel 1 (DAPI) at z 2 is file frame 1 * 2 + 1
    win.set_position(z=1)
    assert d.file_frame() == 3 and int(win.planes[1][0, 0]) == 100 + 1000 + 10
    assert win.layout_label.text() == "MERlin mosaic: 3 channels (bit1/DAPI/polyT), 2 z"
    assert len(sp) == len(t["x"]) and win.canvas.overlay is win.spot_layer
    assert win.genes_dock.isVisible()
    assert "400 transcripts, 3 genes and 1 blanks, 4 FOVs" in win.genes.title.text()
    names = [win.genes.tree.topLevelItem(i).text(0) for i in range(win.genes.tree.topLevelItemCount())]
    assert sorted(names) == ["Blank-1", "G1", "G2", "G3"]
    assert win.spot_layer.shown.tolist() == [True, True, True, False]      # blanks are not drawn at first
    assert win.browser.root == os.path.dirname(root)                         # the folder above it
    assert not win.errors and not [n for n in win.notes() if "MERFISH" in n]


def overlay_colors(win):
    """The distinct colours (r, g, b) the overlay draws, opaque pixels only."""
    win.canvas.repaint()
    img = win.spot_layer._image
    a = np.frombuffer(img.bits(), np.uint32).reshape(img.height(), img.bytesPerLine() // 4)
    px = a[(a >> 24) == 255]
    return {((int(v) >> 16) & 255, (int(v) >> 8) & 255, int(v) & 255) for v in np.unique(px)}


def test_transcripts_are_drawn_where_they_are_in_their_genes_colours(win, exp):
    root, _ = exp
    sp = opened(win, root)
    layer, c = win.spot_layer, win.canvas
    win.merfish.set_options(opacity=1.0, size=3)
    win.merfish.set_genes(only=["G1"])
    assert win.genes.tree.findItems("G2", Qt.MatchExactly)[0].checkState(0) == Qt.Unchecked
    colors = overlay_colors(win)
    assert sp.genes[0].color in colors and sp.genes[1].color not in colors
    assert layer.in_view == sp.genes[0].count and layer.share == 1.0
    assert f"In view: {sp.genes[0].count:,} transcripts" in win.genes.view_label.text()
    # a G1 transcript's dot lies on its place in the widget
    i = int(np.flatnonzero(sp.gene == 0)[0])
    at = QPointF(c.offset.x() + (float(sp.px[i]) + 0.5) * c.zoom, c.offset.y() + (float(sp.py[i]) + 0.5) * c.zoom)
    got = QColor(layer._image.pixel(int(at.x()), int(at.y())))
    assert (got.red(), got.green(), got.blue()) == sp.genes[0].color
    # all genes, blanks too
    win.merfish.set_genes(everything=True, blanks=True)
    assert {g.color for g in sp.genes} <= overlay_colors(win)
    # this z only
    win.merfish.set_options(z_only=True)
    win.set_position(z=0)
    win.canvas.repaint()
    assert layer.in_view == int((sp.zi == 0).sum())
    win.set_position(z=1)
    win.canvas.repaint()
    assert layer.in_view == int((sp.zi == 1).sum())
    # hidden
    win.merfish.set_options(show_spots=False)
    assert not overlay_colors(win)
    assert win.genes.view_label.text() == "Transcripts hidden"


def test_the_genes_dock_ticks_search_and_colours(win, exp, monkeypatch):
    root, _ = exp
    sp = opened(win, root)
    panel, layer = win.genes, win.spot_layer
    item = panel.tree.findItems("G2", Qt.MatchExactly)[0]
    item.setCheckState(0, Qt.Unchecked)
    assert layer.shown.tolist() == [True, False, True, False]
    panel.none_button.click()
    assert not layer.shown.any()
    panel.search.setText("g")                    # All acts on the genes listed
    assert [panel.tree.topLevelItem(i).isHidden() for i in range(4)].count(True) == 1     # Blank-1
    panel.all_button.click()
    assert layer.shown.tolist() == [True, True, True, False]
    panel.search.setText("")
    panel.invert_button.click()
    assert layer.shown.tolist() == [False, False, False, True]
    monkeypatch.setattr(panel, "choose_color", lambda current, name: QColor(1, 2, 3))
    panel._pick_color(item, 0)
    assert sp.genes[1].color == (1, 2, 3)
    panel.all_button.click()
    win.merfish.set_options(opacity=1.0)
    assert (1, 2, 3) in overlay_colors(win)
    panel.size_spin.setValue(9)
    panel.fov_box.setChecked(True)
    assert layer.size == 9 and layer.show_fovs


def test_a_click_picks_the_transcript_under_it(win, exp):
    root, _ = exp
    sp = opened(win, root)
    c = win.canvas
    i = 11
    win.merfish.set_genes(everything=True, blanks=True)
    c.clicked.emit((float(sp.px[i]) + 0.5, float(sp.py[i]) + 0.5))
    picked = win.spot_layer.picked
    assert picked is not None
    assert (sp.px[picked], sp.py[picked]) == (sp.px[i], sp.py[i]) or picked == i
    assert win.genes.picked_label.text() == sp.describe(picked)
    c.clicked.emit((-100.0, -100.0))
    assert win.spot_layer.picked is None and win.genes.picked_label.text() == ""


def test_the_transcripts_turn_with_a_rotated_view(win, exp):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor
    from PySide6.QtTest import QTest
    root, _ = exp
    sp = opened(win, root)
    c, layer = win.canvas, win.spot_layer
    win.merfish.set_genes(everything=True, blanks=True)
    win.rotate_view(+1)
    settle(win)
    i = 11
    u, v = c.view_xy(float(sp.px[i]) + 0.5, float(sp.py[i]) + 0.5)
    assert (u, v) == (c.size_px.height() - float(sp.py[i]) - 0.5, float(sp.px[i]) + 0.5)
    at = QPoint(int(c.offset.x() + u * c.zoom), int(c.offset.y() + v * c.zoom))
    assert QColor.fromRgba(layer._render(c, c.width(), c.height()).pixel(at)).alpha() > 0   # drawn where the pixel is shown
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, at)
    k = layer.picked
    assert k is not None and abs(sp.px[k] - sp.px[i]) <= 2 / c.zoom + 1 and abs(sp.py[k] - sp.py[i]) <= 2 / c.zoom + 1


def test_a_click_on_the_canvas_is_no_drag(win, exp):
    from PySide6.QtTest import QTest
    root, _ = exp
    opened(win, root)
    got = []
    win.canvas.clicked.connect(got.append)
    centre = win.canvas.rect().center()
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, centre)
    assert len(got) == 1
    x, y = got[0]
    assert 0 <= x <= mm.SIZE[0] and 0 <= y <= mm.SIZE[1]
    QTest.mousePress(win.canvas, Qt.LeftButton, Qt.NoModifier, centre)
    QTest.mouseMove(win.canvas, centre + QPointF(40, 0).toPoint())
    QTest.mouseRelease(win.canvas, Qt.LeftButton, Qt.NoModifier, centre + QPointF(40, 0).toPoint())
    assert len(got) == 1                         # a drag pans


def test_fov_outlines_and_cell_boundaries(win, exp):
    root, _ = exp
    sp = opened(win, root)
    layer = win.spot_layer
    polys = layer.fov_polygons()
    assert polys.shape == (4, 4, 2)
    # FOV 3 covers global 32..64 in x and y: mosaic pixels (32 + 10) / 2 .. and (32 + 6) / 2 ..
    lo, hi = polys[3].min(axis=0), polys[3].max(axis=0)
    assert lo == pytest.approx((21.0, 19.0)) and hi == pytest.approx((37.0, 35.0))
    win.merfish.set_genes(everything=False)
    win.merfish.set_options(show_cells=True, show_fovs=True)
    win.canvas.repaint()
    assert wait_until(lambda: len(layer.boundaries) == 4 and all(v not in (None, False)
                                                                 for v in layer.boundaries.values()))
    # the cell of FOV 0 (x 30..49, y 10..19) lies where the FOV placement puts it
    bx, by = layer.boundaries[(0, win.doc.z)]
    gx, gy = mm.to_global(np.zeros(4, int), np.array([30.0, 49.0, 30.0, 49.0]), np.array([10.0, 10.0, 19.0, 19.0]))
    wx, wy = mm.to_mosaic(gx, gy)
    assert bx.min() == pytest.approx(wx.min(), abs=1e-3) and bx.max() == pytest.approx(wx.max(), abs=1e-3)
    assert by.min() == pytest.approx(wy.min(), abs=1e-3) and by.max() == pytest.approx(wy.max(), abs=1e-3)
    assert (255, 255, 255) in overlay_colors(win)
    assert sp.affine is not None


def test_another_movie_or_close_ends_the_experiment(win, exp, gen):
    root, _ = exp
    opened(win, root)
    assert win.open_path(gen["le"]) is True
    assert win.merfish.ds is None and win.canvas.overlay is None and not win.genes_dock.isVisible()
    assert win.spot_layer.spots is None
    opened(win, root)
    win.close_document()
    assert win.merfish.ds is None and not win.genes_dock.isVisible()


def test_transcripts_that_cannot_be_read_leave_the_image(win, tmp_path):
    root = str(tmp_path / "bad")
    mm.write(root, masks=False, n=10)
    with open(os.path.join(root, "ExportBarcodes", "barcodes.csv"), "w") as f:
        f.write("barcode_id,x,y,fov\n1,2,3,0\n")
    assert win.open_path(root) is True
    assert wait_until(lambda: not win.merfish.loading)
    assert win.doc is not None and win.spot_layer.spots is None
    assert any("could not be read" in n for n in win.notes())


def test_many_transcripts_are_sampled(win, exp, monkeypatch):
    from stackview import ui_merfish
    root, _ = exp
    sp = opened(win, root)
    monkeypatch.setattr(ui_merfish, "CAP", 100)
    win.spot_layer.changed()
    win.canvas.repaint()
    layer = win.spot_layer
    genes = sum(g.count for g in sp.genes if not g.blank)
    assert layer.share < 1 and layer.in_view == genes                     # (counted, though only a sample is drawn)
    assert "about" in win.genes.view_label.text() and "drawn)" in win.genes.view_label.text()
    assert len(sp) == 400


# ---------------------------------------------------------------------------------------- remote
def cli(*argv):
    """stackctl's reply (remote.execute on a thread; this thread runs the event loop)."""
    import json
    import threading
    import time

    from PySide6.QtWidgets import QApplication

    from stackview import remote
    assert "pytest" in os.environ["STACKVIEW_CONFIG_DIR"]    # never the user's windows
    box = {}
    th = threading.Thread(target=lambda: box.setdefault("r", remote.execute([str(a) for a in argv])))
    th.start()
    while th.is_alive():
        QApplication.processEvents()
        time.sleep(0.001)
    QApplication.processEvents()
    return json.loads(json.dumps(box["r"]))


def test_stackctl_opens_an_experiment_and_sets_its_genes(win, exp):
    from stackview.ui_remote import RemoteServer
    root, _ = exp
    win.server = RemoteServer(win)
    assert win.server.serving
    r = cli("open", root, "--no-raise")
    assert r["ok"] and r["movie"]["name"] == "mosaic.tif" and r["merfish"]["folder"] == root
    assert r["channel_names"] == mm.CHANNELS and r["active_channels"] == [2]
    r = cli("genes", "--no-raise")              # waits for the transcripts; lists the genes
    assert r["ok"] and r["merfish"]["transcripts"] == 400 and r["merfish"]["genes_shown"] == "all"
    assert {g["name"]: g["shown"] for g in r["genes"]} == {"G1": True, "G2": True, "G3": True, "Blank-1": False}
    r = cli("genes", "--only", "g2", "--size", 7, "--fovs", "on", "--no-raise")
    assert r["ok"] and r["merfish"]["genes_shown"] == ["G2"] and r["merfish"]["dot_size"] == 7
    assert r["merfish"]["fov_outlines"] is True and "genes" not in r
    assert r["merfish"]["in_view"] == win.spot_layer.spots.genes[1].count
    assert win.genes.size_spin.value() == 7 and win.genes.fov_box.isChecked()
    r = cli("genes", "--show", "nope", "--no-raise")
    assert not r["ok"] and "no such gene: nope" in r["error"]
    r = cli("genes", "--all", "--blanks", "on", "--no-raise")
    assert r["merfish"]["genes_shown"] == "all" and r["merfish"]["blanks_shown"] == 1
    # the view: one FOV, a zoom about a pixel, fit
    r = cli("view", "--fov", 3, "--no-raise")
    assert r["ok"] and not r["fit"]
    c = win.canvas
    centre = ((c.width() / 2 - c.offset.x()) / c.zoom - 0.5, (c.height() / 2 - c.offset.y()) / c.zoom - 0.5)
    assert centre == pytest.approx((29.0, 27.0), abs=0.01)       # FOV 3: mosaic pixels 21..37, 19..35
    r = cli("view", "--zoom", 10, "--x", 5, "--y", 6, "--no-raise")
    assert r["ok"] and r["zoom"] == 10
    assert c.offset.x() == pytest.approx(c.width() / 2 - 55) and c.offset.y() == pytest.approx(c.height() / 2 - 65)
    assert cli("view", "--fov", 9, "--no-raise")["error"] == "FOV numbers go from 0 to 3"
    r = cli("view", "--fit", "--no-raise")
    assert r["ok"] and r["fit"]
    # the folder again: the experiment shown stays (not read again)
    spots = win.spot_layer.spots
    assert cli("open", root, "--no-raise")["ok"] and win.spot_layer.spots is spots


def test_stackctl_genes_needs_an_experiment(win, gen):
    from stackview.ui_remote import RemoteServer
    win.server = RemoteServer(win)
    assert win.open_path(gen["le"]) is True
    r = cli("genes", "--no-raise")
    assert not r["ok"] and "not a MERFISH experiment" in r["error"]
    assert cli("status")["merfish"] is None


def test_genes_are_off_until_asked_for(qapp, exp):
    """A MERlin output opens as its image alone; View > MERFISH Genes reads and draws the
    transcripts, in a dock to the right of B&C."""
    root, t = exp
    w = MainWindow(Settings())
    w.resize(1400, 800)
    w.show()
    try:
        assert not w.genes_action.isChecked() and not w.merfish.enabled
        assert w.open_path(root) is True
        settle(w)
        assert w.merfish.ds is not None and not w.merfish.loading
        assert w.spot_layer.spots is None and w.canvas.overlay is None and not w.genes_dock.isVisible()
        assert w.merfish.status()["genes_on"] is False and w.merfish.status()["transcripts"] is None
        w.genes_action.trigger()
        assert w.merfish.enabled and w.genes_dock.isVisible()
        assert wait_until(lambda: not w.merfish.loading)
        settle(w)
        assert len(w.spot_layer.spots) == len(t["x"]) and w.canvas.overlay is w.spot_layer
        assert w.genes_dock.geometry().left() >= w.contrast_dock.geometry().right()      # its own column
        assert w.genes_dock.geometry().left() >= w.channels_dock.geometry().right()
        w.genes_action.trigger()                      # off: the image alone, the transcripts kept
        assert not w.genes_dock.isVisible() and w.canvas.overlay is None and w.spot_layer.spots is not None
        w.merfish.set_enabled(True)                   # on again at once (and the menu follows)
        assert w.genes_action.isChecked() and w.genes_dock.isVisible() and not w.merfish.loading
        w.close_document()
        assert not w.genes_dock.isVisible() and w.merfish.enabled
        assert w.open_path(root) is True              # it stays on for the next experiment
        assert wait_until(lambda: w.spot_layer.spots is not None)
    finally:
        w.close()
