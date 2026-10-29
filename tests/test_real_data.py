"""Real HAL-4000 data, and the user's everyday session on it.

tests/data/real_hal_dax_crop.* and real_hal_zarr_crop.* are 128x128 crops (x 897-1024,
y 1921-2048) of the first 6 frames of two real HAL movies: 3 interleaved colours (750/647/488
nm, channel fastest) x z-planes. The .dax keeps HAL's raw little-endian layout and its .inf;
the .zarr keeps HAL's zarr-2 metadata (.zgroup, data/.zarray, Blosc lz4 bitshuffle, one
chunk per frame) with only shape/chunks changed. Set STACKVIEW_REAL_FIXTURES to a folder with
the full-size real_hal_6frames.dax / .zarr to also run the 2048x2048 checks.
"""
import json
import os
import shutil

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from helpers import data, external, wait_until
from stackview import hyperstack as hs
from stackview.io_dax import DaxMovie
from stackview.io_open import open_movie
from stackview.io_zarr import ZarrMovie
from stackview.presets import Settings
from stackview.ui_main import MainWindow

CROPS = {
    "real_hal_dax_crop.dax": dict(
        cls=DaxMovie, sums=[31440850, 30478492, 43953757, 31568285, 30276947, 42274160],
        mins=[1632, 1468, 2124, 1611, 1557, 1996], maxs=[48733, 48465, 49268, 48695, 48618, 49383],
        px=[1905, 1800, 2569, 1943, 1917, 2365]),
    "real_hal_zarr_crop.zarr": dict(
        cls=ZarrMovie, sums=[6715286, 23737653, 16548035, 6832216, 23613992, 16151192],
        mins=[251, 1035, 729, 262, 1023, 731], maxs=[46097, 46938, 46555, 46363, 46822, 46975],
        px=[529, 1718, 1192, 484, 1617, 1179]),
}
HAL_PRESET = {"channels": 3, "slices": "auto", "frames": 1, "order": "xyczt(default)", "mode": "Composite"}


@pytest.mark.parametrize("name", list(CROPS))
def test_real_hal_crops_read_exactly(name):
    exp = CROPS[name]
    m = open_movie(data(name))
    assert isinstance(m, exp["cls"]) and m.warnings == []
    assert (m.width, m.height, m.n_frames, m.dtype) == (128, 128, 6, np.uint16)
    frames = [m.frame(t) for t in range(6)]
    assert [int(f.sum(dtype=np.int64)) for f in frames] == exp["sums"]
    assert [int(f.min()) for f in frames] == exp["mins"]
    assert [int(f.max()) for f in frames] == exp["maxs"]
    assert [int(f[7, 100]) for f in frames] == exp["px"]
    m.close()


def run_modal(action):
    QTimer.singleShot(0, lambda: action(QApplication.activeModalWidget()))


@pytest.mark.parametrize("name", list(CROPS))
def test_everyday_session(qapp, tmp_path, name):
    """Open a movie, Stack to Hyperstack with c=3, z=auto, t=1, xyczt, Composite; set the
    limits of each channel; save that as a preset; apply it to the next movie, which has a
    different number of z-planes."""
    src = data(name)
    first = str(tmp_path / ("movie_000" + os.path.splitext(name)[1]))
    copy = shutil.copytree if os.path.isdir(src) else shutil.copyfile
    copy(src, first)
    if first.endswith(".dax"):
        shutil.copyfile(src[:-4] + ".inf", first[:-4] + ".inf")
    win = MainWindow(Settings())
    win.show_error = lambda *a: pytest.fail(f"error dialog {a}")
    win.resize(1000, 800)
    win.show()
    assert win.open_path(first)

    def fill(dlg):
        assert dlg.mode_combo.currentText() == "Color"       # ImageJ's default
        dlg.spins["c"].setValue(3)
        dlg.auto_boxes["z"].setChecked(True)
        dlg.spins["t"].setValue(1)
        dlg.mode_combo.setCurrentText("Composite")
        assert dlg.spins["z"].value() == 2 and dlg.info.styleSheet() == ""
        dlg.accept()
    run_modal(fill)
    win.stack_to_hyperstack()
    d = win.doc
    assert (d.nc, d.nz, d.nt, d.mode) == (3, 2, 1, hs.COMPOSITE)
    assert list(win.dims.sliders) == ["c", "z"]
    sums = CROPS[name]["sums"]
    for z in (1, 0):                                          # channel changes fastest in the file
        win.dims.sliders["z"].setValue(z)
        win.flush()
        assert [int(d.plane(c).sum(dtype=np.int64)) for c in range(3)] == sums[3 * z:3 * z + 3]

    # per-channel limits: Set on channel 1, Auto on channel 2, slider on channel 3
    assert win.contrast.apply_set(1500, 9000)
    win.dims.sliders["c"].setValue(1)
    win.flush()
    win.contrast.auto()
    win.dims.sliders["c"].setValue(2)
    win.flush()
    win.contrast.sliders["Maximum"].setValue(win.contrast.sliders["Maximum"].maximum() // 3)
    limits = [list(d.display_range(c)) for c in range(3)]
    assert limits[0] == [1500, 9000] and len({tuple(x) for x in limits}) == 3
    assert win.canvas.image.format().name.endswith("RGB888")

    # save it as a preset from the dialog (Save Preset..., include the limits), then Cancel
    def save(dlg):
        assert dlg.preset_combo.currentText() == "Last used" and dlg.auto_boxes["z"].isChecked()

        def name_it(sp):
            sp.name_edit.setText("HAL 3 colours")
            assert sp.limits_box.isEnabled()
            sp.limits_box.setChecked(True)
            sp.accept()
        run_modal(name_it)
        assert dlg.save_preset()
        dlg.reject()
    run_modal(save)
    win.stack_to_hyperstack()
    assert [list(d.display_range(c)) for c in range(3)] == limits          # Cancel changed nothing
    stored = json.loads(open(win.settings.path, encoding="utf-8").read())["presets"]["HAL 3 colours"]
    assert stored == {**HAL_PRESET, "limits": [[float(a), float(b)] for a, b in limits]}

    # the next movie: 9 frames = 3 colours x 3 z-planes
    m = open_movie(src)
    frames = np.stack([m.frame(t % 6) for t in range(9)])
    m.close()
    nxt = str(tmp_path / "movie_001.dax")
    frames.astype("<u2").tofile(nxt)
    with open(nxt[:-4] + ".inf", "w") as f:
        f.write("data type = 16 bit integers (binary, little endian)\nframe dimensions = 128 x 128\n"
                "number of frames = 9\n")
    for route in ("menu", "dialog"):
        assert win.open_path(nxt)
        if route == "menu":
            win._fill_preset_menu()
            [act] = [a for a in win.preset_menu.actions() if a.text() == "HAL 3 colours"]
            act.trigger()
        else:
            def pick(dlg):
                dlg.preset_combo.activated.emit(dlg.preset_combo.findText("HAL 3 colours"))
                dlg.accept()
            run_modal(pick)
            win.stack_to_hyperstack()
        d = win.doc
        assert (d.nc, d.nz, d.nt, d.mode) == (3, 3, 1, hs.COMPOSITE)
        assert [list(d.display_range(c)) for c in range(3)] == limits
        assert [d.file_frame(c, 2) for c in range(3)] == [6, 7, 8]
    win.close()


def test_full_size_real_hal_dax():
    m = DaxMovie(external("real_hal_6frames.dax"))
    assert (m.width, m.height, m.n_frames, m.big_endian) == (2048, 2048, 6, False)
    means = [m.frame(t).mean() for t in range(6)]
    assert means == pytest.approx([1979, 1936, 2892, 1986, 1923, 2801], abs=1.5)
    m.close()


def test_full_size_real_hal_zarr():
    m = ZarrMovie(external("real_hal_6frames.zarr"))
    assert (m.array_path, m.n_frames, m.width, m.height, m.dtype) == ("data", 6, 2048, 2048, np.uint16)
    means = [m.frame(t).mean() for t in range(6)]
    assert means == pytest.approx([400, 1449, 997, 406, 1439, 974], abs=1.5)


@pytest.mark.parametrize("name", list(CROPS))
def test_contrast_changes_and_channel_steps_read_nothing_again(qapp, name, monkeypatch):
    """The user's flow on a NAS: every frame read crosses the network. v2: each frame is read
    once, in the background (the planes shown first, then the rest of the movie); B&C
    changes, channel and z steps then redraw from memory."""
    from stackview import ui_main

    reads = []
    real_open = ui_main.open_movie

    def counting_open(*a, **k):
        m = real_open(*a, **k)
        read = m.read_frame
        if os.path.normcase(m.path) == os.path.normcase(data(name)):   # (the other movies of the
            m.read_frame = lambda i: reads.append(i) or read(i)        # folder are read ahead)
        return m
    monkeypatch.setattr(ui_main, "open_movie", counting_open)
    win = MainWindow(Settings())
    win.show_error = lambda *a: pytest.fail(f"error dialog {a}")
    assert win.open_path(data(name))
    assert win.convert(3, 2, 1, 0, hs.COMPOSITE)
    assert wait_until(lambda: not win.loader.busy())
    assert sorted(reads) == list(range(6))          # every frame once
    panel = win.contrast
    for v in (10, 50, 90, 130):
        panel.sliders["Maximum"].setValue(v)
        panel.sliders["Minimum"].setValue(v // 2)
    panel.auto()
    panel.auto()
    panel.reset()
    assert panel.apply_set(1500, 9000, propagate=True)
    assert panel.apply_set(0, 0)                    # (0, 0): the plane's min/max
    win.dims.sliders["c"].setValue(1)
    win.flush()
    panel.auto()
    win._cursor_moved((3, 4))
    win.dims.sliders["z"].setValue(1)
    win.flush()
    win.dims.sliders["z"].setValue(0)
    win.flush()
    assert win.doc.missing_frames() == [] and sorted(reads) == list(range(6))   # nothing read again
    win.close()
