import numpy as np

from helpers import FakeMovie
from stackview import hyperstack as hs
from stackview.document import Document
from stackview.render import GRAY_LUT, index8, lut_from_color


def test_uint16_table_matches_formula():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 65536, size=(50, 70), dtype=np.uint16)
    for lo, hi in ((0, 65535), (100, 4000), (3000, 3000), (-50, 20)):
        scale = 256.0 / (hi - lo + 1)
        ref = np.minimum((np.maximum(a.astype(np.int64) - lo, 0) * scale + 0.5).astype(np.int64), 255)
        assert np.array_equal(index8(a, lo, hi), ref)


def test_color_and_gray_modes_render_indexed():
    planes = [np.full((2, 2), 100, np.uint16), np.full((2, 2), 200, np.uint16)]
    doc = Document(FakeMovie(planes))
    doc.to_hyperstack(2, 1, 1, mode="Color")
    doc.set_position(c=1)
    shown, (kind, idx, lut) = doc.render()
    assert kind == "indexed" and list(shown) == [1]
    assert np.array_equal(lut, lut_from_color((0, 255, 0)))
    doc.to_hyperstack(2, 1, 1, mode="Grayscale")
    _, (_, _, lut) = doc.render()
    assert np.array_equal(lut, GRAY_LUT)
    doc.to_hyperstack(2, 1, 1, mode="Composite")
    shown, (kind, rgb) = doc.render()
    assert kind == "rgb" and list(shown) == [0, 1]


def test_composite_sum_equals_lut_sum_reference():
    from stackview.render import composite_sum
    rng = np.random.default_rng(1)
    colors = [hs.channel_color(i) for i in range(8)]
    planes = [rng.integers(0, 4000, (30, 40), dtype=np.uint16) for _ in range(8)]
    ranges = [(int(lo), int(lo) + int(w)) for lo, w in zip(rng.integers(0, 2000, 8), rng.integers(0, 2000, 8))]
    for n in (1, 2, 4, 8):
        ref = np.zeros((30, 40, 3), np.int64)
        for p, (lo, hi), col in zip(planes[:n], ranges[:n], colors[:n]):
            ref += lut_from_color(col)[index8(p, lo, hi)]
        got = composite_sum(planes[:n], ranges[:n], colors[:n])
        assert got.dtype == np.uint8 and np.array_equal(got, np.minimum(ref, 255))
