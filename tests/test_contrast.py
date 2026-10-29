"""B&C behaviour against numbers measured on the real ij-1.54p.jar."""
import math

import numpy as np
import pytest

from contrast_images import image_a, image_b, image_c, image_d, image_e
from helpers import FakeMovie
from stackview import contrast as C
from stackview.document import Document
from stackview.render import index8


def make(img, unsigned16=0):
    doc = Document(FakeMovie([img]), unsigned16)
    bc = C.BrightnessContrast()
    stats = C.plane_stats(img)
    bc.setup(stats.min, stats.max, *doc.display_range())
    return doc, bc, stats


def click_auto(doc, bc, stats):
    """What the Auto button does (ContrastPanel.auto)."""
    rng = bc.auto(stats)
    if rng is None:
        bc.reset(*doc.reset_display_range())
    else:
        doc.set_display_range(*rng)
    return doc.display_range() + (bc.auto_threshold,)


def test_stats_image_a():
    img, counts = image_a()
    st = C.plane_stats(img)
    assert (st.pixel_count, st.min, st.max, st.hist_min, st.bin_size) == (10000, 1000.0, 3559.0, 1000.0, 10.0)
    assert st.histogram.tolist() == counts
    assert (counts[20], counts[46], counts[47], counts[130], counts[171], counts[172]) == (4326, 2, 3, 86, 4, 2)


def test_auto_sequence_image_a():
    doc, bc, st = make(image_a()[0])
    assert [click_auto(doc, bc, st) for _ in range(8)] == [
        (1470, 2710, 5000), (1490, 2700, 2500), (1530, 2680, 1250), (1610, 2640, 625),
        (1770, 2560, 312), (2090, 2400, 156), (1000, 3559, 0), (1470, 2710, 5000)]


def test_auto_bins_image_a():
    st = C.plane_stats(image_a()[0])
    at, rng = C.auto_adjust(st, 0)
    assert at == 5000 and rng == (1000 + 47 * 10.0, 1000 + 171 * 10.0)


def test_auto_sequence_image_b_uses_java_rounding():
    doc, bc, st = make(image_b()[0])
    assert st.bin_size == 3.90625 and st.pixel_count == 8192
    assert C.auto_adjust(st, 0) == (5000, (62.5, 812.5))
    assert [click_auto(doc, bc, st) for _ in range(7)] == [
        (63, 813, 5000), (78, 813, 2500), (102, 813, 1250), (156, 805, 625),
        (258, 789, 312), (0, 999, 0), (63, 813, 5000)]


@pytest.mark.parametrize("img,expected", [(image_c(), (777, 777, 0)), (image_e(), (10, 90, 0))])
def test_auto_always_resets(img, expected):
    doc, bc, st = make(img)
    assert [click_auto(doc, bc, st) for _ in range(3)] == [expected] * 3


def test_single_qualifying_bin_falls_back_to_data_range():
    doc, bc, st = make(image_d())
    seq = [click_auto(doc, bc, st) for _ in range(10)]
    assert seq[:8] == [(0, 1000, t) for t in (5000, 2500, 1250, 625, 312, 156, 78, 39)]
    assert seq[8] == (0, 1000, 0)
    assert seq[9] == (0, 1000, 5000)


def test_threshold_cycle():
    at, seq = 0, []
    for _ in range(12):
        at = C.next_auto_threshold(at)
        seq.append(at)
    assert seq == [5000, 2500, 1250, 625, 312, 156, 78, 39, 19, 9, 5000, 2500]


@pytest.mark.parametrize("lo,hi,probe,expected", [
    (0, 255, [0, 100, 255, 256, 65535], [0, 100, 255, 255, 255]),
    (100, 200, [0, 99, 100, 101, 150, 199, 200, 201, 250], [0, 0, 0, 3, 127, 251, 253, 255, 255]),
    (1470, 2710, [1469, 1470, 1471, 2090, 2709, 2710, 2711], [0, 0, 0, 128, 255, 255, 255]),
    (63, 813, [62, 63, 64, 99, 100, 101, 150, 199, 200, 250, 255, 256, 777, 778, 1000],
     [0, 0, 0, 12, 13, 13, 30, 46, 47, 64, 65, 66, 243, 244, 255]),
    (777, 777, [776, 777, 778], [0, 0, 255]),
    (1000, 1000, [1000, 1001], [0, 255]),
    (0, 65535, [99, 150, 199, 777, 1000, 1469, 2090, 2709, 40000, 65535], [0, 1, 1, 3, 4, 6, 8, 11, 156, 255]),
    (0, 1000, [500, 250, 600, 1000, 0], [128, 64, 153, 255, 0]),
])
def test_value_to_8bit(lo, hi, probe, expected):
    a = np.array(probe, np.uint16)
    assert index8(a, lo, hi).tolist() == expected


def test_stored_range_rounding():
    assert C.store_range(62.5, 812.5) == (63, 813)
    assert C.store_range(-0.5, 1.49) == (0, 1)
    assert (round(62.5), round(812.5)) == (62, 812)  # why Python's round() must not be used
    doc = Document(FakeMovie([np.array([[5, 9]], np.uint16)]))
    doc.set_display_range(100, 200)
    assert doc.set_display_range(0, 0) == (5, 9)   # (0, 0) means the plane's min/max


def test_slider_ranges():
    assert C.slider_range(1000.0, 3559.0, 1000.0, 3559.0) == 511
    assert C.slider_range(1000.0, 3559.0, 2090.0, 2400.0) == 851
    assert C.slider_range(0.0, 999.0, 0.0, 999.0) == 499
    assert C.slider_range(777.0, 777.0, 777.0, 777.0) == 256
    assert C.slider_range(0.0, 65535.0, 0.0, 65535.0) == 1024
    assert C.slider_range(0.0, 65535.0, 0.0, 1000.0) == 1706
    for img, sr in ((image_a()[0], 511), (image_b()[0], 499), (image_c(), 256), (image_d(), 500), (image_e(), 256)):
        assert make(img)[1].slider_range == sr


def test_slider_moves_image_a():
    doc, bc, st = make(image_a()[0])
    bc.setup(1000, 3559, 2090, 2400)
    assert bc.slider_range == 851
    assert [bc.scale_down(v) for v in (2090, 2400, 500, 9999)] == [362, 465, 0, 850]
    assert bc.positions()[:2] == (362, 465)
    rng = bc.move_min(100)
    assert rng == (1301.0588235294117, 2400.0) and C.store_range(*rng) == (1301, 2400)
    rng = bc.move_max(50)
    assert math.isclose(rng[0], 1150.5294117647059) and rng[0] == rng[1]
    assert C.store_range(*rng) == (1151, 1151)
    bc.min, bc.max = 1500.0, 2500.0
    rng = bc.move_brightness(300)
    assert rng == pytest.approx((2156.884841363102, 3156.884841363102), abs=1e-9)
    assert C.store_range(*rng) == (2157, 3157)
    bc.min, bc.max = 1500.0, 2500.0
    rng = bc.move_contrast(600)
    assert rng == pytest.approx((1244.3423529411766, 2755.6576470588234), abs=1e-9)
    assert C.store_range(*rng) == (1244, 2756)


def test_brightness_contrast_positions_round_trip():
    bc = C.BrightnessContrast()
    bc.setup(1000, 3559, 1500, 2500)
    b, c = bc.positions()[2:]
    lo, hi = bc.move_brightness(b)
    assert abs((lo + hi) / 2 - 2000) < 5
    bc.setup(1000, 3559, 1000, 1000)  # min == max must not divide by zero
    bc.positions()
    bc.setup(5, 5, 5, 5)
    assert bc.positions() == (0, 0, 0, 0)


@pytest.mark.parametrize("disp,expected", [((0, 100), (0, 0, 255, 0)),      # range below the value
                                           ((1000, 2000), (0, 0, 0, 0)),   # above it
                                           ((777, 777), (0, 0, 0, 0))])    # at it (NaN in Java)
def test_brightness_position_on_a_constant_plane(disp, expected):
    """ImageJ: 1 - (level - dmin) / 0 is +-Infinity (or NaN); the scrollbar clamps it."""
    bc = C.BrightnessContrast()
    bc.setup(777, 777, *disp)
    assert bc.positions() == expected


def _java_bins(values, lo, hi):
    scale = 1.0 / ((hi - lo + 1) / 256)      # ShortStatistics, in doubles like Java
    out = [0] * 256
    for v in values:
        if lo <= v <= hi:
            out[min(int(scale * (v - lo)), 255)] += 1
    return out


@pytest.mark.parametrize("lo,hi", [(17, 114), (0, 195), (1000, 3999), (5, 5)])
def test_plot_histogram_bins_match_imagej(lo, hi):
    values = list(range(lo, hi + 1))
    st = C.plane_stats(np.array(values, np.uint16).reshape(1, -1))
    assert st.histogram.tolist() == _java_bins(values, lo, hi)
    assert C.display_histogram(st, lo, hi).tolist() == _java_bins(values, lo, hi)
    assert C.display_histogram(st, lo - 3, hi + 7).tolist() == _java_bins(values, lo - 3, hi + 7)
    if (lo, hi) == (17, 114):
        assert _java_bins([66], 17, 114)[127] == 1     # (int)127.99999999999999, not 128


def test_typed_limits_beyond_int_range_are_clamped():
    assert C.store_range(-1e19, 1e400) == (C.INT_MIN, C.INT_MAX)
    assert C.store_range(math.nan, 5) == (0, 5)
    doc = Document(FakeMovie([image_e()]))
    doc.set_display_range(-1e19, 100)
    assert doc.display_range() == (C.INT_MIN, 100)
    _, (kind, idx, lut) = doc.render()                 # draws without overflowing
    assert idx.shape == (3, 3)


def test_reset_with_fixed_16bit_range():
    doc, bc, st = make(image_a()[0])
    click_auto(doc, bc, st)
    doc.unsigned16 = 12
    bc.reset(*doc.reset_display_range())
    assert doc.display_range() == (0, 4095)
    assert (bc.default_min, bc.default_max, bc.auto_threshold) == (0, 4095, 0)
    doc.unsigned16 = 0
    bc.reset(*doc.reset_display_range())
    assert doc.display_range() == (1000, 3559)


def test_fixed_range_applies_on_open():
    doc = Document(FakeMovie([image_e()]), unsigned16=12)
    assert doc.display_range() == (0, 4095)


def test_set_values_requires_max_ge_min():
    bc = C.BrightnessContrast()
    assert not bc.set_values(10, 5)
    assert not bc.set_values(math.nan, 5)
    assert bc.set_values(5, 5) and (bc.min, bc.max) == (5, 5)


def test_composite_two_channels_per_channel_ranges():
    a = image_a()[0]
    c2 = ((a.astype(np.int64) - 1000) // 2 + 5).astype(np.uint16)
    doc = Document(FakeMovie([a, c2]))
    doc.to_hyperstack(2, 1, 1, mode="Composite")
    assert [doc.display_range(c) for c in (0, 1)] == [(1000, 3559), (1000, 3559)]
    bc = C.BrightnessContrast()
    st = C.plane_stats(doc.plane())
    bc.setup(st.min, st.max, *doc.display_range())
    click_auto(doc, bc, st)
    assert [doc.display_range(c) for c in (0, 1)] == [(1470, 2710), (1000, 3559)]
    assert bc.auto_threshold == 5000
    doc.set_position(c=1)                               # channel switch: setupNewImage
    st = C.plane_stats(doc.plane())
    bc.setup(st.min, st.max, *doc.display_range())
    assert (bc.default_min, bc.default_max, bc.auto_threshold) == (5, 1284, 0)
    assert doc.display_range() == (1000, 3559)
    click_auto(doc, bc, st)
    assert [doc.display_range(c) for c in (0, 1)] == [(1470, 2710), (240, 860)]
    bc.reset(*doc.reset_display_range())
    assert [doc.display_range(c) for c in (0, 1)] == [(1470, 2710), (5, 1284)]
    doc.unsigned16 = 12
    doc.reset_display_range()
    assert [doc.display_range(c) for c in (0, 1)] == [(0, 4095), (0, 4095)]
    assert doc.set_display_range(10.4, 20.6) == (10, 21)


def test_composite_sum_blend():
    planes = [np.array([[0, 500, 1000, 1000]], np.uint16), np.array([[0, 500, 1000, 0]], np.uint16),
              np.array([[0, 0, 1000, 1000]], np.uint16), np.array([[0, 250, 1000, 600]], np.uint16)]
    doc = Document(FakeMovie(planes))
    doc.to_hyperstack(4, 1, 1, mode="Composite")
    for c in range(4):
        doc.set_display_range(0, 1000, c)
    _, (kind, rgb) = doc.render()
    assert kind == "rgb"
    assert [tuple(p) for p in rgb[0]] == [(0, 0, 0), (192, 192, 64), (255, 255, 255), (255, 153, 255)]


def test_display_histogram_spans_slider_range():
    st = C.plane_stats(image_e())
    h = C.display_histogram(st, 0, 255)
    assert h.sum() == 9 and h[10] == 1 and h[90] == 1
    assert C.display_histogram(st, 50, 60).sum() == 2   # 50 and 60; the rest is off-scale


def _hot_plane(seed=0, hot=40, shape=(256, 256)):
    """Background noise with a few hot pixels near the camera's top, as on HAL planes."""
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(2000, 300, shape), 0, 65535).astype(np.uint16)
    a.ravel()[rng.choice(a.size, hot, replace=False)] = 46000 + rng.integers(0, 15000, hot)
    return a


def _left_out(st, top):
    return int(st.counts[top - int(st.min) + 1:].sum())


def test_the_bc_plot_stops_short_of_a_few_bright_pixels():
    st = C.plane_stats(_hot_plane())
    lo, top = int(st.min), C.plot_top(st)
    assert st.max >= 46000 and top < 5000
    assert 40 <= _left_out(st, top) <= C.PLOT_FEW * st.pixel_count     # the hot pixels (and the noise's last few)
    auto_max = C.auto_adjust(st, 0)[1][1]
    assert (auto_max - lo) / (top - lo) <= C.MARK_AT + 0.01            # Auto's max stays on the plot


@pytest.mark.parametrize("seed", range(6))
def test_the_bc_plot_leaves_out_one_pixel_in_1000_at_most(seed):
    """Whatever the plane: a gap under the bulk (dead pixels), a broad bright signal, a dim
    plane, a long tail; Auto's max given as the display max, as at open."""
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(rng.uniform(150, 3000), rng.uniform(10, 400), (256, 256)), 0, 65535)
    kind = seed % 3
    if kind == 0:
        a.ravel()[:5] = 0
    elif kind == 1:
        m = rng.random(a.shape) < rng.uniform(0.01, 0.1)
        a[m] = rng.uniform(4000, 60000, m.sum())
    else:
        m = rng.random(a.shape) < 0.03
        a[m] += rng.exponential(1500, m.sum())
    a.ravel()[rng.choice(a.size, 20, replace=False)] = rng.integers(30000, 65536, 20)
    st = C.plane_stats(np.clip(a, 0, 65535).astype(np.uint16))
    auto = C.auto_adjust(st, 0)[1]
    for keep in (None, int(round(auto[1])) if auto else None):
        top = C.plot_top(st, keep)
        assert min(int(st.min) + 255, st.max) <= top <= st.max
        assert _left_out(st, top) <= C.PLOT_FEW * st.pixel_count


def test_the_bc_plot_with_dead_pixels_under_a_narrow_background_shows_the_background():
    rng = np.random.default_rng(5)
    for hot in (30000, 33000, 36000, 40000):
        a = np.clip(rng.normal(1600, 30, (256, 256)), 1, 4000).astype(np.uint16)
        a.ravel()[:5] = 0
        a.ravel()[7] = hot
        st = C.plane_stats(a)
        top = C.plot_top(st)
        assert 1650 < top < 2100 and _left_out(st, top) <= C.PLOT_FEW * st.pixel_count


def test_the_bc_plot_keeps_a_broad_bright_signal():
    rng = np.random.default_rng(1)
    a = np.clip(rng.normal(2000, 300, (512, 512)), 0, 65535)
    m = rng.random(a.shape) < 0.1                     # bright cells: 10% of the plane
    a[m] = rng.uniform(4000, 30000, m.sum())
    st = C.plane_stats(a.astype(np.uint16))
    assert C.plot_top(st) == st.max


def test_a_dim_plane_with_hot_pixels_is_cut():
    a = _hot_plane()
    a = (a // 10).astype(np.uint16)                   # background about 200
    a[a > 4000] = 46000
    st = C.plane_stats(a)
    top = C.plot_top(st)
    assert top < 400 and 40 <= _left_out(st, top) <= C.PLOT_FEW * st.pixel_count


def test_the_bc_plot_keeps_a_plane_that_fills_it():
    flat = C.plane_stats(np.linspace(100, 9000, 64 * 256).astype(np.uint16).reshape(64, 256))
    assert C.plot_top(flat) == flat.max
    few = C.plane_stats(np.array([[5, 7, 9, 200]], np.uint16))             # under 256 values
    assert C.plot_top(few) == 200
    assert C.plot_top(C.plane_stats(np.full((8, 8), 700, np.uint16))) == 700
    assert C.plot_top(C.plane_stats(np.zeros((0, 0), np.uint16))) == 0
    a = (100 + np.arange(10000) % 41).astype(np.uint16).reshape(100, 100)
    a[0, 0] = 5000                                    # a bin a value wide at least: lo + 255
    assert C.plot_top(C.plane_stats(a)) == 355


def test_the_bc_plot_reaches_a_display_max_not_far_beyond():
    st = C.plane_stats(_hot_plane())
    lo, top = int(st.min), C.plot_top(st)
    rest = lo + int(np.argmax(st.pixel_count - np.cumsum(st.counts) <= C.PLOT_FEW * st.pixel_count))
    near = lo + int(1.9 * (rest - lo))
    reach = C.plot_top(st, keep=near)
    assert reach > top and (near - lo) / (reach - lo) <= C.MARK_AT + 0.01
    assert C.plot_top(st, keep=lo + int(2.1 * (rest - lo))) == top  # far: off the plot (its label points past it)
    assert C.plot_top(st, keep=int(st.max)) == top             # after Reset (the plane's max)


def test_an_auto_max_on_hot_pixels_does_not_stretch_the_bc_plot():
    a = _hot_plane(hot=0)
    a.ravel()[:40] = 46000                  # one bin of more than N/5000 pixels: Auto's max is there
    st = C.plane_stats(a)
    auto_max = C.auto_adjust(st, 0)[1][1]
    top = C.plot_top(st, keep=int(auto_max))
    assert auto_max > 40000 and top < 5000 and 40 <= _left_out(st, top) <= C.PLOT_FEW * st.pixel_count


def test_the_bc_plot_is_not_cut_for_less_than_half_its_axis():
    a = np.linspace(100, 10000, 128 * 256).astype(np.uint16).reshape(128, 256)
    a[0, 0] = 15000                         # one bright pixel stretches the axis by half: kept
    st = C.plane_stats(a)
    assert C.plot_top(st) == 15000
    a[0, 0] = 40000                         # by four times: left out
    st = C.plane_stats(a)
    assert C.plot_top(st) < 15000 and _left_out(st, C.plot_top(st)) == 1
