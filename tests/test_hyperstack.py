import numpy as np
import pytest

from helpers import FakeMovie
from stackview import hyperstack as hs
from stackview.document import Document
from stackview.render import lut_from_color

# 0-based source frame per canonical (czt, c fastest) slot, from the real ij-1.54p.jar.
PROBE = {
    (2, 3, 2): {
        "xyczt(default)": list(range(12)),
        "xyctz": [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11],
        "xyzct": [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11],
        "xyztc": [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11],
        "xytcz": [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11],
        "xytzc": [0, 6, 2, 8, 4, 10, 1, 7, 3, 9, 5, 11],
    },
    (3, 2, 4): {
        "xyczt(default)": list(range(24)),
        "xyctz": [0, 1, 2, 12, 13, 14, 3, 4, 5, 15, 16, 17, 6, 7, 8, 18, 19, 20, 9, 10, 11, 21, 22, 23],
        "xyzct": [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11, 12, 14, 16, 13, 15, 17, 18, 20, 22, 19, 21, 23],
        "xyztc": [0, 8, 16, 1, 9, 17, 2, 10, 18, 3, 11, 19, 4, 12, 20, 5, 13, 21, 6, 14, 22, 7, 15, 23],
        "xytcz": [0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15, 19, 23],
        "xytzc": [0, 8, 16, 4, 12, 20, 1, 9, 17, 5, 13, 21, 2, 10, 18, 6, 14, 22, 3, 11, 19, 7, 15, 23],
    },
    (2, 1, 3): {
        "xyczt(default)": [0, 1, 2, 3, 4, 5], "xyctz": [0, 1, 2, 3, 4, 5], "xyzct": [0, 1, 2, 3, 4, 5],
        "xyztc": [0, 3, 1, 4, 2, 5], "xytcz": [0, 3, 1, 4, 2, 5], "xytzc": [0, 3, 1, 4, 2, 5],
    },
}
def _doc(n=12, offset=0):
    """Plane k has constant value k + offset, so pixel values reveal the mapping."""
    return Document(FakeMovie([np.full((3, 4), k + offset, np.uint16) for k in range(n)]))


CASES = [(dims, order, exp) for dims, orders in PROBE.items() for order, exp in orders.items()]


@pytest.mark.parametrize("dims,order,exp", CASES)
def test_reorder_map_matches_imagej(dims, order, exp):
    assert hs.reorder_map(order, *dims).tolist() == exp
    doc = _doc(len(exp))                 # and through the viewer's own position lookup
    doc.to_hyperstack(*dims, order)
    nc, nz, nt = dims
    assert [doc.file_frame(c, z, t) for t in range(nt) for z in range(nz) for c in range(nc)] == exp


@pytest.mark.parametrize("order", hs.ORDERS)
def test_numpy_transpose_equivalence(order):
    nc, nz, nt, Y, X = 3, 4, 5, 2, 2
    frames = np.arange(nc * nz * nt)[:, None, None] * np.ones((Y, X), int)
    n = {"c": nc, "z": nz, "t": nt}
    d1, d2, d3 = order[2:5]
    axes = [d3, d2, d1]
    tzc = frames.reshape(n[d3], n[d2], n[d1], Y, X).transpose(
        axes.index("t"), axes.index("z"), axes.index("c"), 3, 4)
    assert tzc[:, :, :, 0, 0].ravel().tolist() == hs.reorder_map(order, nc, nz, nt).tolist()


@pytest.mark.parametrize("size,c,z,t,err", [
    (1, 1, 1, 1, hs.STACK_REQUIRED),
    (12, 2, 2, 2, hs.SIZE_MISMATCH),
    (12, 0, 3, 2, hs.SIZE_MISMATCH),
    (12, -1, -1, 12, hs.SIZE_MISMATCH),   # ImageJ would accept this; we reject values < 1
    (12, 2, 3, 2, None),
])
def test_validation(size, c, z, t, err):
    if err is None:
        hs.check_dims(size, c, z, t)
        return
    with pytest.raises(hs.HyperstackError) as e:
        hs.check_dims(size, c, z, t)
    assert (e.value.title, e.value.message) == err


def test_auto_size():
    assert hs.auto_size(60, 2, 3) == 10
    assert hs.auto_size(180, 3, 1) == 60
    with pytest.raises(hs.HyperstackError):
        hs.auto_size(61, 2, 3)


def test_order_and_mode_names():
    assert [hs.order_index(o) for o in hs.ORDERS] == list(range(6))
    assert hs.order_index("xyczt") == hs.order_index("default") == 0
    with pytest.raises(ValueError):
        hs.order_index("XYZCT")
    assert [hs.mode_index(m) for m in ("Composite", "color", "GRAYSCALE")] == [1, 2, 3]
    with pytest.raises(ValueError):
        hs.mode_index("xyz")


@pytest.mark.parametrize("nc", range(2, 11))
def test_default_channel_colors_and_mode(nc):
    doc = Document(FakeMovie([np.full((2, 2), i, np.uint16) for i in range(nc * 2)]))
    doc.to_hyperstack(nc, 2, 1, mode="Composite")
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 255, 255),
              (255, 0, 255), (255, 255, 0), (255, 255, 255)] + [(255, 255, 255)] * 2
    assert [tuple(lut_from_color(ch.color)[255]) for ch in doc.channels] == colors[:nc]
    assert doc.mode == (hs.COMPOSITE if nc <= 8 else hs.COLOR)
    assert doc.shown_channels() == (list(range(nc)) if nc <= 8 else [0])


def test_lut_ramp():
    lut = lut_from_color((255, 200, 0))
    assert tuple(lut[128]) == (128, 100, 0) and tuple(lut[255]) == (255, 200, 0)


def test_document_mapping_positions_and_ranges():
    doc = _doc(12, offset=5)
    doc.set_display_range(5, 600)
    doc.set_plane(4)
    doc.to_hyperstack(2, 3, 2, "xyzct", "Color")
    assert (doc.nc, doc.nz, doc.nt, doc.c, doc.z, doc.t) == (2, 3, 2, 0, 0, 0)
    assert doc.mode == hs.COLOR and doc.shown_channels() == [0]
    assert [doc.display_range(c) for c in (0, 1)] == [(5, 600), (5, 600)]
    exp = PROBE[(2, 3, 2)]["xyzct"]
    for k in range(12):
        c, z, t = k % 2, (k // 2) % 3, k // 6
        doc.set_position(c, z, t)
        assert doc.plane()[0, 0] == exp[k] + 5
        assert doc.file_frame() == exp[k]


def test_initial_range_from_displayed_plane():
    doc = _doc(4)
    doc.set_plane(2)
    doc.reset_display_range()          # (2, 2): the plane being displayed
    doc.to_hyperstack(2, 2, 1, mode="Grayscale")
    assert doc.mode == hs.GRAYSCALE
    assert [doc.display_range(c) for c in (0, 1)] == [(2, 2), (2, 2)]


def test_hyperstack_to_stack_keeps_czt_order_and_reconversion_composes():
    doc = _doc(12)
    doc.to_hyperstack(2, 3, 2, "xyzct", "Composite")
    doc.set_position(1, 2, 0)
    assert doc.to_stack()
    assert (doc.nc, doc.nz, doc.nt, doc.hyperstack) == (1, 12, 1, False)
    assert doc.plane_index() == 0                      # ImageJ: a composite comes back at slice 1
    assert doc.frame_map.tolist() == PROBE[(2, 3, 2)]["xyzct"]
    assert doc.remapped
    assert not doc.to_stack()                          # already a plain stack
    doc.to_hyperstack(2, 3, 2)                         # default order: no further shuffle
    assert doc.frame_map.tolist() == PROBE[(2, 3, 2)]["xyzct"]


def test_single_channel_hyperstack_to_stack_keeps_the_plane():
    doc = _doc(12)
    doc.to_hyperstack(1, 3, 4, "xytzc")
    doc.set_position(z=2, t=3)
    k = doc.plane_index()
    assert k == 11 and doc.to_stack() and doc.plane_index() == k


@pytest.mark.parametrize("c,z,t,order", [(2, 3, 2, "xyzct"), (1, 3, 4, "xytzc")])
def test_hyperstack_to_stack_keeps_the_dimensions_for_the_next_dialog(c, z, t, order):
    """ij-1.54p convertHSToStack keeps the image's c, z, t (setOpenAsHyperStack(false) only),
    so the next Stack to Hyperstack proposes them again, not 1 x n x 1."""
    doc = _doc(12)
    assert doc.proposed_dims() == (1, 12, 1)
    doc.to_hyperstack(c, z, t, order, "Composite")
    assert doc.proposed_dims() == (c, z, t)
    doc.to_stack()
    assert (doc.nc, doc.nz, doc.nt) == (1, 12, 1) and doc.proposed_dims() == (c, z, t)
    doc.to_hyperstack(3, 4, 1)
    assert doc.proposed_dims() == (3, 4, 1)


def test_double_conversion_composes_but_a_preset_applies_to_the_file():
    """ImageJ's dialog on a hyperstack reorders the planes as shown (orders compose); a
    saved preset describes the file, so applying it twice gives the same mapping."""
    once = PROBE[(2, 3, 2)]["xyzct"]
    doc = _doc(12)
    doc.to_hyperstack(2, 3, 2, "xyzct", from_file=True)
    assert doc.frame_map.tolist() == once
    doc.to_hyperstack(2, 3, 2, "xyzct", from_file=True)
    assert doc.frame_map.tolist() == once
    doc.to_hyperstack(2, 3, 2, "xyzct")                # the dialog: composes, as in ImageJ
    assert doc.frame_map.tolist() == [once[i] for i in once] == [0, 4, 3, 2, 1, 5, 6, 10, 9, 8, 7, 11]
    doc.to_stack()
    doc.to_hyperstack(2, 3, 2, "xyzct", from_file=True)
    assert doc.frame_map.tolist() == once


def test_single_channel_hyperstack_and_composite_carry_over():
    doc = _doc(6)
    doc.set_display_range(1, 4)
    doc.to_hyperstack(1, 3, 2, "xyztc")
    assert (doc.composite, doc.hyperstack, doc.mode) == (False, True, hs.GRAYSCALE)
    assert doc.display_range() == (1, 4)
    doc.to_stack()
    doc.to_hyperstack(3, 2, 1, mode="Composite")
    doc.set_display_range(10, 20, 2)
    doc.to_hyperstack(2, 3, 1)                         # fewer channels: LUTs carry over
    assert [ch.color for ch in doc.channels] == [(255, 0, 0), (0, 255, 0)]
    assert doc.display_range(1) == (1, 4)


def test_more_than_8_channels_cannot_be_composite():
    doc = _doc(18)
    doc.to_hyperstack(9, 2, 1, mode="Composite")
    assert doc.mode == hs.COLOR and doc.shown_channels() == [0]


def test_reconverting_to_more_channels_keeps_luts_and_copies_channel_1():
    """ij-1.54p: convertStackToHS sets the new dimensions, then CompositeImage.getLuts pads
    the LUT list with copies of channel 1's LUT (colour and display range)."""
    doc = _doc(12)
    doc.to_hyperstack(3, 4, 1, mode="Composite")
    for c, (lo, hi) in enumerate([(1000, 1500), (2000, 2500), (3000, 3500)]):
        doc.set_display_range(lo, hi, c)
    doc.set_position(c=1)
    doc.to_hyperstack(6, 2, 1, mode="Composite")
    red, green, blue = (255, 0, 0), (0, 255, 0), (0, 0, 255)
    assert [(ch.color, ch.lo, ch.hi) for ch in doc.channels] == [
        (red, 1000, 1500), (green, 2000, 2500), (blue, 3000, 3500),
        (red, 1000, 1500), (red, 1000, 1500), (red, 1000, 1500)]
    doc.channels[3].lo = 7                             # copies, not shared with channel 1
    assert doc.channels[0].lo == 1000
    doc.to_hyperstack(2, 6, 1, mode="Composite")       # fewer channels: the first ones kept
    assert [(ch.color, ch.lo, ch.hi) for ch in doc.channels] == [(red, 1000, 1500), (green, 2000, 2500)]
