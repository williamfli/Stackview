"""The layout a movie opens with: HAL's settings file (<basename>.xml), else a guess of the
channel count from pixel values."""
import os

import numpy as np
import pytest

from helpers import data
from make_data import movie as pattern_movie
from stackview import layout as lp
from stackview.contrast import plane_stats
from stackview.io_open import open_movie

ZSCAN = data("zscan")
DAX1 = os.path.join(ZSCAN, "dax_set", "Experiments", "H1U2", "Conv_zscan_007.dax")
DAX2 = os.path.join(ZSCAN, "dax_set", "Experiments", "H2U3", "Conv_zscan_007.dax")
ZARR1 = os.path.join(ZSCAN, "zarr_set", "Experiments", "H11C12", "Conv_zscan_000.zarr")
ZARR2 = os.path.join(ZSCAN, "zarr_set", "Experiments", "H12C13", "Conv_zscan_000.zarr")
FIXTURES = {DAX1: (3, 60), DAX2: (3, 60), ZARR1: (3, 40), ZARR2: (3, 40)}
REAL_XML = ZARR1[:-5] + ".xml"
SHUTTERS = r"C:\Users\scope\Documents\storm_control\hal4000\shutter_750_647_488_s40.xml"


def stack_of(path):
    m = open_movie(path)
    try:
        return np.stack([m.frame(i) for i in range(m.n_frames)])
    finally:
        m.close()


@pytest.fixture(scope="module")
def stacks():
    return {p: stack_of(p) for p in FIXTURES}


def guess(frames, features="stats"):
    """The app's guess: features of the sampled middle frames, then infer_channels."""
    feat = (lambda a: lp.stats_features(plane_stats(a))) if features == "stats" else lp.frame_features
    return lp.infer_channels([feat(frames[i]) for i in lp.sample_frames(len(frames))])


# ---- HAL settings ------------------------------------------------------------------------------
@pytest.mark.parametrize("movie,xml", [
    (r"X:\a\Conv_zscan_000.dax", r"X:\a\Conv_zscan_000.xml"),
    (r"X:\a\Conv_zscan_000.zarr", r"X:\a\Conv_zscan_000.xml"),
    ("X:\\a\\Conv_zscan_000.zarr\\", r"X:\a\Conv_zscan_000.xml"),
    (r"X:\a\Conv_zscan_000.ZARR", r"X:\a\Conv_zscan_000.xml"),
    (r"X:\a\Conv_zscan_000.inf", r"X:\a\Conv_zscan_000.xml"),
    (r"X:\a\store_folder", r"X:\a\store_folder.xml"),
    (r"\\server\share\E\H1U2\Conv_zscan_007.dax", r"\\server\share\E\H1U2\Conv_zscan_007.xml"),
])
def test_settings_path(movie, xml):
    assert os.path.normcase(lp.settings_path(movie)) == os.path.normcase(xml)


@pytest.mark.parametrize("path", list(FIXTURES))
def test_the_real_movies_layout_comes_from_their_settings(path):
    c, z = FIXTURES[path]
    m = open_movie(path)
    s = lp.read_settings(m.path)
    lay, why = lp.layout_from_settings(s, m.n_frames)
    assert (lay.c, lay.z, lay.t, lay.names, lay.note, why) == (c, z, 1, ["750", "647", "488"], "", "")
    assert lay.describe() == f"HAL settings: 3 channels (750/647/488), {z} z"
    assert s.lock_mode == "Hardware Z Scan" and s.z_offsets.size == m.n_frames


@pytest.mark.parametrize("pick", [os.path.join(ZARR1, "data", "5.0.0"), os.path.join(ZARR1, ".zgroup"),
                                  ZARR1[:-5] + ".inf", DAX1[:-4] + ".inf"])
def test_any_way_of_opening_the_movie_finds_its_settings(pick):
    m = open_movie(pick)
    lay, _ = lp.layout_from_settings(lp.read_settings(m.path), m.n_frames)
    assert (lay.c, lay.t) == (3, 1)


def real_text():
    return open(REAL_XML, "rb").read().decode("latin-1")


def with_z(z=None, mode="Hardware Z Scan", drop_mode=False, drop_z=False, text=None):
    t = text if text is not None else real_text()
    if drop_mode:
        t = t.replace('    <lock_mode type="string">Hardware Z Scan</lock_mode>\r\n', "")
        assert "lock_mode" not in t
    else:
        t = t.replace(">Hardware Z Scan<", f">{mode}<")
    start = t.index('<z_offsets type="string">') + len('<z_offsets type="string">')
    end = t.index("</z_offsets>")
    if drop_z:
        t = t[:t.index("<z_offsets")] + t[end + len("</z_offsets>"):]
    elif z is not None:
        t = t[:start] + z + t[end:]
    return t.encode("latin-1")


Z120 = ",".join(str(v) for v in np.repeat(np.arange(40) * 0.25, 3))
BILLION_LAUGHS = (b'<?xml version="1.0"?><!DOCTYPE l [<!ENTITY a "aaaaaaaaaa">'
                  b'<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"><!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">'
                  b'<!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;"><!ENTITY e "&d;&d;&d;&d;&d;&d;&d;&d;&d;&d;">'
                  b'<!ENTITY f "&e;&e;&e;&e;&e;&e;&e;&e;&e;&e;"><!ENTITY g "&f;&f;&f;&f;&f;&f;&f;&f;&f;&f;">'
                  b'<!ENTITY h "&g;&g;&g;&g;&g;&g;&g;&g;&g;&g;">]><settings>&h;</settings>')
VARIANTS = [
    # (label, xml bytes or None (no file), n_frames, expected (c, z, t) or None, text in the reason/note)
    ("garbage", b"\x00\x01not xml at all", 120, None, "m.xml could not be read: not well-formed"),
    ("truncated", None, 120, None, "m.xml could not be read: unclosed token: line 70"),
    ("root is not settings", b'<?xml version="1.0"?><parameters><a>1</a></parameters>', 120, None,
     "m.xml could not be read: not a HAL settings file (root <parameters>)"),
    ("oversized", b"<settings>" + b" " * (lp.MAX_XML_BYTES + 10) + b"</settings>", 120, None,
     "m.xml could not be read: larger than 1 MB"),
    ("billion laughs", BILLION_LAUGHS, 120, None, "m.xml could not be read"),
    ("no file", "absent", 120, None, "no HAL settings file"),
    ("lock_mode missing", "drop_mode", 120, None, "no lock mode"),
    ("Always On", "Always On", 120, None, "lock mode 'Always On'"),
    ("case and spaces", "  hardware z SCAN ", 120, (3, 40, 1), ""),
    ("z tag missing", "drop_z", 120, None, "z_offsets empty"),
    ("z empty", "", 120, None, "z_offsets empty"),
    ("trailing comma", Z120 + ",", 120, None, "z_offsets unreadable"),
    ("junk value", "0,0,0,abc", 120, None, "z_offsets unreadable"),
    ("range step 0", "0:10:0:3", 120, None, "z_offsets unreadable"),
    ("HAL range syntax", "0:10:0.25:3", 120, (3, 40, 1), ""),
    ("range without repeat", "0:10:0.25", 40, (1, 40, 1), ""),
    ("lead-in frame", "0," + ",".join(str(v) for v in np.repeat(np.arange(1, 7) * 2, 3)), 19, None,
     "unequal length (1,3,3,3,3,3,3)"),
    ("one frame per z", ",".join(str(v) for v in np.arange(120) * 0.1), 120, (1, 120, 1), ""),
    ("cycled short scan", "0,1,2", 120, (1, 3, 40), ""),
    ("stopped early", Z120, 117, (3, 39, 1), "Only 117 of the 120 z-scan frames"),
    ("stopped mid step", Z120, 118, (1, 118, 1), "118 frames is not a multiple of the 3 frames per z step"),
    ("two scans", Z120, 240, (3, 40, 2), ""),
    ("not whole scans", Z120, 150, (3, 50, 1), "not a whole number of 120-frame z scans"),
    ("not whole steps", Z120, 151, (1, 151, 1), "not a multiple"),
    ("single z position", "0,0,0,0,0,0", 6, None, "single z position"),
]


@pytest.mark.parametrize("label,xml,n,expected,text", VARIANTS, ids=[v[0] for v in VARIANTS])
def test_settings_variants(tmp_path, label, xml, n, expected, text):
    movie = str(tmp_path / "m.dax")
    if xml == "drop_mode":
        xml = with_z(drop_mode=True)
    elif xml == "drop_z":
        xml = with_z(drop_z=True)
    elif label == "truncated":
        xml = open(REAL_XML, "rb").read()[:3000]
    elif isinstance(xml, str) and xml != "absent":
        xml = with_z(z=xml) if label not in ("Always On", "case and spaces") else with_z(mode=xml)
    if xml != "absent":
        (tmp_path / "m.xml").write_bytes(xml)
    lay, why = lp.layout_from_settings(lp.read_settings(movie), n)
    got = None if lay is None else (lay.c, lay.z, lay.t)
    assert got == expected
    assert text in (why if lay is None else lay.note)


def test_a_movie_that_is_not_whole_z_steps_says_so(tmp_path):
    (tmp_path / "m.xml").write_bytes(with_z(z=Z120))
    lay, why = lp.layout_from_settings(lp.read_settings(str(tmp_path / "m.dax")), 178)
    assert why == "" and not lay.is_hyperstack and lay.source == "hal"
    assert lay.describe() == "HAL settings: 3 frames per z step, 178 frames (not whole z steps): plain stack"
    lay = lp.layout_from_pixels(3, 179)
    assert lay.describe() == "Guessed from pixel values: 3 channels (179 frames is not a multiple: plain stack)"
    assert lp.layout_from_pixels(1, 179).describe() == "Guessed from pixel values: 1 channel"


def test_a_damaged_settings_file_is_named_with_its_error(tmp_path):
    movie = str(tmp_path / "Conv_zscan_007.dax")
    assert lp.read_settings(movie) is None
    xml = real_text().encode("latin-1")
    (tmp_path / "Conv_zscan_007.xml").write_bytes(xml[:xml.index(b"</z_offsets>") + 12])
    s = lp.read_settings(movie)
    assert s.error.startswith("no element found") and s.z_offsets is None
    why = lp.layout_from_settings(s, 120)[1]
    assert why.startswith("Conv_zscan_007.xml could not be read: no element found: line")


def test_settings_encodings_and_names(tmp_path):
    movie = str(tmp_path / "m.dax")
    latin = with_z().replace(b'<notes type="string"/>', '<notes type="string">5 \xb5m, 37 \xb0C</notes>'
                             .encode("latin-1"))
    assert latin != with_z()
    for xml in (latin, b"\xef\xbb\xbf" + with_z().replace(b'encoding="ISO-8859-1"', b'encoding="UTF-8"')):
        (tmp_path / "m.xml").write_bytes(xml)
        lay, _ = lp.layout_from_settings(lp.read_settings(movie), 120)
        assert (lay.c, lay.z, lay.names) == (3, 40, ["750", "647", "488"])
    (tmp_path / "m.xml").write_bytes(with_z().replace(b'<auto_shutters type="boolean">True',
                                                      b'<auto_shutters type="boolean">False'))
    lay, why = lp.layout_from_settings(lp.read_settings(movie), 120)
    assert lay is None and why.startswith("the shutter sequence did not run")   # the pixel guess decides
    (tmp_path / "m.xml").write_bytes(with_z(z=Z120))
    lay, _ = lp.layout_from_settings(lp.read_settings(movie), 240)
    assert lay.describe() == "HAL settings: 3 channels (750/647/488), 40 z, 2 t"
    (tmp_path / "m.xml").write_bytes(with_z(z=",".join(str(v) for v in range(120))))
    lay, _ = lp.layout_from_settings(lp.read_settings(movie), 120)
    assert not lay.is_hyperstack and lay.describe() == "HAL settings: 1 frame per z step"


@pytest.mark.parametrize("shutters,c,names", [
    (SHUTTERS, 3, ["750", "647", "488"]),
    (SHUTTERS, 4, None),
    ("C:/x/shutter_750_647_488_405_s60.xml", 4, ["750", "647", "488", "405"]),
    ("C:/x/shutter_750_647_488_405_s60.xml", 3, None),
    (r"C:\x\shutter_empty_750_647_488_s24.xml", 4, ["empty", "750", "647", "488"]),
    (r"C:\x\shutter_empty_750_647_488_s24.xml", 3, None),
    (r"C:\x\Shutter_750_647_561_488_S40.XML", 4, ["750", "647", "561", "488"]),
    (r"C:\x\shutter_bleach_750_647_s5.xml", 2, None),
    (r"C:\x\shutter_750_s13_647_s13_560_s1_405_s1.xml", 4, None),
    (r"C:\x\shutter_750-low_647_s13.xml", 2, None),
    (r"C:\x\my_shutters.xml", 2, None),
    (r"C:\x\shutter_405_s6.xml", 1, ["405"]),
    ("", 3, None),
    (None, 3, None),
])
def test_channel_names_from_the_shutter_file_name(shutters, c, names):
    assert lp.shutter_channel_names(shutters, c) == names


def test_z_offsets_parser_follows_hal():
    assert lp.parse_z_offsets("0:1:0.5:2").tolist() == [0, 0, 0.5, 0.5]
    assert lp.parse_z_offsets("1.5, 2").tolist() == [1.5, 2.0]
    for bad in ("0:1", "0:1:0", "0:inf:1", "1,,2", "0:1e9:1e-3"):
        with pytest.raises(ValueError):
            lp.parse_z_offsets(bad)


def test_z_offsets_that_expand_too_far_are_rejected_before_allocating():
    import time
    for bad in ("0:1000:0.001:1000", "0:1000:0.001:10", "0:1000:0.0015:2", "1,2," + "0:1000:0.001"):
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="too many values"):
            lp.parse_z_offsets(bad)
        assert time.perf_counter() - t0 < 0.05, bad
    assert lp.parse_z_offsets("0:10:0.01:100").size == 100_000


# ---- pixel guess -------------------------------------------------------------------------------
def test_sample_frames_hold_the_middle_planes():
    assert list(lp.sample_frames(180)) == list(range(78, 102))
    assert list(lp.sample_frames(120)) == list(range(48, 72))
    assert list(lp.sample_frames(10)) == list(range(10))
    for n in (24, 60, 120, 180, 999):
        for c in range(1, lp.MAX_C + 1):
            nz = n // c
            assert {c * (nz // 2) + k for k in range(c)} <= set(lp.sample_frames(n)) or n % c


def test_stats_features_equal_frame_features():
    rng = np.random.default_rng(3)
    for a in (rng.poisson(900, (128, 128)), rng.integers(0, 65535, (100, 64)), np.arange(7)[None, :] + 3):
        a = a.astype(np.uint16)
        assert np.allclose(lp.stats_features(plane_stats(a)), lp.frame_features(a))
    flat = np.full((8, 8), 7, np.uint16)
    assert lp.stats_features(plane_stats(flat)) is None and lp.frame_features(flat) is None


@pytest.mark.parametrize("path", list(FIXTURES))
def test_guess_on_the_real_movies(stacks, path):
    frames = stacks[path]
    c, scores = guess(frames)
    assert c == 3 and scores[3][0] > 1000
    assert all(f < 1 for p, (f, e) in scores.items() if p not in (3, 6)), scores
    assert guess(frames, "pixels")[0] == 3
    lay = lp.layout_from_pixels(c, len(frames))
    assert (lay.c, lay.z, lay.source) == (3, FIXTURES[path][1], "pixels")
    assert lay.describe() == f"Guessed from pixel values: 3 channels, {FIXTURES[path][1]} z"


def to_u16(a):
    return np.clip(np.rint(a), 0, 65535).astype(np.uint16)


def interleave(chans):
    nz = min(len(ch) for ch in chans)
    out = np.empty((nz * len(chans),) + chans[0].shape[1:], np.uint16)
    for k, ch in enumerate(chans):
        out[k::len(chans)] = ch[:nz]
    return out


def transformed_cases(stacks):
    ch = {p: [s[k::3] for k in range(3)] for p, s in stacks.items()}
    d, z = ch[DAX1], ch[ZARR1]
    d2, z2 = ch[DAX2], ch[ZARR2]
    rng = np.random.default_rng(1)
    for p in (DAX1, ZARR1):
        for k in range(3):
            yield f"one colour {os.path.basename(os.path.dirname(p))} ch{k}", ch[p][k], 1
        for a, b in ((0, 1), (0, 2), (1, 2)):
            yield f"two colours {a}{b}", interleave([ch[p][a], ch[p][b]]), 2
        v = stacks[p].astype(np.float64)
        f = np.exp(-np.log(2) * np.arange(len(v)) / len(v))[:, None, None]
        yield "50% bleach over the movie", to_u16(v * f), 3
        one = ch[p][1].astype(np.float64)
        f = np.exp(-np.log(2) * np.arange(len(one)) / len(one))[:, None, None]
        yield "one colour bleaching", to_u16(one * f), 1
        v = stacks[p].copy()
        v[len(v) // 2 + 1] = 0                     # a missing chunk reads as fill value
        yield "blank frame", v, 3
        v = stacks[p].copy()
        v[len(v) // 2 + 2] = v[len(v) // 2]        # a misfired shutter: wrong colour once
        yield "wrong colour once", v, 3
        base = ch[p][2][len(ch[p][2]) // 2].astype(np.float64)
        yield "time series of one colour", to_u16(np.stack([rng.poisson(base) for _ in range(100)])), 1
    yield "4 colours", interleave([d[0], d[1], d[2], z[1]]), 4
    yield "5 colours", interleave([d[0], d[1], d[2], z[0], z[1]]), 5
    yield "6 colours", interleave([d[0], d[1], d[2], z[0], z[1], z[2]]), 6
    yield "7 colours", interleave([d[0], d[1], d[2], z[0], z[1], z[2], d2[0]]), 7
    yield "8 colours", interleave([d[0], d[1], d[2], z[0], z[1], z[2], d2[0], z2[2]]), 8
    dark = to_u16(100 + rng.normal(0, 2.0, d[0].shape))
    yield "dark frame + 3 colours", interleave([np.stack([dark] * len(d[0])), d[0], d[1], d[2]]), 4


def test_guess_on_transformed_real_movies(stacks):
    wrong = [(name, c, exp) for name, frames, exp in transformed_cases(stacks)
             if (c := guess(frames)[0]) != exp]
    assert wrong == []


def test_similar_or_z_periodic_frames_of_one_colour_are_one_channel(stacks):
    """A period just under the effect floor must not make a multiple of it win (8 channels),
    and one colour stepping through a few z over time is not several channels."""
    d1, d2, z1 = stacks[DAX1], stacks[DAX2], stacks[ZARR1]
    assert guess(interleave([d1[0::3], d2[0::3]]))[0] in (1, 2)       # two rounds, same colour
    one = z1[1::3]
    assert guess(interleave([one[:-1], to_u16(one[1:] * 1.04)]))[0] in (1, 2)
    rng = np.random.default_rng(2)
    for s, ch in ((d1, 0), (d1, 2), (z1, 0), (z1, 2)):
        one = s[ch::3]
        for P in (3, 5, 6, 8):
            zz = one[len(one) // 2 + 4 * (np.arange(P) - P // 2)]      # P z, 1 um apart
            movie = np.concatenate([zz + rng.poisson(5, zz.shape).astype(np.uint16) for _ in range(120 // P)])
            assert guess(movie)[0] == 1, (ch, P)


def test_a_frame_count_that_is_not_a_multiple_keeps_the_plain_stack(stacks):
    frames = stacks[DAX1][:-1]                     # 179 frames
    c, _ = guess(frames)
    lay = lp.layout_from_pixels(c, len(frames))
    assert c == 3 and not lay.is_hyperstack and "not a multiple of 3" in lay.note


def synth(levels, spreads, nz, drift=0.0, seed=0, shape=(64, 64)):
    """Interleaved channels: channel k frame = level_k * (1 + drift * z/nz) + N(0, spread_k)."""
    rng = np.random.default_rng(seed)
    c = len(levels)
    out = np.empty((nz * c,) + shape, np.uint16)
    for zi in range(nz):
        for k in range(c):
            out[zi * c + k] = to_u16(levels[k] * (1 + drift * zi / nz) + rng.normal(0, spreads[k], shape))
    return out


@pytest.mark.parametrize("name,frames,expected", [
    ("3 levels", synth([500, 1500, 3000], [50] * 3, 40), 3),
    ("3 levels, 50% drift", synth([500, 1500, 3000], [50] * 3, 40, drift=0.5), 3),
    ("same mean, other spread", synth([1000, 1000], [20, 200], 40), 2),
    ("one channel", synth([1000], [50], 120), 1),
    ("one channel, 50% drift", synth([1000], [50], 120, drift=0.5), 1),
    ("two identical channels", synth([1000, 1000], [50, 50], 60), 1),
    ("4 levels", synth([300, 900, 2000, 5000], [30, 60, 90, 120], 30), 4),
    ("8 levels", synth([200 * 1.5 ** k for k in range(8)], [20] * 8, 12), 8),
    ("6 frames", synth([500, 1500, 3000], [50] * 3, 2), None),     # period 3 untestable: undetermined
    ("9 frames", synth([500, 1500, 3000], [50] * 3, 3), 3),
    ("all zero", np.zeros((30, 64, 64), np.uint16), None),         # no data: undetermined
], ids=lambda v: v if isinstance(v, str) else "")
def test_guess_on_synthetic_movies(name, frames, expected):
    assert guess(frames)[0] == expected


def test_v1_test_movies_and_short_crops_stay_plain_stacks():
    for n in range(2, 61):
        assert guess(pattern_movie(n))[0] == (1 if n >= 9 else None)   # < 9: too few to tell
    for name in ("real_hal_dax_crop.dax", "real_hal_zarr_crop.zarr"):
        assert guess(stack_of(data(name)))[0] is None       # 6 frames: too short to tell
    assert not lp.can_guess(5) and lp.can_guess(6)


def test_settings_names_for_a_guess_when_the_counts_agree(tmp_path):
    (tmp_path / "m.xml").write_bytes(with_z(mode="Always On"))
    s = lp.read_settings(str(tmp_path / "m.dax"))
    assert lp.layout_from_settings(s, 120)[0] is None
    assert lp.layout_from_pixels(3, 120, s).names == ["750", "647", "488"]
    assert lp.layout_from_pixels(2, 120, s).names is None


def test_no_names_for_a_guess_when_the_z_steps_of_the_settings_were_rejected(tmp_path):
    """A lead-in frame (the scope's shutter_750_647_488_s6 fires 488 first) makes the z steps
    unequal: which colour frame 0 is, is then unknown, so a guess shows C1..Cn."""
    (tmp_path / "m.xml").write_bytes(with_z(z="0,2,2,2,4,4,4,6,6,6"))
    s = lp.read_settings(str(tmp_path / "m.dax"))
    lay, why = lp.layout_from_settings(s, 18)
    assert lay is None and "unequal" in why
    assert lp.settings_names(s, 3) == ["750", "647", "488"]
    assert lp.layout_from_pixels(3, 18, s).names is None


def test_z_steps_are_colours_only_when_the_shutters_ran_and_name_as_many(tmp_path):
    """HAL steps the focus through z_offsets whether or not the shutter sequence runs: with
    'Run Shutters' off, or a shutter file of another colour count, the k frames of a z step
    are not k colours, and the settings do not give the layout (the pixel guess does)."""
    movie = str(tmp_path / "m.dax")
    (tmp_path / "m.xml").write_bytes(with_z().replace(b'<auto_shutters type="boolean">True',
                                                      b'<auto_shutters type="boolean">0'))
    s = lp.read_settings(movie)                                    # HAL reads '0' as False, too
    assert not s.auto_shutters and lp.layout_from_settings(s, 120) == (
        None, "the shutter sequence did not run (film/auto_shutters off); 3 frames per z step")
    (tmp_path / "m.xml").write_bytes(with_z().replace(b"shutter_750_647_488_s40", b"shutter_750_647_488_405_s45"))
    lay, why = lp.layout_from_settings(lp.read_settings(movie), 120)
    assert lay is None and why == "the shutter file names 4 colours, the z steps hold 3 frames"
    assert lp.shutter_frames(r"C:\x\shutter_750_647_488_405_s45.xml") == ["750", "647", "488", "405"]
    for other in (b"shutter_bleach_750_647_s5", b"my_shutters"):      # names no colours: k stands
        (tmp_path / "m.xml").write_bytes(with_z().replace(b"shutter_750_647_488_s40", other))
        lay, _ = lp.layout_from_settings(lp.read_settings(movie), 120)
        assert (lay.c, lay.z, lay.names) == (3, 40, None)


@pytest.mark.parametrize("mode", ["Always On", "No lock", "Optimal"])
def test_a_guess_with_settings_of_a_fixed_focus_puts_the_frames_on_t(tmp_path, mode):
    """Not a hardware z scan: the focus did not step, so after the channels come time points."""
    (tmp_path / "m.xml").write_bytes(with_z(mode=mode))
    s = lp.read_settings(str(tmp_path / "m.dax"))
    lay = lp.layout_from_pixels(3, 180, s)
    assert (lay.c, lay.z, lay.t, lay.names) == (3, 1, 60, ["750", "647", "488"])
    assert lay.describe() == "Guessed from pixel values: 3 channels (750/647/488), 60 t"
    for settings in (None, lp.HalSettings("x.xml", error="damaged")):     # nothing known: z
        assert (lp.layout_from_pixels(3, 180, settings).z, lp.layout_from_pixels(3, 180, settings).t) == (60, 1)
