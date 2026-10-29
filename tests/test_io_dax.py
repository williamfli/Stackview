import os
import shutil

import numpy as np
import pytest

from make_data import expected, movie, write_dax, write_inf
from stackview.io_dax import DaxError, DaxMovie, parse_inf
from stackview.io_open import OpenError, open_movie

CASES = [("le", False), ("be", True), ("noendian", False)]


@pytest.mark.parametrize("key,big", CASES)
def test_pattern_dax(gen, key, big):
    path = gen[key]
    m = DaxMovie(path)
    assert (m.width, m.height, m.n_frames, m.big_endian) == (64, 48, 10, big)
    assert m.frame(0).shape == (48, 64) and m.frame(0).dtype == np.uint16
    assert all(np.array_equal(m.frame(t), expected(t)) for t in range(10))
    spots = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 0): 64, (1, 0, 0): 4096, (3, 47, 63): 15359,
             (5, 10, 20): 21140, (9, 47, 63): 39935}
    for (t, y, x), v in spots.items():
        assert m.frame(t)[y, x] == v
    assert m.warnings == []
    raw = open(path, "rb").read(4)
    assert raw[2:4] == (b"\x00\x01" if big else b"\x01\x00")  # pixel (0,0,1) on disk
    m.close()


def test_truncated_dax_uses_whole_frames_and_warns_once(gen):
    m = DaxMovie(gen["truncated"])
    assert m.n_frames == 7
    assert len(m.warnings) == 1
    assert np.array_equal(m.frame(6), expected(6))
    with pytest.raises(IndexError):
        m.frame(7)


def test_open_via_inf_and_dispatch(gen):
    inf = gen["le"][:-4] + ".inf"
    m = open_movie(inf)
    assert isinstance(m, DaxMovie) and m.n_frames == 10
    with pytest.raises(OpenError):
        open_movie(os.path.join(os.path.dirname(inf), "nothing_here.inf"))


def test_inf_parsing_rules(tmp_path):
    p = tmp_path / "x.inf"
    p.write_bytes(b"\xef\xbb\xbfFrame Dimensions = 30 X 20\r\n junk line\r\nnumber of frames = 2\r\n"
                  b"number of frames = 3\r\nLock Target = 0.0\r\n")
    info, big = parse_inf(str(p))
    assert info["frame dimensions"] == "30 X 20" and info["number of frames"] == "3" and not big
    p.write_text("frame dimensions = 4 x 2\nsome note: big endian\n")
    assert parse_inf(str(p))[1] is True  # any line, like storm-analysis


def test_width_is_first_number(tmp_path):
    data = np.arange(3 * 20 * 30, dtype=np.uint16).reshape(3, 20, 30)
    m = DaxMovie(write_dax(str(tmp_path / "wide"), data))
    assert (m.width, m.height) == (30, 20)
    assert np.array_equal(m.frame(2), data[2])


@pytest.mark.parametrize("inf_text,msg", [
    (None, "No .inf"),
    ("number of frames = 1\n", "frame dimensions"),
    ("frame dimensions = 64 by 48\n", "frame dimensions"),
    ("data type = 32 bit float\nframe dimensions = 64 x 48\n", "Unsupported"),
])
def test_dax_errors(tmp_path, inf_text, msg):
    movie(2).astype("<u2").tofile(tmp_path / "bad.dax")
    if inf_text is not None:
        (tmp_path / "bad.inf").write_text(inf_text)
    with pytest.raises(DaxError, match=msg):
        DaxMovie(str(tmp_path / "bad.dax"))


def test_no_frame_count_uses_file_size_and_empty_file(tmp_path):
    movie(4).astype("<u2").tofile(tmp_path / "a.dax")
    (tmp_path / "a.inf").write_text("frame dimensions = 64 x 48\n")
    assert DaxMovie(str(tmp_path / "a.dax")).n_frames == 4
    open(tmp_path / "e.dax", "wb").close()
    write_inf(str(tmp_path / "e.inf"), n=0)
    m = DaxMovie(str(tmp_path / "e.dax"))
    assert m.n_frames == 0
    with pytest.raises(IndexError):
        m.frame(0)


def test_hal_can_overwrite_and_rename_the_file_while_it_is_shown(tmp_path, gen):
    """HAL re-recording to the same name does open(filename, 'wb'): that must work while
    the movie is open in StackView (a memory map would block it on Windows)."""
    path = str(shutil.copy(gen["le"], tmp_path / "live.dax"))
    shutil.copy(gen["le"][:-4] + ".inf", tmp_path / "live.inf")
    m = DaxMovie(path)
    f0 = m.frame(0)
    with open(path, "wb") as f:              # HAL's DaxFile.__init__
        f.write(movie(2)[::-1].astype("<u2").tobytes())
    os.replace(path, str(tmp_path / "moved.dax"))
    os.replace(str(tmp_path / "moved.dax"), path)
    assert f0[0, 1] == 1                     # frames handed out are copies
    assert np.array_equal(m.frame(0), expected(1))   # later reads see the new file
    with pytest.raises(DaxError, match="shorter"):
        m.frame(5)                           # the new file has 2 frames, not 10
    m.close()


def test_storm_analysis_big_endian_movie():
    """Frame 0 of storm-analysis' test_300x200.dax (big-endian, written by its DaxWriter)."""
    m = DaxMovie(os.path.join(os.path.dirname(__file__), "data", "sa_test_300x200.dax"))
    assert m.big_endian and m.n_frames == 1
    f = m.frame(0)
    assert f.shape == (200, 300)
    assert (int(f.min()), int(f.max())) == (125, 651)
    assert f.mean() == pytest.approx(155.2, abs=0.05)


@pytest.mark.parametrize("count_line,n,notes", [
    (None, 7, ["file size is not a whole number of frames (7.02); using 7."]),
    ("number of frames = abc", 7, ["Unreadable 'number of frames' in .inf: 'abc'",
                                   "file size is not a whole number of frames (7.02); using 7."]),
    ("number of frames = -3", 7, ["Unreadable 'number of frames' in .inf: '-3'",
                                  "file size is not a whole number of frames (7.02); using 7."]),
    ("number of frames = 9", 7, [".inf says 9 frames, file holds 7.02; using 7."]),
])
def test_frame_count_notes_say_what_happened(tmp_path, count_line, n, notes):
    """A partial trailing frame with no usable count in the .inf: frames are counted from
    the file size (never '.inf says None frames'); a negative count is unreadable."""
    with open(tmp_path / "odd.dax", "wb") as f:
        f.write(movie(7).astype("<u2").tobytes() + bytes(100))
    lines = ["frame dimensions = 64 x 48"] + ([count_line] if count_line else [])
    (tmp_path / "odd.inf").write_text("\n".join(lines) + "\n")
    m = DaxMovie(str(tmp_path / "odd.dax"))
    assert m.n_frames == n and len(m.warnings) == len(notes)
    for w, note in zip(m.warnings, notes):
        assert note in w and "None" not in w
    assert np.array_equal(m.frame(6), expected(6))
