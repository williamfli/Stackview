"""browse.py without Qt: filtering, natural order, no per-entry file access, path rules."""
import builtins
import ctypes
import os
import sys




import pytest  # noqa: E402

from stackview import browse  # noqa: E402


def make(tmp_path):
    for name in ("H10C11", "H2C3", "analysis", ".snapshot", "@eaDir", "#recycle", "$RECYCLE.BIN",
                 "Conv_zscan_10.zarr", "Conv_zscan_2.zarr", "Upper.ZARR"):
        (tmp_path / name).mkdir()
    for name in ("Conv_zscan_10.dax", "Conv_zscan_2.dax", "Conv_zscan_2.inf", "Conv_zscan_2.xml",
                 "Conv_zscan_2.off", "Conv_zscan_2.power", "Insight3.ini", "._Conv_zscan_2.dax",
                 "UPPER.DAX", "notes.zarr", "hidden.dax"):
        (tmp_path / name).write_bytes(b"")
    hidden = tmp_path / "hidden_dir"
    hidden.mkdir()
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetFileAttributesW(str(hidden), 0x2)
        ctypes.windll.kernel32.SetFileAttributesW(str(tmp_path / "hidden.dax"), 0x2 | 0x4)


def test_list_folder(tmp_path):
    make(tmp_path)
    assert browse.list_folder(str(tmp_path)) == [
        ("analysis", "dir"), ("H2C3", "dir"), ("H10C11", "dir"),
        ("Conv_zscan_2.dax", "dax"), ("Conv_zscan_2.zarr", "zarr"), ("Conv_zscan_10.dax", "dax"),
        ("Conv_zscan_10.zarr", "zarr"), ("UPPER.DAX", "dax"), ("Upper.ZARR", "zarr")]


def test_list_folder_touches_no_entry(tmp_path, monkeypatch):
    """One scandir: no open, stat or isdir per entry (each would be a round trip on a share)."""
    make(tmp_path)
    expected = browse.list_folder(str(tmp_path))

    def boom(*a, **k):
        raise AssertionError("per-entry file access")
    for mod, name in ((builtins, "open"), (os, "stat"), (os, "lstat"), (os.path, "isdir"),
                      (os.path, "isfile"), (os.path, "exists"), (os, "listdir")):
        monkeypatch.setattr(mod, name, boom)
    assert browse.list_folder(str(tmp_path)) == expected


def test_list_folder_errors(tmp_path):
    with pytest.raises(OSError):
        browse.list_folder(str(tmp_path / "gone"))
    (tmp_path / "f.dax").write_bytes(b"")
    with pytest.raises(OSError):
        browse.list_folder(str(tmp_path / "f.dax"))


@pytest.mark.skipif(sys.platform != "win32", reason="FindFirstFileExW is Windows'")
def test_folders_are_listed_by_find_first_file_as_os_scandir_lists_them(tmp_path, monkeypatch):
    """LISTER "find": FindFirstFileExW (no short names, large fetches: quicker on the NAS)
    gives the entries and kinds os.scandir gives (hidden and system entries, junctions and
    links to folders, a drive root), without os.scandir; a folder it cannot list is left to
    os.scandir, whose error is the same as before."""
    import _winapi
    make(tmp_path)
    (tmp_path / "sub").mkdir()
    for k in range(300):
        (tmp_path / "sub" / f"Conv_zscan_{k:03d}.dax").write_bytes(b"")
    _winapi.CreateJunction(str(tmp_path / "sub"), str(tmp_path / "junction"))
    try:
        os.symlink(str(tmp_path / "sub"), str(tmp_path / "link_dir"), target_is_directory=True)
        os.symlink(str(tmp_path / "gone"), str(tmp_path / "broken.dax"))
    except OSError:                                         # (no symbolic links without the privilege)
        pass
    folders = [str(tmp_path), str(tmp_path / "sub"), str(tmp_path / "sub") + "\\", os.path.splitdrive(str(tmp_path))[0] + "\\"]
    expected = []
    monkeypatch.setattr(browse, "LISTER", "scandir")
    for f in folders:
        expected.append(browse.list_folder(f))
    assert ("junction", "dir") in expected[0] and len(expected[1]) == 300
    monkeypatch.setattr(browse, "LISTER", "find")
    real = os.scandir
    monkeypatch.setattr(os, "scandir", lambda *a: (_ for _ in ()).throw(AssertionError("os.scandir")))
    assert [browse.list_folder(f) for f in folders] == expected
    monkeypatch.setattr(os, "scandir", real)
    for bad in (tmp_path / "gone", tmp_path / "f.dax"):          # the same errors as before
        (tmp_path / "f.dax").write_bytes(b"")
        errors = []
        for lister in ("scandir", "find"):
            monkeypatch.setattr(browse, "LISTER", lister)
            with pytest.raises(OSError) as e:
                browse.list_folder(str(bad))
            errors.append((type(e.value), e.value.winerror))
        assert errors[0] == errors[1] and errors[0][1] in (3, 267)


S = "\\\\server\\share"


@pytest.mark.parametrize("text,expected", [
    ('  "' + S + '\\Exp\\"  ', S + "\\Exp"),
    ("//server/share/Exp/H1C2/", S + "\\Exp\\H1C2"),
    (S, S + "\\"), (S + "\\", S + "\\"),
    ("\\\\server", None), ("D:", "D:\\"), ("d:/", "d:\\"), ("D:foo", None), ("foo\\bar", None),
    ("D:\\a\\..\\b", "D:\\b"), ("", None), ('""', None)])
def test_norm_path(text, expected):
    assert browse.norm_path(text) == expected


def test_path_rules():
    assert browse.parent_dir(S + "\\Exp") == S + "\\"
    assert browse.parent_dir(S) is None and browse.parent_dir(S + "\\") is None
    assert browse.parent_dir("D:\\") is None and browse.parent_dir("D:\\x\\") == "D:\\"
    assert browse.default_root(S + "\\Exp\\H1C2\\Conv_zscan_000.zarr") == S + "\\Exp"
    assert browse.default_root("//server/share/Exp/H1/m.dax") == S + "\\Exp"
    assert browse.default_root(S + "\\H1\\m.dax") == S + "\\"          # never above the share
    assert browse.default_root(S + "\\m.dax") == S + "\\"
    assert browse.default_root("D:\\m.dax") == "D:\\"
    assert browse.is_within("//SERVER/Share/exp/h1/m.dax", S + "\\Exp")
    assert not browse.is_within(S + "\\Exp2\\m.dax", S + "\\Exp")         # not a prefix match
    assert browse.is_within("D:\\a\\m.dax", "D:\\") and browse.is_within(S + "\\", S)
    assert not browse.is_within("Z:\\Exp\\m.dax", S + "\\Exp")            # mapped drive != UNC
    assert browse.relative_parts(S + "\\Exp\\H1C2\\m.zarr", S + "\\Exp\\") == ["H1C2", "m.zarr"]
    assert browse.relative_parts("D:\\a\\m.dax", "D:\\") == ["a", "m.dax"]
    assert browse.path_key("//Server/Share/Exp/") == "\\\\server\\share\\exp"


def test_natural_key():
    names = ["H10C11", "H2C3", "h1c2", "Conv_zscan_10", "Conv_zscan_2", "Conv_zscan_002", "H90U91", "H9U10"]
    assert sorted(names, key=browse.natural_key) == [
        "Conv_zscan_002", "Conv_zscan_2", "Conv_zscan_10", "h1c2", "H2C3", "H9U10", "H10C11", "H90U91"]
