import json
import os

import pytest

from stackview import hyperstack as hs
from stackview import presets as ps

PRESET = {"channels": 2, "slices": 3, "frames": "auto", "order": "xyzct", "mode": "Composite",
          "limits": [[100, 2000], [50, 900.5]]}
HAL = {"channels": 3, "slices": "auto", "frames": 1, "order": "xyczt(default)", "mode": "Composite"}


def test_config_dir_env_and_default(monkeypatch, config_dir):
    assert ps.config_dir() == str(config_dir)
    monkeypatch.delenv("STACKVIEW_CONFIG_DIR")
    monkeypatch.setenv("APPDATA", r"C:\Users\someone\AppData\Roaming")
    assert ps.config_dir() == os.path.join(r"C:\Users\someone\AppData\Roaming", "StackView")


def test_round_trip(config_dir):
    s = ps.Settings()
    assert s.presets == {} and s.last_used is None and s.remember_last and s.problems == []
    assert s.set_preset("two colour", PRESET)
    assert s.set_last_used(True, {"channels": 1, "slices": 5, "frames": 4, "order": "xyczt(default)",
                                  "mode": "Color"})
    assert s.set_folders(r"\\server\share\movies", "")
    t = ps.Settings()
    assert t.presets == {"two colour": {**PRESET, "limits": [[100.0, 2000.0], [50.0, 900.5]]}}
    assert t.last_used["slices"] == 5 and t.last_used["frames"] == 4
    assert (t.remember_last, t.last_dir, t.problems) == (True, r"\\server\share\movies", [])
    assert t.get(ps.LAST_USED) == t.last_used and t.get("two colour")["order"] == "xyzct"
    assert s.set_last_used(False, {"channels": 9})       # unticked: last used is forgotten
    t = ps.Settings()
    assert (t.remember_last, t.last_used, t.get(ps.LAST_USED)) == (False, None, None)
    assert "unsigned16" not in json.loads((config_dir / "settings.json").read_text())
    t.delete_preset("two colour")
    assert ps.Settings().presets == {}


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b"\xff\xfe\x00garbage", b"",
                                     pytest.param(b"[" * 100000, id="deep-nesting")])
def test_corrupt_file_falls_back_to_defaults(config_dir, content):
    config_dir.mkdir()
    (config_dir / "settings.json").write_bytes(content)
    s = ps.Settings()
    assert s.presets == {} and s.last_used is None and len(s.problems) == 1
    assert (config_dir / "settings.json.corrupt").read_bytes() == content
    assert s.set_preset("ok", PRESET)
    assert "ok" in ps.Settings().presets


@pytest.mark.parametrize("text", [
    '{"presets": {"bad": {"channels": Infinity}, "good": {"channels": 2}}}',
    '{"presets": {"big": {"channels": 1e400}, "good": {"channels": 2}}}',
    '{"presets": {"huge": {"channels": 10000000000}, "nan": {"slices": NaN}, "good": {"channels": 2}}}',
    '{"presets": {"good": {"channels": 2}}, "last_used": {"channels": 1, "slices": Infinity}}',
    '{"presets": {"good": {"channels": 2}}, "last_used": {"channels": 10000000000}}',
])
def test_out_of_range_numbers_do_not_crash(config_dir, text):
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(text)
    s = ps.Settings()
    assert list(s.presets) == ["good"] and s.last_used is None


def test_utf8_bom_is_accepted(config_dir):
    config_dir.mkdir()
    (config_dir / "settings.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"presets": {"p": PRESET}}).encode())
    s = ps.Settings()
    assert list(s.presets) == ["p"] and s.problems == []
    assert not (config_dir / "settings.json.corrupt").exists()


def test_invalid_entries_are_skipped(config_dir):
    config_dir.mkdir()
    data = {"presets": {"good": PRESET, "bad order": {**PRESET, "order": "XYZCT"},
                        "zero": {**PRESET, "channels": 0}, "limits": {**PRESET, "limits": [[5, 1]]},
                        "notdict": 7, "both auto": {**PRESET, "slices": "auto"}},
            "last_used": "nonsense", "remember_last": True}
    (config_dir / "settings.json").write_text(json.dumps(data))
    s = ps.Settings()
    assert list(s.presets) == ["good"]
    assert len(s.problems) == 5 and s.last_used is None


def test_last_used_of_an_older_file_is_ignored_while_remember_is_off(config_dir):
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(json.dumps({"remember_last": False, "last_used": HAL}))
    s = ps.Settings()
    assert s.last_used is None and s.get(ps.LAST_USED) is None


def test_a_failed_save_leaves_the_stored_presets(config_dir):
    import stat
    s = ps.Settings()
    assert s.set_preset("keep", PRESET) and s.set_last_used(True, HAL)
    path = config_dir / "settings.json"
    os.chmod(path, stat.S_IREAD)
    try:
        assert not s.delete_preset("keep")
        assert not s.set_preset("new", PRESET)
        assert not s.set_last_used(False)
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    assert list(s.presets) == ["keep"] and s.remember_last and s.last_used["channels"] == 3
    assert s.problems[-1].startswith("Could not save settings")


def test_resolve_auto_frames_and_errors():
    p = ps.normalize_preset(PRESET)
    assert ps.resolve(p, 60) == (2, 3, 10, 2, hs.COMPOSITE)
    with pytest.raises(hs.HyperstackError) as e:
        ps.resolve(p, 61)
    assert e.value.message == "channels x slices x frames <> stack size"
    fixed = ps.normalize_preset({**PRESET, "frames": 10})
    assert ps.resolve(fixed, 60)[2] == 10
    with pytest.raises(hs.HyperstackError):
        ps.resolve(fixed, 66)
    with pytest.raises(hs.HyperstackError, match="Stack required"):
        ps.resolve(ps.normalize_preset({"channels": 1, "slices": 1, "frames": "auto"}), 1)


def test_auto_slices_for_hal_colour_z_scans():
    """3 interleaved colours x n z-planes: slices = frames / 3, whatever n is."""
    p = ps.normalize_preset(HAL)
    assert p["slices"] == "auto" and p["frames"] == 1
    assert ps.resolve(p, 180) == (3, 60, 1, 0, hs.COMPOSITE)
    assert ps.resolve(p, 120) == (3, 40, 1, 0, hs.COMPOSITE)
    with pytest.raises(hs.HyperstackError, match="<> stack size"):
        ps.resolve(p, 121)
    assert ps.normalize_preset({"channels": 3, "slices": "auto"})["frames"] == 1
    with pytest.raises(ValueError):
        ps.normalize_preset({**HAL, "frames": "auto"})


def test_single_frame_movie_is_stack_required_before_size_check():
    """ImageJ checks 'Stack required' before comparing c*z*t with the stack size."""
    for preset in ({"channels": 2, "slices": 1, "frames": "auto"}, HAL, {"channels": 2, "frames": 3}):
        with pytest.raises(hs.HyperstackError) as e:
            ps.resolve(ps.normalize_preset(preset), 1)
        assert (e.value.title, e.value.message) == hs.STACK_REQUIRED


def test_order_alias_is_normalized():
    assert ps.normalize_preset({**PRESET, "order": "xyczt"})["order"] == "xyczt(default)"
    assert ps.normalize_preset({**PRESET, "mode": "grayscale"})["mode"] == "Grayscale"


def test_unwritable_location_reports_instead_of_crashing(tmp_path, monkeypatch):
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x")
    monkeypatch.setenv("STACKVIEW_CONFIG_DIR", str(blocker / "sub"))
    s = ps.Settings()
    assert not s.set_folders("x", "") and s.problems[-1].startswith("Could not save settings")
    assert not s.set_last_used(True, HAL)


def test_two_instances_do_not_erase_each_others_presets(config_dir):
    a, b = ps.Settings(), ps.Settings()                 # both read the (missing) file at start
    assert a.set_preset("my 2-colour", PRESET)
    assert b.set_last_used(True, HAL)                    # B's dialog OK
    assert b.set_folders("somewhere", "")
    assert b.set_preset("b's", HAL)
    on_disk = ps.Settings()
    assert sorted(on_disk.presets) == ["b's", "my 2-colour"]
    assert on_disk.last_used["slices"] == "auto" and on_disk.last_dir == "somewhere"
    assert a.delete_preset("b's")                        # A deletes only that one
    assert sorted(ps.Settings().presets) == ["my 2-colour"]
    b.reload()
    assert sorted(b.presets) == ["my 2-colour"]
