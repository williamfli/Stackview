r"""stackctl find (locate.py): loose words to movie paths on a tree laid out like the lab NAS
(<share>\<YYYYMMDD_project>\Experiments\<round>\Conv_zscan_NNN.zarr|.dax, ~1000 entries per
round), listing only what is needed: never a round folder when the FOV's path exists."""
import json
import os
import time

import pytest

from stackview import locate, remote

SIDECARS = (".inf", ".xml", ".off", ".power")


def round_folder(folder, kind, fovs, name="Conv_zscan_{:03d}"):
    """A round folder with movies `fovs` (.zarr folders or .dax files) and their sidecars."""
    folder.mkdir(parents=True)
    for k in fovs:
        base = folder / name.format(k)
        if kind == "zarr":
            (folder / (base.name + ".zarr")).mkdir()
        else:
            (folder / (base.name + ".dax")).write_bytes(b"")
        for ext in SIDECARS:
            (folder / (base.name + ext)).write_bytes(b"")


@pytest.fixture(scope="module")
def nas(tmp_path_factory):
    root = tmp_path_factory.mktemp("nas")
    s6, s8 = root / "Lab_NAS_6", root / "Lab_NAS_8"
    for share, others in ((s6, ("temp", "tape_stage", "#recycle", "MERFISH")), (s8, ("Analyzed_data", "files"))):
        for o in others:
            (share / o).mkdir(parents=True)
    rpe = s8 / "20261022_RPE1_hrct_full_3nM" / "Experiments"
    for i in range(32):                           # H0C1 ... H31C32; H11C12 full (1000 entries)
        round_folder(rpe / f"H{i}C{i + 1}", "zarr", range(200) if i == 11 else range(3))
    h1 = s8 / "20260901_hrct_H1_sample3" / "Experiments"
    round_folder(h1 / "H10C11", "zarr", range(3))
    round_folder(h1 / "H11C12", "zarr", (9,))
    dax = s6 / "20260812_H19_sample7_CTP04" / "Experiments"
    for i in range(3):
        round_folder(dax / f"H{i}U{i + 1}", "dax", range(200) if i == 1 else range(2))
    (dax.parent / "Experiments" / "Insight3.ini").write_bytes(b"")
    (s6 / "20261022_test_run" / "Experiments" / "H0U1").mkdir(parents=True)
    round_folder(s6 / "20250101_old_project" / "H0C1", "zarr", (9,), name="Conv_zscan_{:04d}")   # no Experiments
    return str(s6), str(s8)


class CountingFs(locate.Fs):
    """Records the folders listed and the paths checked; optional NAS-like delays."""

    def __init__(self, delays=False, dead=(), timeout=5.0):
        super().__init__(timeout)
        self.checked = []
        self.delays, self.dead = delays, dead

    def scandir(self, path):
        if any(path.startswith(d) for d in self.dead):
            time.sleep(self.timeout + 1)                       # a share that stopped answering
        items = super().scandir(path)
        if self.delays:
            time.sleep(2.5 * len(items) / 1000 if len(items) > 500 else 0.07 if "_NAS_" in path[-16:] else 0.004)
        return items

    def isdir(self, path):
        self.checked.append(path)
        if self.delays:
            time.sleep(0.005)
        return super().isdir(path)

    def isfile(self, path):
        self.checked.append(path)
        if self.delays:
            time.sleep(0.005)
        return super().isfile(path)


def find(nas, text, **fs):
    fs = CountingFs(**fs)
    out = locate.find(text.split(), nas, fs)
    out["_fs"] = fs
    return out


def test_parse_loose_words():
    q = locate.parse("open FOV 9 of H11C12 in the hrct_h1 project".split())
    assert (q.words, q.rounds, q.numbers, q.fov) == (["hrct_h1"], ["h11c12"], [], 9)
    q = locate.parse(["fov9", "round", "11", "RPE1", "3nM,"])
    assert (q.words, q.numbers, q.fov) == (["rpe1", "3nm"], [11], 9)
    q = locate.parse(["Conv_zscan_018.dax", "H1U2", "sample7"])
    assert (q.words, q.rounds, q.fov) == (["sample7"], ["h1u2"], 18)
    q = locate.parse(["2026-10-22", "H3", "#5"])
    assert (q.words, q.hwords, q.fov) == (["20261022"], ["h3"], 5)
    assert locate.parse(["fov", "9", "fov10"]).problems == ["two FOV numbers: 9 and 10"]
    q = locate.parse(["9", "H1U2", "sample", "7"])              # bare numbers: placed knowing the projects
    assert (q.fov, q.bare, q.words) == (None, [(0, "9"), (3, "7")], ["sample"])
    locate.settle_numbers(q, ["20260812_H19_sample7_CTP04"])
    assert (q.fov, q.fov_unsure, q.words) == (9, False, ["sample7"])


def test_numbers_that_describe_the_project_are_not_the_fov(nas):
    out = find(nas, "open H11C12 of the 20261022 RPE1 3 nM project")     # no FOV given
    assert out["ok"] and not out["unique"] and out["path"] is None and out["query"]["fov"] is None
    assert [(c["kind"], c["round"]) for c in out["candidates"]] == [("round", "H11C12")]
    assert "Give the FOV number." in out["notes"] and "3nm" in out["query"]["project"]
    out = find(nas, "open round H1U2 of sample 7 CTP04")
    assert not out["unique"] and [c["kind"] for c in out["candidates"]] == ["round"]
    out = find(nas, "RPE1 3 nM H11C12 fov 9")                  # with a FOV word, no conflict
    assert out["unique"] and out["path"].endswith(os.path.join("H11C12", "Conv_zscan_009.zarr"))
    out = find(nas, "sample 7 H1U2 fov 8")
    assert out["unique"] and out["path"].endswith(os.path.join("H1U2", "Conv_zscan_008.dax"))
    out = find(nas, "rpe1 H11C12 9")                            # a bare FOV beside the round: certain
    assert out["unique"] and out["path"].endswith("Conv_zscan_009.zarr")
    out = find(nas, "H11C12 rpe1 9")                            # beside a project word: never certain
    assert out["ok"] and not out["unique"] and out["path"] is None
    assert [c["fov"] for c in out["candidates"]] == [9] and "say 'FOV 9' if it is" in out["notes"][-1]
    out = find(nas, "rpe1 H11C12 9 10")
    assert not out["ok"] and out["error"].startswith("two FOV numbers: 9 and 10")


def test_a_number_inside_another_projects_date_is_not_a_project_word(tmp_path):
    s8 = tmp_path / "Lab_NAS_8"
    round_folder(s8 / "20261022_RPE1_hrct_full_3nM" / "Experiments" / "H11C12", "zarr", (8, 9))
    round_folder(s8 / "20260301_other" / "Experiments" / "H11C12", "zarr", (9,))      # 30 in its date
    want = str(s8 / "20261022_RPE1_hrct_full_3nM" / "Experiments" / "H11C12" / "Conv_zscan_009.zarr")
    roots = (str(s8),)
    out = locate.find("FOV 9 of H11C12 in RPE1 at z 30".split(), roots, CountingFs())
    assert out["ok"] and out["unique"] and out["path"] == want    # z 30: a position, said in a note
    assert any("'z 30' is a position" in n for n in out["notes"])
    out = locate.find("FOV 9 of H11C12 in RPE1 30".split(), roots, CountingFs())
    assert out["ok"] and out["path"] == want and out["query"]["project"] == ["rpe1"]
    assert any("'30' was left out" in n for n in out["notes"])
    out = locate.find("FOV 9 of H11C12 2026 RPE1".split(), roots, CountingFs())    # (the start of a part)
    assert out["ok"] and out["path"] == want and "2026" in out["query"]["project"]


def test_a_round_prefix_beside_a_project_named_like_it(nas):
    s6, _ = nas
    out = find(nas, "sample7 H1 fov 8")                         # H1 is a round (H1U2), not the H19 of the project
    assert out["unique"] and out["path"] == os.path.join(s6, "20260812_H19_sample7_CTP04", "Experiments", "H1U2",
                                                         "Conv_zscan_008.dax")


def test_a_fov_is_found_by_its_path_without_listing_its_round(nas):
    s6, s8 = nas
    out = find(nas, "FOV 9 of H11C12 in the hrct_full project")
    want = os.path.join(s8, "20261022_RPE1_hrct_full_3nM", "Experiments", "H11C12", "Conv_zscan_009.zarr")
    assert out["ok"] and out["unique"] and out["path"] == want
    (c,) = out["candidates"]
    assert c == {"kind": "movie", "path": want, "project": "20261022_RPE1_hrct_full_3nM", "round": "H11C12",
                 "fov": 9, "reason": "project 20261022_RPE1_hrct_full_3nM matches 'hrct_full'; round H11C12; "
                                     "FOV 9 = Conv_zscan_009.zarr"}
    assert out["_fs"].listed == [s6, s8, os.path.join(s8, "20261022_RPE1_hrct_full_3nM", "Experiments")]
    assert out["listed"] == 3
    out = find(nas, "FOV 9 of H11C12 in the hrct_h1 project")    # the other hrct project
    assert out["unique"] and "20260901_hrct_H1_sample3" in out["path"]


def test_a_dax_movie(nas):
    s6, _ = nas
    out = find(nas, "fov 18 H1U2 sample7")
    assert out["unique"] and out["path"] == os.path.join(s6, "20260812_H19_sample7_CTP04", "Experiments", "H1U2",
                                                         "Conv_zscan_018.dax")


def test_ambiguous_words_give_every_candidate_and_no_path(nas):
    out = find(nas, "hrct H11C12 FOV 9")
    assert out["ok"] and not out["unique"] and out["path"] is None
    assert sorted(c["project"] for c in out["candidates"]) == ["20260901_hrct_H1_sample3",
                                                               "20261022_RPE1_hrct_full_3nM"]
    assert all(c["kind"] == "movie" for c in out["candidates"]) and "2 image stacks match: choose one." in out["notes"]
    out = find(nas, "rpe1 round 11 fov 2")                      # H11C12 or H10C11
    assert not out["unique"] and [c["round"] for c in out["candidates"]] == ["H10C11", "H11C12"]
    assert [c["reason"].split("; round ")[1] for c in out["candidates"]] == [
        "H10C11 (round 11: ...C11); FOV 2 = Conv_zscan_002.zarr", "H11C12 (round 11: H11...); FOV 2 = Conv_zscan_002.zarr"]


def test_a_round_prefix_or_a_project_word(nas):
    out = find(nas, "rpe1 H11 fov 2")                          # no project has H11: the round H11C12
    assert out["unique"] and out["candidates"][0]["round"] == "H11C12"
    out = find(nas, "hrct h1 H11C12 fov 9")                     # h1 is in a project's name
    assert out["unique"] and out["candidates"][0]["project"] == "20260901_hrct_H1_sample3"


def test_a_date_and_only_one_movie_that_exists(nas):
    out = find(nas, "2026-10-22 H11C12 FOV 9")                 # two projects that day; one has H11C12
    assert out["unique"] and out["candidates"][0]["project"] == "20261022_RPE1_hrct_full_3nM"


def test_missing_parts_return_the_choices(nas):
    out = find(nas, "rpe1 fov 9")                              # no round
    assert out["ok"] and not out["unique"] and out["notes"][-1] == "Give the round (e.g. H11C12)."
    assert [c["round"] for c in out["candidates"]][:3] == ["H0C1", "H1C2", "H2C3"]
    assert len(out["candidates"]) == 32 and all(c["kind"] == "round" for c in out["candidates"])
    out = find(nas, "rpe1 H11C12")                             # no FOV
    assert [c["kind"] for c in out["candidates"]] == ["round"] and "Give the FOV number." in out["notes"]
    out = find(nas, "H11C12 fov 9")                            # no project
    assert not out["unique"] and {c["kind"] for c in out["candidates"]} == {"project"}
    assert len(out["candidates"]) == 5 and out["listed"] == 2  # projects only (not temp, #recycle, ...)


def test_nothing_matches(nas):
    out = find(nas, "zebrafish fov 1")
    assert not out["ok"] and out["error"].startswith("no project folder matches 'zebrafish'")
    out = find(nas, "rpe1 H11C12 fov 250")                     # not there: its round is listed, once
    assert not out["ok"] and out["error"].startswith("no FOV 250 (Conv_zscan_250.zarr or .dax) in ")
    assert out["listed"] == 4 and out["_fs"].listed[-1].endswith("H11C12")
    out = find(nas, "rpe1 H99C100 fov 1")
    assert not out["ok"] and out["error"] == "no round matching h99c100 in 20261022_RPE1_hrct_full_3nM"


def test_a_movie_named_otherwise_and_rounds_without_experiments(nas):
    s6, _ = nas
    out = find(nas, "old_project H0C1 fov 9")
    assert out["unique"] and out["path"] == os.path.join(s6, "20250101_old_project", "H0C1", "Conv_zscan_0009.zarr")


def test_a_share_that_does_not_answer(nas):
    s6, s8 = nas
    t = time.perf_counter()
    out = find(nas, "rpe1 H11C12 fov 9", dead=(s6,), timeout=0.3)
    assert out["unique"] and out["notes"] == [f"{s6} could not be listed: no answer within 0.3 s"]
    assert time.perf_counter() - t < 1.0


def test_fast_on_a_nas_whose_round_folders_take_seconds_to_list(nas):
    t = time.perf_counter()
    out = find(nas, "FOV 9 of H11C12 in the hrct_full project", delays=True)
    took = time.perf_counter() - t
    assert out["unique"] and took < 0.5                        # listing H11C12 alone would take 2.5 s


def test_the_cli_prints_one_json_object(nas, capsys):
    s6, s8 = nas
    rc = remote.main(["find", "FOV", "9", "H11C12", "hrct_full", "--roots", f"{s6};{s8}"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["unique"] and out["path"].endswith("Conv_zscan_009.zarr")
    rc = remote.main(["find", "zebrafish", "--roots", s6])
    assert rc == 1 and json.loads(capsys.readouterr().out)["ok"] is False


def test_the_share_and_the_format_narrow_the_search(nas):
    s6, s8 = nas
    q = locate.parse("hrct_h1 H11C12 FOV 9 on Lab NAS 8 zarr".split())
    assert (q.words, q.shares, q.ext(), q.fov) == (["hrct_h1"], [8], "zarr", 9)
    want = os.path.join(s8, "20260901_hrct_H1_sample3", "Experiments", "H11C12", "Conv_zscan_009.zarr")
    for text in ("the hrct_h1 project H11C12 FOV 9 on NAS 8", "FOV 9 of H11C12 in hrct_h1 on Lab_NAS_8",
                 "hrct_h1 H11C12 FOV 9 zarr", "nas8 hrct_h1 H11C12 fov 9", "hrct_h1 on share 8 H11C12 fov 9",
                 "hrct_h1 H11C12 FOV 9.zarr"):
        out = find(nas, text)
        assert out["ok"] and out["unique"] and out["path"] == want, (text, out)
    out = find(nas, "hrct_h1 H11C12 FOV 9 zarr on NAS 8")
    assert s6 not in out["_fs"].listed and out["query"]["share"] == ["NAS 8"]
    assert out["_fs"].checked == [want]                          # only the share and the format asked for
    out = find(nas, "hrct_h1 H11C12 FOV 9 dax")                  # it is a .zarr
    assert not out["ok"] and out["error"].startswith("no FOV 9 (Conv_zscan_009.dax) in ")
    out = find(nas, "hrct H11C12 FOV 9 on NAS 6")                # both hrct projects are on NAS 8
    assert not out["ok"] and out["error"].startswith(f"no project folder matches 'hrct' in {s6}")
    out = find(nas, "hrct_h1 H11C12 FOV 9 on NAS 7")
    assert not out["ok"] and out["error"] == (f"no root searched is NAS 7 ({s6}; {s8}): give it with --roots, "
                                              f"e.g. --roots {s6[:-1]}7")


def test_the_share_of_a_root_given_as_server_and_share():
    # roots are \\server\share, which ntpath.basename takes for a drive ('')
    assert [locate._share_number(r) for r in (r"\\192.0.2.10\Lab_NAS_6", r"\\192.0.2.10\Lab_NAS_8")] == [6, 8]
    assert locate.DEFAULT_ROOTS == ()             # no share is built in
    assert locate._share_number("//192.0.2.10/Lab_NAS_8/") == 8
    assert locate._share_number(r"\\192.0.2.10\Analyzed_data") is None


def test_a_word_no_project_has_is_left_out_but_then_nothing_is_certain(nas):
    s6, s8 = nas
    want = os.path.join(s8, "20260901_hrct_H1_sample3", "Experiments", "H11C12", "Conv_zscan_009.zarr")
    out = find(nas, "now hrct_h1 H11C12 FOV 9")
    assert out["ok"] and not out["unique"] and out["path"] is None
    assert [c["path"] for c in out["candidates"]] == [want]
    assert "'now' left out: no project folder name has it (so no match is certain)." in out["notes"]
    out = find(nas, "zebrafish lizard fov 1")                   # none is known: nothing is left out
    assert not out["ok"] and out["error"].startswith("no project folder matches 'zebrafish lizard'")


def test_words_about_how_to_show_the_movie_leave_the_match_certain(nas, tmp_path):
    """The user's words, passed on by Claude ('open FOV 9 of H11C12 in hrct_h1 in color'): the
    words about the view are left out with a note naming the open option, and the one movie
    that matches is still returned as certain."""
    s6, s8 = nas
    want = os.path.join(s8, "20260901_hrct_H1_sample3", "Experiments", "H11C12", "Conv_zscan_009.zarr")
    for text, option in (("FOV 9 of H11C12 in the hrct_h1 project in color", "--mode color"),
                         ("FOV 9 of H11C12 in hrct_h1, only the 647 channel", "--channel 647"),
                         ("open FOV 9 of H11C12 in hrct_h1, channel 750", "--channel 750"),
                         ("FOV 9 of H11C12 in hrct_h1 in grayscale", "--mode grayscale"),
                         ("FOV 9 of H11C12 in hrct_h1 in grey", "--mode grayscale"),
                         ("FOV 9 of H11C12 in hrct_h1 composite", "--mode composite"),
                         ("FOV 9 of H11C12 in hrct_h1 all colours", "--mode composite"),
                         ("FOV 9 of H11C12 in hrct_h1 just the red", "--channel C"),
                         ("FOV 9 of H11C12 in hrct_h1 one colour at a time", "--mode color"),
                         ("FOV 9 of H11C12 in hrct_h1 middle z", "--z N"),
                         ("hrct_h1 H11C12 9 647 channel", "--channel 647")):
        out = find(nas, text)
        assert out["ok"] and out["unique"] and out["path"] == want, (text, out)
        assert any("about how to show the image stack" in n and option in n for n in out["notes"]), (text, out["notes"])
    out = find(nas, "FOV 9 of H11C12 in hrct_h1 in color")
    assert out["query"]["view"] == ["color"] and out["query"]["project"] == ["hrct_h1"]
    out = find(nas, "FOV 9 of H11C12 in hrct_h1 in color now")    # another word no project has: not certain
    assert out["ok"] and not out["unique"] and out["path"] is None
    s = tmp_path / "Lab_NAS_8"                             # a project named with such a word: its word
    round_folder(s / "20261101_red_cells" / "Experiments" / "H0C1", "zarr", (9,))
    round_folder(s / "20261022_RPE1_hrct_full_3nM" / "Experiments" / "H0C1", "zarr", (9,))
    out = locate.find("FOV 9 of H0C1 in red".split(), (str(s),), CountingFs())
    assert out["unique"] and "20261101_red_cells" in out["path"] and out["query"]["project"] == ["red"]


def test_everyday_ways_of_naming_the_channels_leave_the_match_certain(nas):
    """'showing 647 and 488', '647nm', 'far red', 'all 3 channels': about how to show the
    movie, the one movie that matches still certain; a number of channels ('all 3 channels',
    '2 channels') asks for Composite, never for channel 3 (Color kept from the movie before
    would then show the 488 channel alone)."""
    s6, s8 = nas
    want = os.path.join(s8, "20260901_hrct_H1_sample3", "Experiments", "H11C12", "Conv_zscan_009.zarr")
    for text, option in (("FOV 9 of H11C12 in hrct_h1 showing 647 and 488", None),
                         ("FOV 9 of H11C12 in hrct_h1 shown in 647", None),
                         ("FOV 9 of H11C12 in hrct_h1 647nm", "--channel 647"),
                         ("FOV 9 of H11C12 in hrct_h1 647 nm", "--channel 647"),
                         ("FOV 9 of H11C12 in hrct_h1 far red", "--channel C"),
                         ("FOV 9 of H11C12 in hrct_h1 far-red", "--channel C"),
                         ("FOV 9 of H11C12 in hrct_h1, all 3 channels", "--mode composite"),
                         ("FOV 9 of H11C12 in hrct_h1, all three channels", "--mode composite"),
                         ("FOV 9 of H11C12 in hrct_h1, all channels", "--mode composite"),
                         ("FOV 9 of H11C12 in hrct_h1, 2 channels", "--mode composite")):
        out = find(nas, text)
        assert out["ok"] and out["unique"] and out["path"] == want, (text, out)
        if option:
            assert any("about how to show the image stack" in n and option in n for n in out["notes"]), (text, out["notes"])
        assert not any("--channel 3" in n or "--channel 2" in n or "--channels" in n for n in out["notes"]), out
    out = find(nas, "FOV 9 of H11C12 in hrct_h1, the 647 and 488 channels")     # several: --channels
    assert out["unique"] and any("'488 channels'" in n and "--channels C,C" in n for n in out["notes"]), out
    out = find(nas, "FOV 9 of H11C12 in RPE1 3 nM")              # a project's own '3 nM' stays its word
    assert out["unique"] and "20261022_RPE1_hrct_full_3nM" in out["path"] and "3nm" in out["query"]["project"]
