"""run_stackview.bat: relative movie paths come from the caller's folder, and the caller's
folder is left alone. A sitecustomize hook stops Python before the app starts."""
import json
import os
import subprocess
import sys

import pytest

BAT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_stackview.bat")
HOOK = '''import json, os, sys
if os.environ.get("SV_PROBE_OUT") and sys.orig_argv[1:3] == ["-m", "stackview"]:
    with open(os.environ["SV_PROBE_OUT"], "w") as f:
        json.dump({"cwd": os.getcwd(), "args": sys.orig_argv[3:]}, f)
    os._exit(0)
'''


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")
@pytest.mark.parametrize("arg,expected", [
    ('"my movie 1.dax"', "data dir\\my movie 1.dax"),
    ("sub\\x.zarr", "data dir\\sub\\x.zarr"),
    ("sub\\x.zarr\\", "data dir\\sub\\x.zarr"),           # a folder typed with its trailing \\
    ('"{work}\\sub\\x.zarr\\"', "data dir\\sub\\x.zarr"),
    ("", None),
])
def test_launcher_resolves_relative_paths_and_keeps_cwd(tmp_path, arg, expected):
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(HOOK)
    work = tmp_path / "data dir"
    work.mkdir()
    out = tmp_path / "probe.json"
    env = {**os.environ, "PYTHONPATH": str(hook), "SV_PROBE_OUT": str(out)}
    arg = arg.format(work=work)
    res = subprocess.run(f'cmd /d /c ""{BAT}" {arg} & cd"', cwd=str(work), env=env, shell=False,
                         capture_output=True, text=True, timeout=60)
    assert res.stdout.strip().splitlines()[-1] == str(work)        # caller's folder unchanged
    probe = json.loads(out.read_text())
    assert os.path.normcase(probe["cwd"]) == os.path.normcase(os.path.dirname(BAT))
    assert probe["args"] == ([] if expected is None else [str(tmp_path / expected)])


def _setup(tmp_path):
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(HOOK)
    work = tmp_path / "data dir"
    work.mkdir()
    out = tmp_path / "probe.json"
    return work, out, {**os.environ, "PYTHONPATH": str(hook), "SV_PROBE_OUT": str(out)}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")
@pytest.mark.parametrize("quoted", [False, True])
def test_launcher_passes_a_drive_root(tmp_path, quoted):
    r"""D:\ must reach Python as D:\ (a bare "D:\" would end in an escaped quote, giving D:")."""
    work, out, env = _setup(tmp_path)
    root = os.path.splitdrive(str(tmp_path))[0] + "\\"
    arg = f'"{root}"' if quoted else root
    subprocess.run(f'cmd /d /c ""{BAT}" {arg}"', cwd=str(work), env=env, capture_output=True, text=True,
                   timeout=60)
    assert json.loads(out.read_text())["args"] == [root]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")
def test_launcher_from_a_network_folder(tmp_path):
    r"""cmd.exe cannot start in a UNC folder (here \\.\C:\..., which cmd treats the same way)
    and falls back to %SystemRoot%: a relative movie path gets a clear message instead of
    an error about a file in C:\Windows; a full path still works."""
    work, out, env = _setup(tmp_path)
    unc = "\\\\.\\" + str(work)
    res = subprocess.run(f'cmd /d /c ""{BAT}" Conv_zscan_000.zarr"', cwd=unc, env=env,
                         capture_output=True, text=True, timeout=60)
    if "UNC paths are not supported" not in res.stderr:
        pytest.skip("cmd.exe accepts UNC folders here (DisableUNCCheck)")
    assert res.returncode == 2 and not out.exists()
    assert "network folder" in res.stdout and "full path" in res.stdout
    full = str(work / "Conv_zscan_000.zarr")
    res = subprocess.run(f'cmd /d /c ""{BAT}" "{full}""', cwd=unc, env=env,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and json.loads(out.read_text())["args"] == [full]
