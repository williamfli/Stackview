"""stackctl end to end: the command line (python -m stackview.remote, stackctl.bat) against
StackView processes, offscreen, each test with its own config dir (never the user's windows),
started by stackctl itself or by the test. Every process started is killed at the end."""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from helpers import data
from stackview import remote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAX1 = os.path.join(data("zscan"), "dax_set", "Experiments", "H1U2", "Conv_zscan_007")
ZARR1 = os.path.join(data("zscan"), "zarr_set", "Experiments", "H11C12", "Conv_zscan_000")
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows pipes and launcher")


def poll(cond, timeout=30.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.05)
    return True


class Apps:
    """stackctl and StackView processes with this test's config dir, offscreen."""

    def __init__(self, config_dir):
        self.config_dir = config_dir
        self.env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "STACKVIEW_CONFIG_DIR": str(config_dir)}
        self.env.pop("STACKCTL_CWD", None)
        self.procs = []

    def cli(self, *args, cwd=ROOT, bat=False, py=False):
        cmd = ([os.path.join(ROOT, "stackctl.bat")] if bat else [sys.executable, os.path.join(ROOT, "stackctl.py")]
               if py else [sys.executable, "-m", "stackview.remote"])
        r = subprocess.run(cmd + [str(a) for a in args], cwd=cwd, env=self.env, capture_output=True, text=True,
                           timeout=120)
        return json.loads(r.stdout), r.returncode

    def call(self, *args):
        """The same command from this process (no new Python each time): (reply, exit code)."""
        reply = json.loads(json.dumps(remote.execute([str(a) for a in args])))
        return reply, 0 if reply.get("ok") else 1

    def start(self, *args, count=1):
        """`count` StackView processes started by the test (at once), once they take commands."""
        ps = [subprocess.Popen([sys.executable, *args], cwd=ROOT, env=self.env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) for _ in range(count)]
        self.procs += ps
        assert poll(lambda: {e["pid"] for e in remote.live_windows()} >= {p.pid for p in ps})
        return ps

    def kill_all(self):
        for p in self.procs:
            p.kill()
        for entry in remote.live_windows(str(self.config_dir)):    # started by stackctl (reachable: ours)
            try:
                os.kill(entry["pid"], 9)
            except OSError:
                pass


@pytest.fixture
def apps(config_dir):
    a = Apps(config_dir)
    yield a
    a.kill_all()


def copy_movie(folder, name="Conv_zscan_007"):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in (".dax", ".inf", ".xml"):
        shutil.copyfile(DAX1 + ext, folder / (name + ext))
    return str(folder / (name + ".dax"))


def test_open_starts_stackview_when_none_is_running(apps, tmp_path):
    st, rc = apps.cli("status")
    assert rc == 1 and st == {"ok": False, "running": False, "error": "no StackView window is running"}
    movie = copy_movie(tmp_path / "my movies")
    st, rc = apps.cli("open", movie, "--z", 10, "--channel", 647, "--mode", "color")
    assert rc == 0 and st["ok"], st
    w = st["window"]
    assert w["platform"] == "offscreen" and w["pid"] != os.getpid()       # started, with this environment
    assert st["movie"]["path"] == movie and st["position"]["z"] == 10 and st["layout"]["mode"] == "Color"
    assert st["active_channels"] == [2] and st["files_root"] == str(tmp_path)
    assert [e["pid"] for e in remote.live_windows()] == [w["pid"]]
    st, rc = apps.cli("snapshot", tmp_path / "shot.png")
    assert rc == 0 and st["complete"] and (tmp_path / "shot.png").stat().st_size > 1000
    st, rc = apps.cli("goto", "--z", 3, "--mode", "composite")
    assert rc == 0 and st["position"]["z"] == 3 and st["active_channels"] == [1, 2, 3]
    st, rc = apps.cli("next")
    assert rc == 1 and st["error"] == "Conv_zscan_007.dax is the last image stack in its folder"
    st, rc = apps.cli("windows")
    assert rc == 0 and [(x["pid"], x["default"], x["responding"]) for x in st["windows"]] == [(w["pid"], True, True)]
    # stackctl.bat: a relative path from the caller's folder; the same window
    st, rc = apps.cli("open", "Conv_zscan_007.inf", "--z", 5, cwd=tmp_path / "my movies", bat=True)
    assert rc == 0 and st["window"]["pid"] == w["pid"] and st["movie"]["path"] == movie
    assert st["position"]["z"] == 5 and len(remote.live_windows()) == 1


def test_two_opens_at_once_with_no_window_start_one_stackview(apps, tmp_path):
    movies = [copy_movie(tmp_path / "a"), copy_movie(tmp_path / "b", "Conv_zscan_008")]
    ps = [subprocess.Popen([sys.executable, "-m", "stackview.remote", "open", m, "--no-raise"], cwd=ROOT, env=apps.env,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for m in movies]
    replies = [json.loads(p.communicate(timeout=120)[0]) for p in ps]
    assert all(r["ok"] for r in replies), replies
    pids = {r["window"]["pid"] for r in replies}
    assert len(pids) == 1 and [e["pid"] for e in remote.live_windows()] == list(pids)
    st, rc = apps.call("status")
    assert rc == 0 and st["movie"]["path"] in movies
    assert not os.path.exists(os.path.join(remote.registry_dir(), remote.LAUNCH_LOCK))


def test_two_windows_and_a_killed_one(apps):
    p1, p2 = apps.start("-m", "stackview", count=2)
    st, rc = apps.cli("open", DAX1 + ".dax", "--pid", p1.pid)
    assert rc == 0 and st["window"]["pid"] == p1.pid
    assert apps.call("status")[0]["window"]["pid"] == p1.pid               # raised last: the default
    st, rc = apps.call("open", ZARR1 + ".zarr", "--pid", p2.pid, "--channels", "750,488")
    assert rc == 0 and st["window"]["pid"] == p2.pid and st["active_channels"] == [1, 3]
    st = apps.call("windows")[0]
    assert [(x["pid"], x["default"]) for x in st["windows"]] == [(p2.pid, True), (p1.pid, False)]
    p2.kill()
    p2.wait()
    st, rc = apps.call("status")                                           # its entry is stale now
    assert rc == 0 and st["window"]["pid"] == p1.pid and st["movie"]["path"] == DAX1 + ".dax"
    assert [e["pid"] for e in remote.entries()] == [p1.pid]               # ... and was removed
    st, rc = apps.call("status", "--pid", p2.pid)
    assert rc == 1 and st["error"] == f"no StackView window with pid {p2.pid} (running: {p1.pid})"


def test_a_dialog_open_in_the_window_and_closing_it(apps, config_dir, tmp_path):
    (p,) = apps.start(os.path.join(ROOT, "tests", "remote_app.py"), "--dialog", DAX1 + ".dax")
    assert poll(lambda: apps.call("status")[0]["dialog"] == "Test dialog")
    st, rc = apps.cli("goto", "--z", 2)
    assert rc == 1 and st["error"] == ("StackView is showing a dialog (Test dialog): close it first "
                                       "(status and snapshot still work)")
    st, rc = apps.call("status")
    assert rc == 0 and st["position"]["z"] == 31 and st["movie"]["path"] == DAX1 + ".dax"
    st, rc = apps.call("snapshot", tmp_path / "s.png")
    assert rc == 0 and (tmp_path / "s.png").exists()
    (config_dir / "close-dialog").write_text("")
    assert poll(lambda: apps.call("status")[0]["dialog"] is None)
    st, rc = apps.call("goto", "--z", 2)
    assert rc == 0 and st["position"]["z"] == 2
    (config_dir / "close-window").write_text("")                         # closing stops serving ...
    p.wait(timeout=10)                                                    # ... and the process ends
    assert p.returncode == 0 and remote.entries() == []
    st, rc = apps.call("status")
    assert rc == 1 and st["running"] is False


def test_errors_are_json_too(apps, tmp_path):
    for args, error in [(("goto", "--z", "0"), "argument --z: numbers start at 1: '0' (stackctl -h for help)"),
                        (("contrast",), "give one of --auto, --reset, or --min A --max B (stackctl -h for help)"),
                        (("open", tmp_path / "none.dax"), f"not found: {tmp_path / 'none.dax'}")]:
        st, rc = apps.cli(*args)
        assert rc == 1 and st == {"ok": False, "error": error}
    st, rc = apps.cli("find", "FOV", "9", "--roots", str(tmp_path))
    assert rc == 1 and st["error"].startswith("no project folders")


def test_stackctl_py_takes_every_argument_as_given_from_any_folder(apps, tmp_path):
    """Git Bash and PowerShell quote only arguments with spaces: through stackctl.bat, cmd.exe would run
    the `whoami` of `rpe1&whoami>injected.txt` (and drop the arguments after it). stackctl.py passes
    them on as they are. (stackctl.bat is never run with such arguments here.)"""
    work = tmp_path / "work dir"
    work.mkdir()
    root = tmp_path / "Lab_NAS_8"
    movie = root / "20261022_A&B_100%" / "Experiments" / "H1C2" / "Conv_zscan_009.zarr"
    movie.mkdir(parents=True)
    st, rc = apps.cli("find", "rpe1&whoami>injected.txt", "fov", "9", "--roots", root, cwd=work, py=True)
    assert rc == 1 and st["error"] == f"no project folder matches 'rpe1&whoami>injected.txt' in {root}"
    assert os.listdir(work) == []                              # nothing ran, nothing was written
    st, rc = apps.cli("find", "A&B_100%", "H1C2", "fov", "9", "--roots", root, cwd=work, py=True)
    assert rc == 0 and st["unique"] and st["path"] == str(movie)
    st, rc = apps.cli("open", "sub dir\\m^1.dax", cwd=work, py=True)     # relative: from the folder it runs in
    assert rc == 1 and st == {"ok": False, "error": f"not found: {work / 'sub dir' / 'm^1.dax'}"}
