r"""StackView remote control for any shell (Claude Code's Bash tool, PowerShell, cmd):

    %USERPROFILE%\miniconda3\envs\stackview\python.exe C:\StackView\stackctl.py <command> [args]

The same as stackctl.bat, but the arguments reach the command exactly as given: a .bat goes
through cmd.exe, which runs or changes an argument holding & | < > ^ % unless it is quoted.
Runs from any folder; a relative path is taken from the folder it runs in. See README.md,
"Remote control".
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.pop("STACKCTL_CWD", None)      # (set by stackctl.bat only: here the folder is the cwd)

from stackview import remote  # noqa: E402

if __name__ == "__main__":
    remote._exit(remote.main())
