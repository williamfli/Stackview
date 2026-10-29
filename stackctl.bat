@echo off
rem StackView remote control, to type in cmd.exe: stackctl ^<command^> [args]
rem From Git Bash (Claude Code) or PowerShell use stackctl.py instead (python stackctl.py ...): cmd.exe
rem runs, or changes, an argument holding ^& ^| ^< ^> ^^ %% unless it is in double quotes (%% even then).
rem e.g. stackctl open "\\server\share\...\Conv_zscan_009.zarr" --z 20 --mode color --channel 647
rem (from Git Bash, which turns \\server into \server: stackctl open //server/share/.../Conv_zscan_009.zarr)
rem Prints one JSON object; exit code 0 on success, 1 on failure (see README.md, "Remote control").
rem A relative path is taken from the caller's folder (cmd.exe cannot run in a \\server folder: give full paths).
setlocal
set "SV_PY=%USERPROFILE%\miniconda3\envs\stackview\python.exe"
set "STACKCTL_CWD=%CD%"
pushd "%~dp0"
"%SV_PY%" -m stackview.remote %*
set "SV_RC=%ERRORLEVEL%"
popd
endlocal & exit /b %SV_RC%
