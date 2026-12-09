@echo off
rem StackView launcher. Runs the stackview conda env's Python directly (no activation needed).
rem Usage: run_stackview.bat [stack.dax, stack.zarr or stack.inf]   (or drop an image stack onto this file)
rem A relative path is taken from the caller's folder; the caller's folder is left unchanged.
setlocal
set "SV_PY=%USERPROFILE%\miniconda3\envs\stackview\python.exe"
set "SV_MOVIE="
if not "%~1"=="" set "SV_MOVIE=%~f1"
if not defined SV_MOVIE goto start
rem cmd.exe cannot run in a network (\\server\share) folder: it starts in %SystemRoot%
rem instead, so a relative path would be looked for there. Say so rather than open nothing.
set "SV_ARG=%~1"
set "SV_REL=1"
if "%SV_ARG:~1,1%"==":" set "SV_REL="
if "%SV_ARG:~0,2%"=="\\" set "SV_REL="
if "%SV_ARG:~0,2%"=="//" set "SV_REL="
if defined SV_REL if /i "%CD%"=="%SystemRoot%" if not exist "%SV_MOVIE%" goto network_folder
rem A folder typed as X.zarr\ would end the quoted argument in \" (an escaped quote for
rem Python), so drop one trailing backslash; a drive root such as D:\ gets a second one
rem instead ("D:\\" reaches Python as D:\).
set "SV_END=%SV_MOVIE:~-2%"
if "%SV_END%"==":\" set "SV_MOVIE=%SV_MOVIE%\"
if not "%SV_END%"==":\" if "%SV_MOVIE:~-1%"=="\" set "SV_MOVIE=%SV_MOVIE:~0,-1%"
:start
pushd "%~dp0"
if defined SV_MOVIE goto with_movie
"%SV_PY%" -m stackview
goto done
:with_movie
"%SV_PY%" -m stackview "%SV_MOVIE%"
:done
set "SV_RC=%ERRORLEVEL%"
popd
endlocal & exit /b %SV_RC%
:network_folder
echo StackView: "%SV_ARG%" was not found.
echo A relative path does not work from a network folder: cmd.exe cannot start there
echo and uses %SystemRoot% instead. Give the full path, for example
echo     run_stackview.bat "\\server\share\folder\movie.zarr"
echo or start StackView and drag the image stack onto its window (or use File ^> Open).
endlocal & exit /b 2
