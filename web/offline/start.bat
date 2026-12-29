@echo off
rem Serves this folder to this computer only, and opens the app in the browser. Ctrl+C stops it.
setlocal
cd /d "%~dp0"

where node >nul 2>nul
if not errorlevel 1 (
  node serve.mjs --open %*
  goto ended
)
where py >nul 2>nul
if not errorlevel 1 (
  py -3 serve.py --open %*
  goto ended
)
where python3 >nul 2>nul
if not errorlevel 1 (
  python3 serve.py --open %*
  goto ended
)
where python >nul 2>nul
if not errorlevel 1 (
  python serve.py --open %*
  goto ended
)

echo This needs Python 3 or Node.js to serve the app to your browser:
echo install one of them and run this again.
echo Or serve this folder on localhost with any web server: see README.txt.
pause
exit /b 1

:ended
if errorlevel 1 (
  echo.
  echo The server stopped with an error. It needs Python 3 or Node.js: see README.txt.
  pause
)
