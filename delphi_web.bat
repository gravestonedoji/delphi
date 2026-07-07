@echo off
rem Delphi web dashboard - double-click to start, then use the browser tab it opens.
rem Closing this window stops the DASHBOARD only; running experiments are detached
rem processes and keep going. Reopen anytime; everything resumes from disk.
cd /d "%~dp0"

rem -- python deps: verify the SERVER actually loads, not just that packages
rem    exist - catches version clashes like starlette upgraded past fastapi.
python -c "import webapp.server" 2>nul
if errorlevel 1 (
  echo installing/repairing python web dependencies...
  python -m pip install -U fastapi uvicorn[standard] httpx
  python -c "import webapp.server"
  if errorlevel 1 (
    echo.
    echo Could not load the server - the error above says why. Common fix:
    echo     python -m pip install -U fastapi starlette uvicorn
    pause
    exit /b 1
  )
)

rem -- frontend build, first start only - needs Node.js from nodejs.org -----
if not exist "webapp\web\dist\index.html" (
  echo building the web interface... first start only, takes a minute
  pushd webapp\web
  call npm install --no-fund --no-audit
  call npm run build
  popd
)

echo.
echo  Delphi dashboard: http://127.0.0.1:8400   -- keep this window open.
echo  Experiments you launch are independent processes: closing this window
echo  or the browser never kills a run; reopening resumes everything.
echo.
start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8400"
python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8400
echo.
echo server stopped.
pause
