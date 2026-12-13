@echo off
setlocal
pushd "%~dp0..\viewer" || exit /b 1

if not exist "node_modules\vite\bin\vite.js" (
  echo Viewer dependencies are missing. Run npm.cmd ci --no-audit --no-fund in viewer.
  popd
  exit /b 1
)

set "SPA_VIEWER_NODE=node.exe"
for /d %%D in ("..\outputs\spa_viewer\tools\node-*-win-x64") do (
  if exist "%%D\node.exe" set "SPA_VIEWER_NODE=%%D\node.exe"
)

if "%SPA_VIEWER_NODE%"=="node.exe" (
  where.exe node.exe >nul 2>nul
  if errorlevel 1 (
    echo Use Node.js 22.12 or later on PATH, or extract portable Node under outputs\spa_viewer\tools.
    popd
    exit /b 1
  )
)

"%SPA_VIEWER_NODE%" "node_modules\vite\bin\vite.js" --host 127.0.0.1 %*
set "SPA_VIEWER_EXIT=%ERRORLEVEL%"
popd
exit /b %SPA_VIEWER_EXIT%
