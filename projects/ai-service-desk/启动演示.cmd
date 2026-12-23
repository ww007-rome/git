@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=..\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Local Python runtime not found.
  echo Expected: %PY%
  echo Please check that the workspace .venv folder still exists.
  pause
  exit /b 1
)
echo Starting IT Service Desk...
echo Address: http://127.0.0.1:7860
echo Keep this window open while using the demo. Press Ctrl+C to stop.
echo.
"%PY%" -X utf8 app.py --port 7860 --open %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" (
  echo.
  echo Program exited with code %CODE%.
  pause
)
endlocal
