@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0projects\crack-detector"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Local Python runtime not found:
  echo %PY%
  echo Keep the .venv folder in the workspace root.
  pause
  exit /b 1
)
echo Running YOLOv12 crack detection on the synthetic test images...
echo.
"%PY%" -X utf8 predict.py --source data\crack_yolo\images\test --imgsz 320 --conf 0.25 %*
set "CODE=%ERRORLEVEL%"
echo.
if "%CODE%"=="0" (
  echo Done. Annotated images and summary.json are in:
  echo %CD%\artifacts\predictions
) else (
  echo Program exited with code %CODE%.
)
echo.
pause
endlocal
