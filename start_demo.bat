@echo off
rem Double-click: live demo with the two cameras (A1 = webcam 1, B1 = webcam 0).
rem   start_demo.bat sim          simulated people, no cameras
rem   start_demo.bat --a1 0 --b1 1   swap the cameras
cd /d "%~dp0"
if /i "%1"=="sim" (
  python tools\demo.py --sim
) else (
  python tools\demo.py %*
)
pause
