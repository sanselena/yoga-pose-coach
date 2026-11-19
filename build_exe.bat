@echo off
REM Builds dist\YogaPoseCoach.exe (single file, needs no Python on the target PC)
cd /d "%~dp0"
.venv\Scripts\pyinstaller --noconfirm --clean --onefile --windowed ^
  --name YogaPoseCoach ^
  --add-data "models\pose_landmarker_full.task;models" ^
  --collect-all mediapipe ^
  --collect-data customtkinter ^
  app.py
