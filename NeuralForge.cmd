@echo off
rem Opens the app. Run setup.ps1 once first.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo NeuralForge isn't set up yet. Right-click setup.ps1 and choose "Run with PowerShell".
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m neuralforge.app
