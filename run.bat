@echo off
rem Build if needed, then start the simulator.
cd /d "%~dp0"

if not exist build\bin\threebody.exe call build.bat || exit /b 1
start "" build\bin\threebody.exe
