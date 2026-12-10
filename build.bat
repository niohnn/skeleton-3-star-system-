@echo off
rem Build on Windows: needs Visual Studio 2019+ (C++ workload) and CMake 3.16+.
cd /d "%~dp0"

cmake -S . -B build || exit /b 1
cmake --build build --config Release --parallel || exit /b 1

echo Build successful: build\bin\threebody.exe
