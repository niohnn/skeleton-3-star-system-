#!/usr/bin/env bash
# Build on macOS or Linux: needs a C++17 compiler and CMake 3.16+.
set -euo pipefail
cd "$(dirname "$0")"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

echo "Build successful: build/bin/threebody"
