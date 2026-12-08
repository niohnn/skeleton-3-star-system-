#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export LIBGL_ALWAYS_SOFTWARE=false

exec ./threebody
