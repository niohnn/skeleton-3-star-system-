#!/usr/bin/env bash
# Build if needed, then start the simulator (macOS, Linux, WSL).
set -euo pipefail
cd "$(dirname "$0")"

[ -x build/bin/threebody ] || ./build.sh

# Under WSL, render on the Windows GPU through Mesa's D3D12 driver. The adapter
# defaults to NVIDIA; set MESA_D3D12_DEFAULT_ADAPTER_NAME (e.g. AMD, Intel) to override.
if grep -qi microsoft /proc/version 2>/dev/null; then
    export GALLIUM_DRIVER=d3d12
    export MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"
    export LIBGL_ALWAYS_SOFTWARE=false
fi

exec build/bin/threebody
