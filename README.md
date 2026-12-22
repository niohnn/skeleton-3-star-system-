# N-body Star Systems

Real-time 3D N-body simulation of a trinary star system with planets, surrounded by
randomly generated outer systems. University project for "Intro to Computerphysics".
Units are AU, solar masses and years (G = 4π²).

## Build and run

Needs a C++17 compiler and CMake 3.16 or newer. All libraries are vendored.

| Platform | Build | Run |
| --- | --- | --- |
| macOS, Linux, WSL | `./build.sh` | `./run.sh` |
| Windows (Visual Studio 2019+) | `build.bat` | `run.bat` |

The run scripts build first if there is no binary. The executable is `build/bin/threebody`
(`threebody.exe` on Windows). It reads `shaders/` and `fonts/` from the source tree, so it can be
started from any directory. Linux builds need the X11 development packages
(`libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev` on Debian/Ubuntu).

OpenMP parallelises the O(N²) loops when the compiler supports it (on macOS:
`brew install libomp`). It uses 4 threads unless `OMP_NUM_THREADS` is set.
Under WSL, `run.sh` renders through Mesa's D3D12 driver on the NVIDIA adapter; set
`MESA_D3D12_DEFAULT_ADAPTER_NAME` to pick another.

## Controls

| Input | Action |
| --- | --- |
| Drag | Rotate the camera |
| Scroll | Zoom |
| W A S D, Space, Left Ctrl | Fly; hold Shift to go faster |
| Click | Select a body |
| F | Follow the selected body |
| P | Pause |
| H | Cycle panel / HUD only / scene only |
| F12 | Save a still to `captures/` |
| Esc twice | Quit |

## Layout

- `three_body_3d.cpp`: initial conditions, rendering, interface and main loop.
- `physics.hpp`: gravity, integrators, conserved quantities, collisions, blackbody colours.
- `shaders/`: GLSL 330 shaders and shared snippets.
- `fonts/`: Chivo (SIL Open Font License, `fonts/OFL.txt`).
- `glad/`, `glfw/`, `imgui/`, `implot/`, `stb/`: vendored libraries, trimmed to what the
  build uses; each keeps its license file. Versions are listed in `CMakeLists.txt`.
