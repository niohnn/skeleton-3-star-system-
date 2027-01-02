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
`brew install libomp`). It defaults to 8 threads; set `OMP_NUM_THREADS` to select
between 1 and 8. Higher values are capped at 8.
Under WSL, `run.sh` renders through Mesa's D3D12 driver on the NVIDIA adapter; set
`MESA_D3D12_DEFAULT_ADAPTER_NAME` to pick another.

## Collisions

Swept-sphere contact detection resolves the earliest impact within each integration step. Outcomes
use a stochastically perturbed impact-energy-to-gravitational-disruption-energy threshold: low-energy
impacts merge, grazing impacts can hit-and-run, and more energetic impacts create a remnant plus a
stochastic, mass-distributed set of up to 16 gravitating debris fragments. The fixed debris pool holds up to
128 live fragments; collisions with fragments can merge them back into bodies, providing basic
reaccretion. If the pool is full, an otherwise disruptive impact falls back to a merge rather than
discarding mass. High-energy debris is drawn with a temperature-dependent glow and cools/condenses
over simulation time.

Rocky, gaseous, and stellar impacts use different approximate disruption thresholds; moons use the
rocky model. Merged bodies retain the survivor's identity and surface seed, blend parent color,
roughness, oblateness, and gas fraction, and retain summed physical volume. A short-lived shader
effect stretches and perturbs the remnant along the impact axis and adds animated heat-driven
plasma emission. The deformation is visual and fades; it does not change the remnant's conserved
volume.

The Scenario selector includes head-on, pre-impact setups for rock-rock, rock-moon, gas-rock,
gas-moon, star-star, star-gas, and star-rock encounters. Each pair starts 2.2 combined physical
radii apart with a Newtonian approach speed chosen for a contact speed of 1.2 mutual escape speeds.
Selecting a collision setup automatically selects a timestep no larger than 1e-7 yr and caps time
speed at 0.5x. At first contact, the solver holds the pair at physical contact while a time-varying
deformation and heat pulse play for about 1.25 seconds. This is automatic and requires no separate
UI action; afterward the merge, hit-and-run, or fragmentation outcome is applied and the ejecta
continue under gravity and hydrodynamics. Press **P** to pause and inspect the aftermath. The camera
follows the pair's barycentre through the impact and follows the remnant after a merger.
Adjust the timestep or time-speed controls to change approach playback speed. These are initial
conditions only: the existing integrator and collision model determine the outcome.

Rendered body radii use the same physical radii as collision detection: there is no display-size
inflation or approach-based shrinking. Planets and moons may therefore be subpixel from system-scale
camera distances; use object travel to observe them up close.

Vapor-rich debris also uses a bounded ideal-gas SPH model (gamma = 5/3, Wendland C2 kernel, and
artificial viscosity). Its pressure forces feed into the N-body acceleration, while pressure work and
shock heating evolve particle internal energy with CFL-limited substeps; radiative cooling and
condensation remain approximate. Partially vaporized debris is treated as a one-velocity mixture:
pressure and viscosity are scaled by vapor fraction, while density uses total particle mass. This is
an approximation, not a separate gas/solid multiphase solver.
Vapor recombination slows while debris remains hot; temperature and compression drive animated
plasma-like filaments in the debris shader. This remains an approximate ideal-gas model, not an
ionization, radiation-transport, or magnetic-plasma solver.

Impact resolution conserves mass, linear momentum, and angular momentum, including remnant spin.
Collision energy changes are assigned to internal heat when possible; any unassignable remainder is
exposed separately as a collision-energy residual rather than silently discarded or folded into the
reported energy total. SPH pair forces conserve momentum and exchange kinetic and internal energy;
cooling losses and energy added by the thermal floor are included in the conservation ledger. The
diagnostics include Newtonian orbital energy, spin and tracked thermal energy, but omit conservative
post-Newtonian energy terms; 2.5PN radiation reaction is dissipative. This is not full MHD: intact
planets and stars are not fluid meshes, and magnetic fields, radiative transfer, material strength,
and calibrated equations of state are not modeled.

## Distant-system performance model

Only the outer system nearest the camera is fully expanded at a time; the central trinary remains
resolved. Other outer systems collapse to one planetary-mass proxy. The proxy preserves that
system's total planetary mass, barycentre, and bulk momentum, and still participates in Newtonian
gravity, while its internal orbits and collisions are not integrated. Post-Newtonian corrections
are evaluated only for the resolved view system (including the central trinary when it is in view).
This deliberate approximation reduces the cost of the high-order correction and rendering work.
When a collapsed system is revisited, its planets and moons are deterministically regenerated around
the proxy state; detailed internal orbital phases and collision products are not preserved across
that collapse. Diagnostics rebaseline when the representation changes, since this proxy transition
is not an exact N-body evolution.

## Controls

| Input | Action |
| --- | --- |
| Left-drag empty space | Rotate the camera |
| Left-drag a body | Move it on a camera-facing plane; hold Shift and drag vertically to adjust depth. Simulation pauses during the drag; velocity is preserved. |
| Scroll | Zoom, or adjust follow distance |
| Time speed slider | 0.01×–10×; slow speeds accumulate fractional physics steps |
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
