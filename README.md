# Space_Sim: Earth-orbit to Moon-orbit route search

CUDA + OpenGL solar-system simulator (29 bodies, 1.5 post-Newtonian forces)
with a route search: one push from a 185 km Earth parking orbit, one brake into a
100 km lunar orbit, both in the Earth-Moon plane. A forward swarm from Earth and a
time-reversed swarm from the Moon are matched on position and velocity, refined
to the shortest flight within the engine limits (push up to 3.2 km/s, brake up to
5.25 km/s), and checked with the full 29-body force sum.

Design: `docs/ROUTE_SEARCH_BRIEF.md`. Results per step: `docs/PROGRESS.md`.

## Build (Release x64)

Needs Visual Studio 2026 (toolset v145), CUDA 13.2 or newer and an NVIDIA GPU
with compute capability 12.0 (the project builds `sm_120`; change
`CodeGeneration` in `CudaRuntime1.vcxproj` for another GPU).

GLEW, GLFW, GLM and stb come from vcpkg (`x64-windows` triplet). The project
looks for them in `..\vcpkg\installed\x64-windows`; pass `/p:DepsRoot=...` to
point elsewhere.

```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe" CudaRuntime1.vcxproj -p:Configuration=Release -p:Platform=x64 -m
```

The executable is `x64\Release\CudaRuntime1.exe`. Run it with this folder
(`CudaRuntime1`) as the working directory.

With CUDA 13.2 the build defines `_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`,
because the newest MSVC STL asks for CUDA 13.4. Updating CUDA removes the need.

## Ephemeris data (needed before anything runs)

Every mode reads an ephemeris: body positions every 10 s
(`int numBodies, int frames`, then body-major `double3` in Mm). It is not in the
repository (`*.bin` is ignored). Either copy `ephemeris.bin` (29 bodies, 7 days
from J2000) into this folder, or generate one from the built-in N-body physics:

```powershell
.\x64\Release\CudaRuntime1.exe --generate-ephemeris --start-day 0 --days 7 --out out\eph_day0.bin
```

`--start-day D` fast-forwards the physics from J2000 to day D first (about
0.75 s of GPU time per simulated day), so routes can be searched at any date.
Use another ephemeris with `--ephemeris FILE`. The generator never overwrites an
existing file outside `out\`.

## Viewer

```powershell
.\x64\Release\CudaRuntime1.exe
```

It plays back the route saved in `out\` (`route.bin`, `route_swarm.bin`,
`route_info.txt`) over the ephemeris. Red is the route, cyan a sample of the
forward swarm, orange the backward (time-reversed) swarm.

| key / input | action |
| --- | --- |
| mouse | look around (the window captures the cursor) |
| scroll | zoom |
| E / M / S | camera on Earth / Moon / ship |
| T / Y | trails relative to Earth / Sun |
| [ / ] | slower / faster playback |
| 1 | search a new route from the frame on screen (title bar shows progress) |
| Esc | quit |

Options: `--ephemeris FILE`, `--out-dir DIR` (where routes are read and written),
`--playback-frame N`, and for unattended checks `--auto-exit S --screenshot FILE.png`
(renders off screen, no window, mouse left alone).

## Headless commands

```powershell
.\x64\Release\CudaRuntime1.exe --headless --search --start-frame 0
.\x64\Release\CudaRuntime1.exe --headless --check all
.\x64\Release\CudaRuntime1.exe --headless --bench engine
.\x64\Release\CudaRuntime1.exe --headless --bench swarm
.\x64\Release\CudaRuntime1.exe --headless --bench match
```

- `--search --start-frame F`: route search departing at frame F (10 s per
  frame); prints the route and writes `out\route*.bin`, `route_info.txt`,
  `route_summary.txt`. Exit code 0 when a verified route is found.
- `--check kepler|roundtrip|forcesplit|mercury|all`: numerical checks with
  pass limits; reports in `out\check_*_Release.txt`.
- `--bench engine|swarm|match`: speed of the propagator, the two swarms and the
  matcher.

Example: a route 20 days after J2000.

```powershell
.\x64\Release\CudaRuntime1.exe --generate-ephemeris --start-day 20 --days 7 --out out\eph_day20.bin
.\x64\Release\CudaRuntime1.exe --headless --search --ephemeris out\eph_day20.bin --out-dir out\day20
.\x64\Release\CudaRuntime1.exe --ephemeris out\eph_day20.bin --out-dir out\day20
```
