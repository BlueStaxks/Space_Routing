# Route search: implementation brief

Written 2026-12-15 from the plan Henry agreed to. This file is the working spec
for the refactor and the new Earth-to-Moon route search. Update it when a
decision changes.

## 1. Goal

For a chosen start time T0, find the SHORTEST-FLIGHT transfer from a circular
low Earth orbit to a circular low lunar orbit with exactly two burns: one push
at departure (at T0) and one brake at arrival. No middle burn. A route must be
found for any T0 the ephemeris covers, even when it is inefficient. When it is
done, Henry must be able to watch the result in the existing viewer.

Method (Henry's design, keep it): shoot a swarm forward in time from Earth
orbit, shoot a second swarm backward in time from lunar orbit, and join pairs
that meet with the same position, the same velocity (direction and speed) and
the same time. A position-only match is NOT a route: the velocity difference
would be a middle burn. Grids never meet exactly, so near misses seed a Newton
solve that closes the gap.

## 2. Fixed decisions (do not change without asking)

- Keep `ephemeris.bin` and its file format (int numBodies, int totalFrames,
  then body-major double3 positions). 29 bodies, dt = 10 s, 60480 frames.
- Keep the 1.5PN force model (Newton + 1PN + Lense-Thirring) for simulation.
- Units: Mm, s, 1e24 kg. G = 6.674e-5, c = 299.792458. OpenGL Y is up.
- Both orbits lie in the Earth-Moon plane. Basis as today: U = unit(Moon -
  Earth) at the start frame, n = unit(r1 x r2) with r2 taken 25920 frames
  later (clamped), V = n x U. Compute it at T0, not at frame 0.
- Departure time T0 is an INPUT, not a search dimension. The position angle on
  the parking orbit is free.
- Objective: minimum flight time, subject to push <= maxPushDv and
  brake <= maxBrakeDv. Henry chose 3.2 km/s and 5.25 km/s on 2026-12-15
  (today's 300 s and 500 s burns at 10.5 m/s^2). Keep them as config values.
- Burns are instantaneous in the search (default, not yet confirmed by Henry).
- Lunar orbit direction: search both, the faster one wins.
- Parking orbit radius 6.556 Mm (prograde with the Moon's motion). Lunar orbit
  radius 1.837 Mm.

## 3. Current code facts

- `compute.cu` (1326 lines) has four copies of the ship integration loop:
  `phase1TLI_Kernel`, `phase2LOI_Kernel`, `generateSurvivorPreview_Kernel`,
  `generateShipHistoryKernel`. They must become one.
- Defect A: only a Debug x64 build exists (GPUDebugInfo=true, Optimization=Od).
  The Release configuration in the .vcxproj lacks the include and library
  directories that Debug has, so it cannot build.
- Defect B: `phase2LOI_Kernel` starts the ship at Earth's center with Earth's
  velocity, reads the Phase 1 angles as plain pitch/yaw, skips the parking
  orbit velocity and uses Earth + Moon Newtonian gravity only. Phase 2 is
  deleted; the backward swarm replaces it.
- Defect C (verify before changing): signs in `calculateRelativisticAccel`.
  Reference (IERS Conventions 2010, eq. 10.12, beta = gamma = 1), with
  r = target - source and v = target velocity - source velocity:
    a_1PN = GM/(c^2 r^3) * [ (4GM/r - v^2) r + 4 (r.v) v ]
    a_LT  = 2G/(c^2 r^3) * [ (3/r^2) (r x v) (r.S) + (v x S) ]
  The code uses dx = source - target = -r. That flips the sign of the whole
  1PN bracket and of the first Lense-Thirring term. Confirm with the Mercury
  check (section 8) and fix. Do NOT regenerate `ephemeris.bin` for this; the
  effect on a one-week Earth-Moon run is negligible.
- Defect D: the ship uses semi-implicit Euler at 10 s. Forward and backward
  runs then disagree by about a*dt (roughly 90 m/s near LEO). Time reversal
  needs a higher-order step (section 5).
- Defect E: body velocities come from backward differences and are zero at
  frame 0.
- `swarmHistory` stores 128 paths at every frame (186 MB). The viewer only
  draws every 100th frame.
- `searchWorkerPhase1` calls `glfwWindowShouldClose` from a worker thread and
  needs a null check for headless runs.
- The app loads `ephemeris.bin` by relative path, so the working directory
  must be the project folder.

## 4. Target structure

One implementation each of: force model, integration step, step-size rule,
event detection. Every kernel and every CPU check calls the same code. Mark
shared functions `__host__ __device__` so the CPU can run them too.

| File | Holds |
| --- | --- |
| `config.h` | `MissionConfig`: radii, delta-v limits, grid sizes, sphere radius, tolerances. No magic numbers elsewhere. |
| `force_model.cuh` | `calculateRelativisticAccel`, far-field term, full-sum switch |
| `ephemeris.cu/.h` | Load `ephemeris.bin`, build the nav table |
| `propagator.cuh` | RK4 step, step-size rule, events, signed time step |
| `swarm_forward.cu`, `swarm_backward.cu` | Thin kernels: thread index -> knobs -> propagate -> crossing record |
| `matcher.cpp` | Hash-grid matching and ranking (CPU) |
| `refine.cpp/.cu` | Newton refinement and the verify flight (CPU is fine) |
| `nbody.cu` | Live solar-system kernel that produces the ephemeris |
| `viz_kernels.cu` | Kernels that fill the OpenGL buffers |
| `solar_system_data.cpp` | Masses, radii, spins, J2000 states (out of `main()`) |
| `app.cpp` | Window, input, render loop |
| `main.cpp` | Argument parsing: windowed run or `--headless` commands |

Rename `glabals.cpp` to `globals.cpp`.

## 5. Numerical design

### Nav table (built at load, file unchanged)
Per frame, contiguous: Sun, Earth, Moon position and velocity, plus the
far-field terms. Velocities by central difference (one-sided at the ends).

### Near / far force split
- Sun, Earth, Moon: exact 1.5PN at every stage.
- The other 26 bodies, once per frame at the Earth-Moon barycenter B:
  `aFar` = sum of their full 1.5PN acceleration on a point at B moving with
  B's velocity, and the symmetric gradient
  `GFar = sum GM_j * (3 d d^T / |d|^5 - I / |d|^3)`, d = r_j - B.
  Ship: `a = aSun + aEarth + aMoon + aFar + GFar * (x - B)`.
- Keep the full 29-body sum behind a switch. The verify flight uses it, and
  the force-split check compares the two.

### Integrator
- Classical RK4 on (position, velocity) in the heliocentric frame, double
  precision. Velocity-dependent 1.5PN terms need no special handling.
- Step h = +/- 2k frames (k = 1, 2, 4, ... 32, so 20 s to 640 s). The RK4
  midpoint then lands on a stored frame: no ephemeris interpolation.
- Step rule: tau = min(sqrt(rE^3 / GM_E), sqrt(rM^3 / GM_M)); choose the
  largest allowed step with h <= eta * tau, eta = 0.025 to start. Tune eta
  with the round-trip check. Shrink near the ends of the ephemeris.
- Backward runs use the same code with a negative step. No sign flips in the
  force model.

### Events (shared helpers, located by cubic Hermite between step ends)
- Moon sphere crossing: |ship - Moon| = sphereRadius (66 Mm). Inbound for
  forward runs, outbound (in reversed time) for backward runs.
- Perilune: (rho . rho') changes sign, rho = ship - Moon.
- Earth crash (rE < 6.371), Moon crash (rM < 1.737), escape (rE > 500), end of
  ephemeris.

## 6. The search

### Forward swarm (GPU)
- Start at T0: pos = Earth + R_park (cos th U + sin th V),
  t = -sin th U + cos th V, vel = EarthVel + (vCirc + dv1) t.
- Knobs: th (start with 4096 values), dv1 from the analytic minimum (apogee
  must reach Moon distance - sphereRadius, vis-viva) up to maxPushDv. Start
  with 1 m/s spacing and widen the spacing as dv1 grows.
- Prune analytically BEFORE launch and compact the candidate list, so no GPU
  thread starts dead. Stop each path at the sphere, a crash, or escape.
- Record at the sphere: crossing time, rho (3), rho' (3) relative to the Moon,
  knob values.

### Backward swarm (GPU)
- Start at arrival time t2 on the lunar orbit:
  pos = Moon + R_llo (cos th2 U + sin th2 V), t = dir (-sin th2 U + cos th2 V),
  vel = MoonVel + (vCircMoon + dv2) t. This is the state just before the
  brake. Integrate with a negative step until it leaves the sphere.
- Knobs: t2 (start every 2 h, from T0 + 12 h to the end of usable data),
  th2 (start with 180 values), dv2 from Moon escape excess (about 0.68 km/s)
  to maxBrakeDv (start with 25 m/s spacing), dir = +1 and -1.
- In Moon-centered axes this family changes slowly with t2, so t2 can be
  coarse. Same record format as the forward swarm.

### Matcher (CPU)
- Project rho and rho' onto (U, V, n). Match on in-plane position angle on
  the sphere, in-plane velocity (radial, tangential) and crossing time. Track
  the out-of-plane gap separately; the refine step removes it.
- Hash grid, compare same and neighboring cells. Starting tolerances: 2 Mm,
  50 m/s, 1 h. Loosen if no seeds appear; Newton does the precise work.
- Rank feasible pairs (dv1 <= maxPushDv, dv2 <= maxBrakeDv) by flight time
  t2 - T0, shortest first. Keep the best 64 as seeds.

### Refine (forward single shooting)
- Unknowns: th, dv1, and a small out-of-plane tilt beta of the push
  (push direction = cos beta t + sin beta n).
- Targets: perilune radius = R_llo, perilune position in the plane (z = 0).
  Target signed quantities (angular momentum about the Moon or B-plane
  components) first, then finish on the true perilune radius. Damped Newton,
  finite-difference Jacobian.
- Brake = (in-plane circular velocity at the perilune point, in the direction
  the ship is already going) - (arrival velocity). One instantaneous burn.
- Then move along the solution family toward shorter flight until dv1 reaches
  maxPushDv or the brake reaches maxBrakeDv.

### Verify
Fly the winner with the FULL 29-body 1.5PN sum: push, coast, brake, then 10
lunar orbits. Pass if altitude stays within 20 km of 100 km.

## 7. Viewer (what Henry will look at)

- Keep the current camera, trail and speed keys (E, M, S, T, Y, [ ]).
- Key 1 runs the whole search for the current start time, with progress in
  the window title.
- Draw 128 sampled forward paths and 128 sampled backward paths in two
  colors, then the final route with the ship playing back along it, through
  the brake and the lunar orbits.
- Show start time, flight time, push and brake in the title and print them to
  the console.
- Save the result so the next launch plays it back at once (as
  `ship_trajectory.bin` does today).
- Add `--auto-exit <seconds>` and `--screenshot <file.png>` so the viewer can
  be checked without anyone at the keyboard.

## 8. Headless mode and checks

`--headless` runs without a window or OpenGL. Commands and pass limits
(starting targets):

| Command | Pass |
| --- | --- |
| `--check kepler` | Ship around Earth alone closes its orbit; relative energy drift < 1e-9 over one day |
| `--check roundtrip` | 3 days forward then 3 days backward returns within 10 m |
| `--check forcesplit` | Near/far split within 10 m of the full sum over a transfer |
| `--check mercury` | Sun + Mercury only: perihelion advances by +43 arcsec per century (about +5.0e-7 rad per orbit, prograde) |
| `--bench phase1` | Baseline: time, survivor count, porkchop PNG of the old Phase 1 |
| `--bench swarm` | Paths per second for the new swarms |
| `--search --start-frame N` | Prints the route summary and writes the route files |

## 9. Work order

Each step ends with a program that builds and runs. Commit after each step.

0. Safety net. `git init` here (ignore `x64/`, `.vs/`, the intermediate
   `CudaRuntime1/` folder and large outputs; never delete data files). Commit
   the untouched code first. Fix the Release configuration. Add `--headless`
   and `--bench phase1`. Record the baseline in Debug and Release.
1. Refactor, same behavior. Split the files; one shared propagator, still
   Euler. Delete Phase 2. Done when Phase 1 reproduces the baseline survivors.
2. Engine. Nav table, RK4 + step rule, near/far split, sign fix. Done when
   the four checks pass and the benchmark shows the gain.
3. Forward swarm.
4. Backward swarm. Done when a backward path flown forward again returns to
   its lunar orbit.
5. Matcher, ranked by shortest flight.
6. Refine, verify, viewer playback.
7. Any start time. `--generate-ephemeris --start-day D --days N --out file`
   fast-forwards the live physics to day D and records the window after it in
   the same file format. Done when a route is found from a start time outside
   the first week.

## 10. Working rules

- Never delete or overwrite `ephemeris.bin`, `backup*.txt`, `*_sim.txt` or
  `kernel.txt`. New outputs go in `out/`.
- Build Release x64 with MSBuild. Run with the project folder as the working
  directory.
- Avoid windowed runs while Henry is using the PC: the app captures the mouse.
  Use `--headless`, or `--auto-exit` with `--screenshot`.
- If a pass limit cannot be met, say so with the measured number instead of
  loosening it silently.
- Keep a short log of results per step in `docs/PROGRESS.md`: what changed,
  check results with numbers, commit hash, anything that deviates from this
  brief.
