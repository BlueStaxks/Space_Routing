# Progress log

Work order from `ROUTE_SEARCH_BRIEF.md` section 9. Times are wall clock on the RTX 5080.

## Step 0: safety net

Commits `b2fc166`, `6b2ee77` (on top of `65ae6ce`, the untouched code).

- `git init` with `.gitignore` for `x64/`, `.vs/`, `CudaRuntime1/`, `*.bin` and `out/`.
  `ephemeris.bin` stays on disk but is not in git.
- Build: neither configuration built as found. The user-wide vcpkg integration now
  points at `C:\Projects\vcpkg`, which has no GLEW/GLFW/GLM, and the Debug paths
  pointed at the unzipped-never `pre_installations` folders. Both configurations
  now use `..\vcpkg\installed\x64-windows` (debug libs for Debug), target `sm_120`,
  and copy the GLEW/GLFW DLLs next to the exe. Implicit vcpkg integration is off.
- **Deviation:** CUDA 13.2 refuses the MSVC 14.52 STL ("expected CUDA 13.4 or
  newer"), and `cudafe++` then crashes. `_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`
  is defined for the CUDA compile. Remove it once CUDA 13.4+ is installed.
- `--headless --bench phase1 [--grid N] [--out-dir DIR]` runs the old Phase 1
  without a window and writes the porkchop PNG, raw coarse heatmap, survivors and
  a summary to `out/`.
- **Bug fixed:** the Phase 1 fine pass wrote to a null heatmap pointer and always
  died with "illegal memory access". The coarse PNG matched the committed
  `tli_porkchop_coarse.png` byte for byte before the fix.
- **Deviation:** a full 500x500 Release run takes more than 5 minutes (coarse
  pass about 5 min; the fine pass runs survivors for the whole week), so the
  baseline uses `--grid 100` (10 000 threads per pass). No Debug baseline was run
  (skipped on Henry's request).

Baseline, Release, `--grid 100`:

| | value |
| --- | --- |
| coarse pass | 21.0 s, 604 survivors |
| fine pass | 29.7 s, 8884 survivors |
| heatmap hash | `2aecaa0bf85ba9af` |
| survivor hash (sorted) | `50c3a89a4c986160` |

## Step 1: refactor, same behaviour

- `compute.cu` split into `force_model.cuh` (1.5PN pull, unchanged maths),
  `propagator.cuh` (the one ship step, still semi-implicit Euler),
  `legacy_phase1.cu` (Phase 1 kernels and worker, on the shared step),
  `nbody.cu`, `viz_kernels.cu`. `main.cpp` split into `app.cpp` (window, input,
  loop), `solar_system_data.cpp`, `headless.cpp` and a small `main.cpp`.
  `config.h` holds `MissionConfig`; kernels take it by value.
- Phase 2 deleted (kernel, worker, key 2, buffers, winner logic).
- `glabals.cpp` renamed `globals.cpp`.
- Live mode now saves its week to `out/ephemeris_live.bin`; it used to overwrite
  `ephemeris.bin`.
- Check: `--bench phase1 --grid 100` gives the same coarse heatmap (byte
  identical) and the same 604 / 8884 survivors with the same sorted hash.
  Time 49.6 s.
- GPU use for steps 0-1: three Release Phase 1 runs (two full-grid attempts of
  about 5 min each, stopped or crashed in the fine pass, then 51 s and 50 s on
  the 100x100 grid).

## Step 2: engine

- `nav_table.cuh` + `ephemeris.cpp`: `ephemeris.bin` is read unchanged and a nav
  table is built at load: per frame Sun, Earth, Moon position and velocity
  (central differences, one-sided at the ends), the Earth-Moon barycenter B, and
  the far field of the other 26 bodies at B (`aFar`, full 1.5PN, and the
  Newtonian gradient `GFar`). Off-frame times use cubic Hermite.
- `force_model.cuh`: one `calculateRelativisticAccel` (signs fixed, see below),
  `ShipForceNear` (Sun, Earth, Moon exact + `aFar + GFar (x - B)`) and
  `ShipForceFull` (all 29 bodies, the full-sum switch).
- `propagator.cuh`: the one RK4 step, the one step-size rule, the shared event
  helpers (Hermite root finding for sphere crossing and periapsis). Backward runs
  use a negative step.
- Defect C confirmed and fixed: with the original signs Mercury's perihelion
  *regresses* by 43 arcsec/century; with the IERS signs it advances by 42.98.
  `ephemeris.bin` was not regenerated. The N-body kernel uses the fixed model.
- The legacy Phase 1 (and its Euler step) is deleted; key 1 in the viewer prints
  a notice until step 6.
- **Deviation (step rule):** with eta = 0.025 and 20 s as the shortest step, the
  Kepler check measured an energy drift of 2.1e-8 (limit 1e-9). The 20 s floor
  is the cause (fixed 10 s steps give 4.4e-10). The rule now also allows a 10 s
  step (one frame; its RK4 midpoint is Hermite-interpolated) and eta is tuned to
  0.012. Near Earth and the Moon the step is 10 s, in cruise still up to 640 s.

Checks (Release, `--headless --check all`, 0.5 s total):

| check | result | limit |
| --- | --- | --- |
| kepler | energy drift 4.35e-10 over 1 day (16.4 orbits), radius change 0.48 m | < 1e-9 |
| roundtrip | 0.0045 m after 3 days out and 3 back (LEO push 3.15 km/s, ends 44 Mm from the Moon) | < 10 m |
| forcesplit | 0.0027 m max over the same 3-day arc (no far field at all: 15 km) | < 10 m |
| mercury | +5.0187e-7 rad/orbit = +42.98 arcsec/century (old signs: -5.0187e-7) | +43 within 2% |

Benchmark `--bench engine`: 10 000 translunar paths for 7 days in 0.11 s,
1.1e8 RK4 steps/s, about 610 000 path-days/s. The old Euler Phase 1 fine pass
ran 10 000 paths for at most 7 days in 29.7 s (at most 2 400 path-days/s), so
the engine is at least 250x faster per simulated day.

GPU use for step 2: two `--bench engine` runs of 0.1 s; the checks run on the CPU.

## Steps 3 and 4: forward and backward swarms

One commit for both (the headless driver and checks use both swarms).

- `swarm.cuh`: the shared path loops `flyForward` / `flyBackward`, the start
  states (`departureState`, `arrivalState`) and the crossing record. The kernels
  in `swarm_forward.cu` / `swarm_backward.cu` only map a thread to its knobs;
  the CPU checks call the same loops.
- Forward: 4096 departure angles x push from 15 m/s below the vis-viva minimum
  to 3.2 km/s (1 m/s spacing, +1 m/s per 40 m/s). Analytic pruning before launch
  (2-body conic vs the Moon's direction when the conic reaches the Moon's
  distance), compacted list, launched in batches of 32 768 (Windows GPU
  watchdog). Paths stop at the sphere, Earth/Moon crash, escape (500 Mm), falling
  back past apogee, or 6 days.
- Backward: arrival every 2 h from T0 + 12 h to 22 h before the end of the data,
  180 perilune angles, brake 0.68 to 5.25 km/s every 25 m/s, both orbit
  directions; time reversed to the sphere. Only sphere crossings are kept
  (atomic compaction), batches of 65 536.
- **Tuning:** the prune window started at 0.45 rad and lost 14% of the paths that
  reach the sphere (2422 of 17 254). At 1.0 rad it lost none; it is set to 1.2 rad.
  `--bench swarm` re-runs the forward swarm unpruned and fails if any are lost.

Results, Release, T0 = frame 0 (`--headless --bench swarm`):

| | value |
| --- | --- |
| forward | 89 177 paths launched (160 679 pruned before launch), 0.53 s, 169 000 paths/s; 17 254 reach the sphere |
| backward | 4 413 960 paths, 4.52 s, 978 000 paths/s; 4 394 590 reach the sphere (19 370 still inside at T0) |
| forward CPU vs GPU | 20 crossings re-flown on the CPU agree within 1.8 cm |
| pruning loss | 0 of 17 254 |
| step 4 done-check | 50 backward paths flown forward again return to their lunar orbit within 0.24 m (limit 10 m) |

GPU use for steps 3-4: four `--bench swarm` runs of about 7 s each.

## Step 5: matcher

- `matcher.cpp`: forward and backward crossings are projected on the T0 plane
  basis (in-plane position angle on the sphere, in-plane radial and tangential
  velocity, crossing time; out-of-plane gap kept aside). Backward records are
  sorted by 4-D cell key (cells = tolerances 2 Mm / 50 m/s / 1 h); each forward
  record looks in its 81 neighbouring cells, keeps the shortest-flight partner
  inside tolerance, and the forward records are ranked by flight time t2 - T0.
  Tolerances double (up to 3 times) only if nothing matches.
- Result at T0 = frame 0 (`--bench match`): 0.37 s, 23 379 pairs tested, 5 150
  within the starting tolerances (no loosening), 64 seeds. Best seeds: flight
  54 h (t2 grid is 2 h), push 3199.4 m/s at 222.6 deg, brake about 1105 m/s,
  prograde lunar orbit; gaps 0-2 Mm, 33-46 m/s, 0.5-0.9 h; out-of-plane gap < 0.01 Mm.

## Step 6: refine, verify, viewer

- `refine.cpp`: each seed (up to 12, duplicates removed) is solved by a damped
  Newton iteration on (push angle, out-of-plane tilt) at a fixed push, using the
  near-field model: stage 0 aims the signed B-plane miss, stage 1 the signed
  perilune radius (target 1.837 Mm), with the out-of-plane offset as the second
  residual. The push is then walked up toward the 3.2 km/s limit while the brake
  stays below 5.25 km/s and the flight does not get longer. The shortest result wins.
- `verifyRoute`: the winner is flown again with the full 29-body 1.5PN sum, braked
  to circular in-plane speed at perilune, and followed for 10 lunar orbits.
- `search.cpp` (`--headless --search --start-frame F`): runs both swarms, matcher,
  refine, verify; writes `out/route.bin` (same format as ship_trajectory.bin),
  `out/route_swarm.bin`, `out/route_info.txt`, `out/route_summary.txt`.
- Viewer (`app.cpp`): loads `out/route.bin` and the swarm paths at start and plays
  the route back (cyan = forward swarm sample, orange = backward swarm sample,
  red = the route). Key 1 runs a new search from the frame on screen in a worker
  thread (title bar shows progress); the result replaces what is shown.
  `--auto-exit S --screenshot file` renders off screen (hidden window, framebuffer
  object), so checks never show a window or capture the mouse.
- Old Phase 1/Phase 2 code (`compute.cu`, `legacy_phase1.*`) removed; Phase 1
  baseline numbers stay above for reference.

Results, Release:

| start frame | flight | push | brake | verify, 10 orbits (limit 100 +/- 20 km) | search time |
| --- | --- | --- | --- | --- | --- |
| 0 | 54.847 h | 3200.00 m/s at 222.81 deg | 1087.96 m/s, prograde | 100.00-100.10 km PASS | 6.1 s |
| 20000 (2.31 days) | 54.562 h | 3200.00 m/s at 222.90 deg | 1091.43 m/s, prograde | 100.00-100.10 km PASS | 3.9 s |

The near-field result and the full-sum re-flight agree to the shown digits.
12 of 12 seeds converged (4-5 Newton steps each) at frame 0. The best route uses
the whole push budget: a faster push shortens the flight, so the limit is active.

Viewer check: `CudaRuntime1.exe --auto-exit 6 --screenshot out/viewer_check.png`
exited 0 and saved a 2400x1800 image showing Earth, both swarms meeting at the
arrival point and the route ending in lunar orbit. Debug x64 also builds.

GPU use for step 6: three searches (6 s, 6 s, 4 s) and one 6 s off-screen viewer run.

Step 6 commit: 81665a0.

## Step 7: any start time

- `--generate-ephemeris --start-day D --days N --out FILE` (`nbody.cu`): the live
  `physicsKernel` (same predictor-corrector, 10 s step, now with the corrected
  1.5PN signs) runs from the J2000 initial state in one-day launches: D days
  without recording, then N days recorded one frame per step, written in
  ephemeris.bin's format. Frame 0 is one step after day D, as in ephemeris.bin.
  It refuses to overwrite an existing file outside `out/`.
- The viewer now reads and writes its route files in `--out-dir` as well, so a
  route for another ephemeris can be shown next to the default one.
- `README.md` added (build, ephemeris, viewer keys, headless commands).

Results, Release:

| check | value |
| --- | --- |
| day 0, 7 days vs the recorded ephemeris.bin | Earth and Moon agree within 1 m after 1 day, 17 m after 3.5 days, 67 m after 7 days; Earth-Moon distance equal to 0.1 mm. The gap is the 1.5PN sign fix (ephemeris.bin was recorded with the old signs) |
| generation speed | 20 days skipped in 15.0 s, 7 days recorded in 5.2 s |
| route from day 20 (`out/eph_day20.bin`, start frame 0) | flight 54.718 h, push 3200.00 m/s at 222.67 deg, brake 1101.03 m/s prograde, perilune 1.837001 Mm |
| verify, full 29-body sum, 10 lunar orbits | altitude 100.00-100.10 km (limit 100 +/- 20 km) PASS |
| search time | 15.7 s first run (backward swarm 13.9 s, GPU busy with something else); repeated: 7.0 s, backward swarm 5.4 s |
| viewer, day 20 (`--auto-exit 6 --screenshot`) | exit 0, route and both swarms shown |

Routes found so far all use the full 3.2 km/s push and take 54.6-54.8 h.

GPU use for step 7: ephemeris generation 5 s (day 0) and 20 s (day 20), two
searches (16 s, 7 s), one 6 s off-screen viewer run.

Step 7 commit: 809af6c.

## GitHub

- First target https://github.com/BlueStaxks/Space_Sim.git refused the push:
  "fatal: the receiving end does not support this repository's hash algorithm"
  (that repository was created as SHA-256; this one is SHA-1). Nothing was sent.
- Henry made https://github.com/BlueStaxks/Space_Routing.git (SHA-1, empty).
  master pushed with its full history at 809af6c (normal push, no force).

## Long stay in lunar orbit

- `verifyRoute` already flies the braked orbit to the end of the ephemeris. It
  now also reports, for that whole stay (full 29-body sum, no further burns):
  hours and orbits, altitude min/max overall and over the first and last day,
  and the osculating two-body eccentricity about the Moon after the brake, at
  the end and its maximum. The pass limit is unchanged (10 orbits, 100 +/- 20 km).
- 14-day ephemeris from day 0 (`out/eph_day0_14d.bin`, 9.6 s to generate);
  search 12.3 s (backward swarm 9.9 M paths, 10.3 s). Same route as the 7-day
  file: 54.847 h, push 3200.00 m/s, brake 1087.96 m/s.

| whole stay (281.2 h, 143.3 orbits) | value |
| --- | --- |
| altitude, overall | 99.98 to 100.11 km |
| first day / last day | 99.99-100.10 / 99.98-100.11 km |
| per-day spread, days 1-12 | 0.105, 0.103, 0.098, 0.090, 0.081, 0.085, 0.093, 0.099, 0.102, 0.104, 0.119, 0.128 km |
| eccentricity | 1.3e-8 after the brake, 7.3e-5 at the end (max) |

The spread shrinks and grows again over about 10 days (Earth's tidal pull)
with a slight rise at the end; no altitude loss. The model treats the Moon as a
point mass: no lunar mass concentrations, no lunar or Earth oblateness, no
solar radiation pressure. Those dominate a real 100 km lunar orbit, which needs
periodic small correction burns; this simulation cannot show that.

GPU use: 10 s ephemeris generation, one 12 s search.

## NASA/JPL body data, epoch 2026-01-01 00:00 TDB

- `tools/fetch_nasa_bodies.py` fetches and writes `data/bodies_2026-01-01.txt`
  (every value labelled with source and retrieval date) and
  `data/horizons_2026-01-08.txt` (Horizons states 7 days later).
- Sources: states JPL Horizons (DE441; satellites mar099, jup365, sat441l,
  ura184, nep098), barycentric, ecliptic J2000, TDB. GM NAIF gm_de440.tpc, mass
  = GM / 6.674e-5. Radii, pole, rotation rate: IAU 2015 via NAIF pck00011.tpc,
  pole evaluated at the epoch with its precession/nutation terms. C/MR^2: NASA
  planetary fact sheets for the Sun, 8 planets except Neptune, and the Moon.
- Filled from the old table (Henry's rule): C/MR^2 = 0.4 for Neptune and all
  19 other moons. Every pole and rotation rate is from IAU data.
- Axes: the old tables used (x_ecl, z_ecl, y_ecl), a mirror image, with spins
  along +Y; in that mirror the spins were effectively reversed. New axes
  (x_ecl, z_ecl, -y_ecl), a rotation: Earth's orbital angular momentum is +Y,
  Earth's spin 23.44 deg from +Y, Sun 7.25 deg, Uranus 97.7 deg.
- Loader removes the 29-body mean velocity (zero momentum); the old Sun-wobble
  adjustment applies only to the legacy tables.
- `ephemeris.bin` renamed to `ephemeris_j2000_legacy.bin` (unchanged). New
  `ephemeris.bin` generated from the 2026 data; `ephemeris.bin.bodies.txt` beside
  it records masses, spins and the epoch of frame 0. Frame 0 of new files is the
  start state itself. The viewer title shows the calendar date (TDB).

Results, Release:

| check | value |
| --- | --- |
| kepler / roundtrip / forcesplit / mercury | 7.07e-10 / 0.196 m / 0.0046 m / +42.98"/century: all PASS |
| horizons: Moon relative to Earth after 7 days | 0.199 km, 0.6 mm/s (flag above 10 km): PASS |
| horizons: planets after 7 days | Sun, Mercury, Venus, Mars < 1 m; Earth 2 m; Jupiter 0.82 km; Saturn 0.06 km; Uranus 4.9 km; Neptune 1.8 km |
| horizons: moons (no planetary oblateness in the model) | Phobos 964, Deimos 102, Io 13 432, Europa 4 187, Ganymede 1 328, Callisto 278, Titan 399, Rhea 3 407, Iapetus 4, Dione 7 735, Tethys 14 686, Enceladus 23 665, Mimas 44 566, Titania 80, Oberon 44, Umbriel 297, Ariel 664, Miranda 1 649, Triton 93 km (relative to parent) |
| route, 2026-01-01 00:00 | flight 49.810 h, push 3200.00 m/s, tilt 0.117 deg, brake 1116.74 m/s prograde; verify 99.99-100.12 km PASS; 60 orbits to end of data 99.98-100.12 km |
| route, 2026-01-21 00:00 | flight 54.171 h, push 3200.00 m/s, tilt -0.062 deg, brake 1108.56 m/s prograde; verify 100.00-100.10 km PASS |

The non-zero push tilt is new: with real data the Moon's orbit is inclined to
the plane through Earth and the Moon's positions at T0 and T0+3 days, so a small
out-of-plane push keeps the perilune in that plane.

GPU use: Horizons check 5 s, two 7-day generations (5 s, 18 s), two searches
(6 s each), one 5 s off-screen viewer run.

## Commit attribution

At Henry's request, the extra co-author lines were removed from every commit
message and master on Space_Routing was replaced once (force-with-lease from
a43a8e3 to 781bfb6). File contents, authors and dates are unchanged; the
commit hashes above were updated to the new history. The old history is kept
locally as the tag backup/before-attribution-rewrite (not pushed).

## Christmas 2026 run: departure 2026-12-25 18:00 KST

- `tools/fetch_nasa_bodies.py --utc "YYYY-MM-DD HH:MM"`: states at a UTC instant.
  TDB = UTC + 69.184 s (37 leap seconds + 32.184 s); Horizons' own UT -> TDB
  conversion agrees within -0.28 ms (checked on Earth's position). Both epochs are
  written to the data file.
- `tools/route_at.ps1 -Kst "..."`: fetch, 7-day ephemeris, Horizons check, search,
  into `out/route_<date>_<time>KST/`. Search output now ends with the departure and
  arrival times in KST/UTC/TDB; the viewer title shows KST, UTC and TDB.

Results (Release, T0 = 2026-12-25 18:00:00 KST = 09:00:00 UTC = 09:01:09.184 TDB):

| item | value |
| --- | --- |
| Horizons check, Moon relative to Earth after 7 days | 0.201 km, 0.72 mm/s: PASS |
| swarms / matcher / refine | 97 002 forward paths (165 142 pruned), 4 413 960 backward; 4 877 pairs, 64 seeds; 12 of 12 converged |
| prograde seeds (9) | all to flight 50.701 h, brake 1090.8 m/s |
| retrograde seeds (3) | all to flight 51.647 h, brake 1079.6 m/s |
| route | push 3200.00 m/s at 224.7259 deg on the parking orbit (from the Earth-to-Moon direction, in the direction of motion), tilt 0.077 deg |
| arrival | 2026-12-27 20:42:05 KST, brake 1090.84 m/s into a prograde 100 km lunar orbit |
| verify, 10 orbits | 99.99-100.12 km: PASS |
| whole stay to end of data | 117.3 h, 59.8 orbits, 99.98-100.12 km, eccentricity 5.0e-8 -> 2.6e-5 |
| viewer (off screen, 5 s) | exit 0, route and swarms shown |

GPU use: 5 s ephemeris, 5 s Horizons check, 6 s search, 5 s viewer.

## Timed (gradual) burns for the final route

Henry (2026-12-15) wanted the final route flown with gradual burns. The swarms,
matcher and instant refine stay as they are and give the seed.

**Engine.** The original code (`types.h` in the first commit) had
`engineAccel = 0.0000105` Mm/s^2 = 10.5 m/s^2: constant acceleration, no mass loss,
a 300 s push window and a 50-frame (500 s) brake budget. It thrust in a fixed
inertial direction. Now:

- The acceleration is `engineAccel` in config.h.
- The limits stay in delta-v terms: the push burns at most 3.2 km/s / 10.5 m/s^2 = 304.8 s,
  and the brake at most 500 s.
- Thrust follows the velocity: along the Earth-relative velocity for the push (with the
  out-of-plane tilt), against the Moon-relative velocity for the brake.
- Burns use RK4 with the thrust inside the force, in equal steps of at most 1 s. Ignition
  and cutoff land on step ends. Coasting is unchanged.

**Solve.** Two stages. Doing it in one step (a 4x4 Newton straight from the instant
seed) misses the Moon by thousands of km at the start, so it is split:

- Stage A: a timed push and an instant brake at perilune. The existing B-plane and
  perilune Newton runs on the angle and the tilt.
- Stage B: a 4x4 damped Newton on (angle, tilt, brake ignition, brake time), seeded with
  ignition = perilune - tau2/2. Targets at cutoff: radius 1.837 Mm, radial speed 0, speed
  circular, out of plane 0. Speeds are scaled by 1000 s, and the tolerance is 1 m.
- It converges in 5-6 + 2-3 Newton steps, in 0.05 s.

The push stays at 3.2 km/s, which still gives the shortest flight. Verify flies the
timed burns with the full 29-body sum and the same stay report.

**What timed burns change.** The 304.8 s push loses 9.3 m/s to gravity: it gives the
orbit energy of an instant 3190.7 m/s push. The ship therefore arrives about 2 h later
and slower, and the brake is about 37 m/s smaller. The brake itself loses 0.25 m/s
against an instant brake at the same perilune.

**--check finiteburn** (2026-01-01 data, start frame 0):

| engine | mid-burn angle vs instant | flight vs instant | brake vs instant |
| --- | --- | --- | --- |
| x1000 | +0.00181 deg | +0.234 s | -0.000 m/s |
| x10000 | +0.00018 deg | +0.053 s | -0.000 m/s: PASS (limits 0.001 deg, 1 s, 0.1 m/s) |
| x1 (real) | +2.08 deg | +116.6 min | -37.69 m/s |

At x1000 the angle was 0.0018 deg, above the 0.001 deg limit, so the pass test is at
x10000. The differences shrink in proportion to the burn time (10x from x1000 to
x10000), so they go to zero as the burns become instant. The other checks still pass:
kepler 7.07e-10, roundtrip 0.196 m, forcesplit 0.0046 m, mercury +42.98"/century,
horizons 0.199 km.

**Christmas: push ignition 2026-12-25 18:00:00 KST** (`out/route_20261225_1800KST/`):

| | timed burns (final) | instant (seed) |
| --- | --- | --- |
| ship angle on the parking orbit | 215.5158 deg at ignition, 24.76 deg travelled during the push | 224.7259 deg |
| push | 304.8 s, 3200.00 m/s, ends 18:05:05 KST | 3200.00 m/s |
| coast | 52.665 h | |
| brake | 2026-12-27 22:44:58 to 22:46:39 KST, 100.3 s, 1053.59 m/s | 1090.84 m/s |
| flight | 52.777 h (to cutoff) | 50.701 h (to perilune) |
| lunar orbit | prograde, 100 km | prograde |

- Retrograde alternative: 53.891 h, which also passes.
- Full-sum verify: cutoff radius error 0.1 m; 10 orbits at 99.99-100.12 km, PASS.
- Whole stay: 115.2 h, 58.7 orbits, 99.98-100.12 km.

**2026-01-01 00:00 TDB** (`out/route_20260101_0000TDB/`):

- Push at 215.1030 deg, 304.8 s.
- Brake 2026-01-03 12:42:22 to 12:44:05 KST, 102.8 s, 1079.05 m/s.
- Flight 51.754 h, against 49.810 h and a 1116.74 m/s brake instant.
- Verify 99.99-100.12 km, PASS.

**Viewer.** The burns are drawn in magenta on top of the bodies. The title shows
`BURNING push/brake, N s left`. New options `--focus earth|moon` and `--cam-distance`
make off-screen close-ups. The off-screen screenshots of both burns show the arcs.

## Viewer: dim swarms, real-time speed, true scale (Henry, 2026-12-15)

- **Swarms dimmed.** Forward paths are dim cyan and backward paths dim orange; H cycles
  dim / hidden / full. The route is drawn after the swarm, 3 px wide and bright
  red-orange, every 50 s (it was every 300-600 s). The burns are magenta, 5 px.
- **Why the default launch showed 49.81 h.** Without arguments the viewer reads
  `out\route_info.txt`. That file was still the instant-burn route saved by an earlier
  2026-01-01 search, because the timed-burn re-run had written to
  `out\route_20260101_0000TDB\`. I re-ran the default search into `out\`, so it now shows
  51.75 h and brake 1079.0 m/s. A route without timed burns is marked
  "INSTANT burns (route saved by an older version)" in the title.
- **Speed is a multiple of real time.** The old pace was `speed x 60` frames per second,
  so "10x" was 6000x real time. Playback now runs on the wall clock. Bodies, ship,
  camera and title are interpolated between 10 s frames. The default is 5000x.
  - Keys: [ ] step through 1-2-5, R jumps to 1x and back, Space pauses.
  - Measured against the system clock over 4-5 s: 1x gave 0.999 and 5000x gave 0.97-0.999
    of the set speed.
- **Scale audit.** Radii were already right: the real mean radius from the body file, in
  Mm, the same unit as the positions. There was no enlargement factor, no size clamp and
  no km/Mm or diameter mix-up. Three drawing errors are fixed:
  1. Bodies were flat discs with half-size r at the centre's depth. Seen from close by, a
     sphere subtends asin(r/d), not atan(r/d), so they were drawn too small (11% at 2
     radii). Their flat depth also hid every line behind the centre plane, so the parking
     orbit looked clipped. Now each pixel ray-casts the true sphere and writes its depth.
     Measured disc against a true sphere: Earth from 30 Mm 0.9996, Moon from 5 Mm 0.9985.
  2. Bodies were drawn light-delayed (light travel time to the camera), while the ship,
     route and trails were not. At the default 900 Mm camera that shifted Earth by about
     90 km against its own 185 km parking orbit. All are now drawn at the same instant;
     L turns the light-delay view on.
  3. The ship marker had a 200 km radius, twice the lunar orbit altitude. It is now 30 km.

| body | radius in data (km) | drawn radius (km) | ratio |
| --- | --- | --- | --- |
| Sun | 695 700 | 695 700 | 1.000 |
| Earth | 6 371.0 | 6 371.0 | 1.000 |
| Moon | 1 737.4 | 1 737.4 | 1.000 |
| Jupiter | 69 911 | 69 911 | 1.000 |

The other 25 bodies are the same: the drawn radius is the body-file radius.

## Zoom, orbit altitudes as settings, SETTINGS block in main.cpp (Henry, 2026-12-15)

- **Zoom.** Before, the camera could come no closer than 10 Mm from the target's
  centre. That is 3,600 km above Earth, and inside the Moon.
  - Now each scroll notch moves 10% of the height above the surface. The camera can go
    from 1 km above Earth or the Moon (500 m from the ship) out to 10 million Mm.
  - The near clip plane follows the height above the surface.
  - Everything is drawn relative to the camera target in double precision.
  - The ship marker shrinks to 2% of the camera distance when the camera follows the ship (S).
  - The title says which body the camera follows and how far it is.
  - Off-screen checks covered the ship during the push (500 km and 2 km away), the ship
    during the brake (300 km), the ship while coasting (1 km), Earth (20 Mm), the Moon
    (5 Mm), the Earth-Moon system (3000 Mm) and the far limit. The ship stayed centred
    within 1 px.
- **Orbit altitudes.** Both come from Henry's original code: `compute.cu` in the first commit
  (`R_parking = 6.556` at line 385, `TARGET_RADIUS = 1.837` at line 620; the same in
  `kernel.txt`). They are now settings: `s.parkingAltKm` and `s.lunarAltKm` in main.cpp, or
  `--parking-alt-km` and `--lunar-alt-km` on the command line.
  - Allowed: parking 150-2000 km, lunar 20-500 km.
  - The lunar altitude also sets the backward swarm's starting brake. The ephemeris
    reserve covers 10 lunar orbits.
  - Both altitudes are saved in `route_info.txt` and shown in the title and the summary.
- **SETTINGS block.** `main.cpp` starts with a SETTINGS block (mode SIM or VIEW, push time
  in KST, altitudes, limits, engine, lunar direction, days, viewer defaults) and an ADVANCED
  block (search tuning). SIM and VIEW live in `sim.cpp`. Results go to
  `out/sim/<start>KST_<days>d/<route settings>_<hash>/`.
- **Tests:**

| test | result |
| --- | --- |
| Christmas SIM, first run | 21 s (start state from the cache, 4.8 s ephemeris); 52.777 h, verify PASS |
| Christmas SIM, warm cache | 6.4 s |
| Christmas VIEW | 52.78 h loaded |
| 300 km / 200 km | 47.401 h, brake 1158.7 m/s; 10 lunar orbits at 199.99-200.14 km, PASS |
| VIEW, no saved result | clear message |
| bad start time | rejected |
| `--check all` | 7 PASS |
| default search | 51.754 h, unchanged |

## Mouse sensitivity, fine-tune swarm (Henry, 2026-12-15)

- **Mouse sensitivity.** It was 0.005 rad per pixel and is now 0.0017, about a third. It is
  set by `s.viewMouseSensitivity` in main.cpp. It applies per pixel of mouse movement, so the
  frame rate does not change it. Scroll zoom is separate and unchanged.
- **Fine-tune swarm.** The search now records every trial flight the refine accepts:
  - each seed's start;
  - every accepted Newton step of the instant solve;
  - each continuation step up to the push limit;
  - every step of the timed-burn solve.

  Each is flown from the push to its first perilune and saved in `route_swarm.bin` (kind 4),
  so VIEW shows them without searching again. There are at most 240. The Christmas run
  records 231; the file is 9.3 MB.
  - Drawn soft green, brighter than the coarse swarms and dimmer than the route. F toggles
    them; `s.viewFineTune` sets the start.
  - The swarm paths no longer write depth, so the route is never hidden by a path lying on it.
  - From the overview they form one green band along the route. Near the Moon they split
    into the two approach families (prograde and retrograde) and close in on the perilune.

## Mars, stage 1: general machinery (2026-12-15)

No Mars route has been searched yet; this stage makes the code able to go anywhere.

- **Viewer buffer.** The viewer's body history is sized to the file, so any length loads (or
  fails with a message). Before, files over 100000 frames (11.6 days at 10 s) wrote past the buffer.
- **Ephemeris file EPH1.** New files carry a header with the stored frame step. Integration stays
  at 10 s; `--frame-step 60` stores every 6th state. Old headerless files still load as 10 s frames.
  Nothing in the code assumes 10 s frames any more (route files, viewer clock, plane lead, checks).
- **Frame-0 velocities.** Body velocities at the first and last frame were first-order one-sided
  differences (off by a*dt/2: 0.03 m/s for Earth at 10 s, 0.18 m/s at 60 s). They are now
  second-order. With that, a 3-day translunar arc on 60 s frames ends 1.4 m from the same arc on
  10 s frames (it was 300 km before the fix). The Christmas Moon route moved from 52.777 h to 52.772 h.
- **Target.** `s.target = Target::MOON` or `Target::MARS` in main.cpp, with one line of values per
  target. MARS runs only with `s.runMars = true` as well. The code that was Moon-only (arrival, events,
  residuals, brake, timed-burn solve, verify, texts, validation) uses the target body.
- **Force model.** For Mars the swarm/refine force sums Sun, Earth, Moon, Mars, Venus, Jupiter,
  Saturn and Mercury exactly; the rest stay in the far field. The Moon trip is unchanged (Sun, Earth,
  Moon exact). `--check forcesplit --target mars`, 3 days each, against the full 29-body sum:

  | Case | Mars set | Moon-trip set |
  | --- | --- | --- |
  | translunar arc | 0.0000 m | 0.0088 m |
  | deep space, 0.2 AU from Earth | 0.000 km | 0.2 km |
  | Mars flyby through 600 Mm | 0.007 km | 163,443 km |

- **Step rule.** tau now takes the Sun, Earth, Moon and the target. Mars trips allow steps up to
  2.8 h (stepMaxK 512). Over 3 days: deep space 27 steps instead of 405, near Mars 540 instead of 814;
  positions agree within 4 m. Escape from Earth is not a failure for Mars.
- **Mars orbit check.** `--check kepler --target mars` adds one day in the 300 km Mars orbit
  (12.7 orbits): energy drift 4.1e-10 (limit 1e-9), radius change 0.8 m.
- **Viewer.** A = Mars camera, U = Sun camera. Speed 0 (now the default) plays the whole flight
  in about a minute. Mars trips draw trails around the Sun. Path vertices are two floats (value and
  rounding remainder), so paths stay accurate to metres at 1.5 AU from the anchor. Vsync is on
  (before, an open viewer window ran the GPU flat out).

## Mars, stage 2: one search protocol for every target

The search no longer aims. It runs the same protocol for the Moon and for Mars. Lambert's conic is
only printed beside a Mars route, as an independent cross-check.

1. **Forward swarm.** Level 1 covers everything:
   - every parking angle;
   - every push level up to the limit;
   - every push tilt out of the parking plane (Mars: 1° steps, ±6°; the Moon needs no tilt).

   Each path records its closest approach to the target and the time of it. Pruning uses physics only:
   - Moon: the old 2-body conic around Earth;
   - Mars: a patched conic, Earth hyperbola then Sun conic, against Mars's own conic.
2. **Zoom.** The search splits by 3 in every dimension:
   - each level keeps every cell nearer than a threshold, which shrinks by 3 per level, so it follows
     the whole ridge of arrival dates and not only the best cell;
   - before splitting, it flies the same-level neighbours of the near cells that were never flown, so
     the grid grows wherever the near cells touch its edge.

   It stops when 300 paths (Moon 200) have entered the target sphere.
3. **Backward swarm.** It runs from the target orbit:
   - every periapsis angle, both directions, every brake level, arrival times across the window;
   - the orbit tilts about the periapsis velocity (Mars: 10° steps, ±20°);
   - the base plane is Mars's own orbital plane for Mars, and the parking plane for the Moon.

   Zoom levels go to the cells whose crossings come nearest the forward crossings in position,
   velocity and time, with the same edge growth, until the matcher has seeds.
4. **Collision.** Crossings meet on the full sphere of influence: Moon 66 Mm, Mars 577 Mm. Matching
   is in 3D: in-plane angle, radial and along-track speed, time, and now out-of-plane position and
   velocity.
5. **Refine (Mars).** The arrival orbit is the plane that contains the incoming asymptote and is tilted
   least to Mars's orbital plane. The prograde and retrograde cases are its two sides. The brake, the
   timed brake and the verify use that orbit's own normal.

**Parking plane rule (both targets).** The plane holds the target's position and its velocity
relative to the origin at departure.
- Moon: it moves 0.017° from the old plane. The Christmas route is unchanged at 52.772 h and passes.
- Mars: it is tilted 10.7° to Earth's orbital plane.

| Test | Result |
| --- | --- |
| Moon Christmas SIM | 52.772 h, PASS (forward 1 level, 97,002 paths; backward 4,438,080 paths); SIM 17.5 s (before: 14.3 s) |
| `--check lambert` | Curtis example 5.2: 5e-5 km/s from the book, PASS |
| `--check matcher` (synthetic) | identical pair matched, 2 z-tolerances apart rejected, half a tolerance matched, shorter flight chosen, PASS |
| `--check arrival --target mars` | 18 backward paths from the 300 km Mars orbit to a 50 Mm sphere, against the 2-body hyperbola: speed 0.008 m/s, time 0.0 s, periapsis 0.06 km, plane 0.0003°, PASS |
| `--check all`, `--bench swarm` (Moon, Christmas) | all PASS |

Not yet run: any Mars search, the 202-day Mars ephemeris, the Mars zoom and refine on real data,
and the JPL comparison over the full flight length.

### Stage 2 change: the departure plane by hierarchy, and plane tilt as the third dimension

- **Base plane.** It depends on how the target relates to the origin:
  - A target that orbits the origin (the Moon) uses their mutual orbital plane, as before.
  - Origin and target that orbit the same parent (Earth and Mars around the Sun) use the origin's own
    orbital plane around that parent at T0. U points along the Sun-to-Earth line.

  The earlier rule (the target's position and relative velocity) was nearly degenerate for two
  planets: it put the Mars parking plane 10.7° off Earth's orbital plane.
- **Third dimension for Mars: the parking orbit's own tilt.** The orbit rotates about the
  Sun-to-Earth line, and the push stays along the velocity, so there is no plane-change loss. Tilts
  from -90° to +90° reach every direction in the sky. Level 1 covers ±15° in 1° steps, and edge
  growth extends it. A tilted push (the old third dimension) moved the asymptote only about 0.34° per
  degree and cost perigee speed.
- **Moon.** The parking orbit stays in the Earth-Moon plane, and the small push tilt stays the
  out-of-plane unknown, as before. The Christmas route is unchanged: 52.772 h, PASS.
- **Refine, timed burns, pruning, verify.** For Mars the out-of-plane unknown is the plane tilt, and
  the timed push burns along the velocity in the tilted plane. The route report gives the parking
  plane's tilt to Earth's orbital plane and the arrival orbit's tilt to Mars's orbital plane.

| Test | Result |
| --- | --- |
| `--check planes` | Mars base plane 0 off Earth's orbital plane; Mars's orbital plane 1.848° from it; Moon 0.0173° from the old rule, PASS |
| `--check planetilt` (2-body) | 96 cases, tilts -80° to +89°: asymptote out of the tilted plane 1.7e-14°, plane tilt equals the knob to 5.5e-14°, PASS |
| Patched conic at a 5.4 km/s push | nearest at angle 266°, tilt +12°: 179 Mm from Mars at day 138; asymptote 5.68° out of Earth's orbital plane; the arrival moves 474 Mm per degree of tilt, and the asymptote turns 0.48° per degree |
| Moon Christmas SIM | 52.772 h, PASS, 16.7 s; `--check all` (Moon) all PASS |
| Mars arrival, Lambert, matcher | PASS, unchanged |

## First Mars run (2026-12-15)

Christmas departure, 2026-12-25 18:00 KST: 185 km parking orbit to a 300 km Mars orbit, push up
to 5.5 km/s, brake up to 5.25 km/s, engine 10.5 m/s².

**Data.** The ephemeris covers 202 days at 60 s frames and took 136 s to build. Against JPL
Horizons:

| Date | Earth | Mars | Moon relative to Earth |
| --- | --- | --- | --- |
| day 7 | 0.003 km | 0.000 km | 0.20 km |
| day 146 | 0.1 km | 0.1 km | 6.0 km |
| day 202 | 0.2 km | 0.2 km | 8.2 km |

The day-146 and day-202 figures come from `--check horizons-at`, with
`tools/fetch_horizons_at.py`.

**Search, 42 s:**

| Stage | Result |
| --- | --- |
| forward swarm | 118,855 paths flown (987,346 pruned before launch), 2 levels, 2,557 inside the 577 Mm sphere, 7.2 s |
| backward swarm | 534,281 paths, 4 levels, 12.4 s |
| matcher | 172 pairs, 2 seeds; the other direction was added from the same forward paths |
| refine | 4 of 4 converged, both directions |
| instant route | 145.58 days, push 5339.6 m/s, brake 5250.0 m/s (brake limit binds) |
| Lambert cross-check | push 5348.6 m/s, brake 5250.7 m/s |

**Timed-burn route (retrograde, the shorter one):**
- **Flight:** 146.147 days.
- **Push:** 513.7 s, 5393.3 m/s, starting 247.7° around the parking orbit. The parking orbit is
  tilted 13.30° to Earth's orbital plane. Departure direction: 5.50° out of Earth's orbital plane.
- **Brake:** 499.8 s, 5248.3 m/s (brake limit binds). The arrival orbit is tilted 3.61° to
  Mars's orbital plane.
- **Verify:** 10 Mars orbits at 299.88 to 300.05 km, PASS. Prograde: 146.150 days, 299.95 to 300.10 km, PASS.

**Fixes made during the run:**
1. **Timed push.** It is now solved by continuation in the engine acceleration (64 × acc down to
   acc, 1.5× steps). Seeded from the 2-body burn arc alone, the solve missed Mars's sphere.
2. **Push with timed burns.** The push now rises until a limit binds. With the instant push's
   delta-v, the 57 m/s gravity loss made the flight 157.7 days.
3. **Both directions.** If the matcher gives seeds for only one direction, the same forward paths
   are also refined for the other.
4. **Viewer.** The route always fits in the drawn-path slots. Before, fine-tune paths crowded it
   out.
5. **Report.** It names the target correctly (Mars orbit, periapsis).
6. **Parking orbit before T0.** It is now drawn in the tilted plane.

## Refactor and speed (2026-12-22)

The Moon and Mars routes did not change: `route.bin` and `route_info.txt` are byte-identical before and
after (Moon 100 and 200 km, Mars 300 and 3000 km, and three Moon searches at unusual altitudes), and so
are all GPU swarm records. The Titan route was byte-identical too after the refactor alone; then the
search was given a new goal, the shortest flight, and its route is now 38.9 days shorter (below).

| SIM (Ryzen 9 9950X3D, RTX 5080) | before | after |
| --- | --- | --- |
| Moon | 6.8 s | 3.6 s |
| Mars, 3000 km orbit | 34 s | 6.5 s |
| Titan, bodies file saved | 23.2 min | 4.0 min |

**The shortest Titan flight** (`shortest.h`). Before, the chain closer fitted the limits and then moved the
arrival earlier in steps of 6 hours. Now every date, direction and speed of the route moves, by Newton steps
on the flight time with the limits as conditions, first with instant pushes, then with the timed burns.

- The brake limit ties the arrival to a few hours of each Titan orbit (15.9 days), so arrivals one Titan
  orbit earlier are tried as long as they fit. One orbit earlier fits, two do not.
- The flight time has more than one valley over the date of the middle push, so starting dates every 50 days
  over the whole loop are tried, side by side. From most of them it ends in one of two valleys: the middle
  push in spring 2029 (2333.5 days) or in February 2028 (2328.4 days). The designer's seed and the swarm
  search now end on the same route (in orbit within 10 minutes of each other).
- A middle push that early makes the route very sensitive: 1 nm/s more there moves the ship 42 km at Titan.
  Rounding errors, added up over thousands of steps, came to kilometers there and the fine-tune often failed.
  The Titan flights now carry what every sum rounds off over to the next step (`flight.h`), and the
  fine-tune ends within meters.
- The instant pushes' limits are computed from the engine (`instantPush`), no longer fixed for 10.5 m/s^2.
- The Moon and Mars routes stay as they are: their departure is fixed and a limit already holds the flight
  time (the push for the Moon, the brake for Mars).

| Titan, limits 5.5 / 1.5 / 5.25 km/s, pass 300 km | before | after |
| --- | --- | --- |
| Push (KST) | 2027-08-22 22:02 | 2027-09-15 02:17 |
| Middle push | 2030-01-01, 1.27 km/s | 2028-02-17, 1.50 km/s |
| Earth pass | 349 km | 300 km |
| In orbit (KST) | 2034-02-14 05:43 | 2034-01-29 11:31 |
| Flight | 2367.3 days | 2328.4 days |

Other limits tried with the designer's seed, all PASS (flight in days):

| Changed limit | Flight | Changed limit | Flight |
| --- | --- | --- | --- |
| push 5.8 km/s | 2321.0 | engine 4 m/s^2 | 2354.7 |
| middle push 1.0 km/s | 2331.3 | engine 7 m/s^2 | 2330.6 |
| middle push 2.2 km/s | 2313.6 | engine 20 m/s^2 | 2327.0 |
| brake 5.0 km/s | 2375.4 | departure by 5 September | 2337.0 |
| brake 6.0 km/s | 2218.6 | departure from 10 September | 2328.4 |
| Earth pass 1000 km | 2332.4 | departure from 1 October | no route |

**What made it faster.**
- **CPU flights.** The 29-body sum runs on AVX2 or AVX-512, whichever the CPU has, with the same
  operations in the same order, so every bit is the same (`--check bodysum`). An RK4 step looks up the
  bodies at two times instead of four.
- **All cores.** Chain closer, timed burns, fine-tune and the route designer use every core.
- **GPU swarms.** The Moon and Mars paths go to the GPU in even batches, two queued at a time, so it does
  not wait for the CPU in between. The Titan paths fly in rounds of limited steps: finished paths are
  dropped and the rest sorted by the steps they still need. The kernels' maths is unchanged.
- **One load.** The Titan stages share one copy of the bodies file.

**What changed in the code.** `titan_seed.cpp` was split into the flight, the chain closer, the swarm
search and the timed burns. The viewer was split into the window, the renderer and the route files, and
no longer uses CUDA. Code that could not run any more was removed (`types.h`, `data_io.*`,
`globals.cpp`, `viz_kernels.*`, the live physics worker).

**Small differences.** `route_swarm.bin` is now the same on every run (its path order used to vary).
`--light-delay` also works with `--viewer`. T and Y do nothing on a Mars or Titan trip.

## Light travel time, surface maps and Saturn's rings (Henry, 2026-12-22)

**Light.** The lit side of a body follows the light that left the Sun r / c earlier (light delay on). The
day/night line moves by 0.006 degrees at Earth and 0.002 at Saturn. The night side stays at 6%.

**Surface maps.** `tools/fetch_textures.py` downloads a map for the Sun, every planet and every moon, turns them
all the same way round and fills what no spacecraft has seen. Mostly Solar System Scope for the Sun and the
planets, NASA for the Moon, mostly NASA, USGS and LPI maps for the other moons (`textures/SOURCES.md`).
- Each body is turned by its IAU 2015 pole and prime meridian, Earth by its sidereal time. Compared with JPL
  Horizons on 2026-01-01, 2028-03-30 and 2038-06-26, the longitude under the observer agrees within 0.003 degrees
  for all 29 bodies, so the rotation speeds are right too.
- Craters, volcanoes and seas on 23 bodies sit at their official coordinates (Rhea: within about 2 degrees).
- All maps may be shared with credit, so `textures/` is in the repository. Voyager 2 saw only the southern half of
  Uranus's moons; the rest has their average colour.
- The viewer reads the files on other threads after the window opens: all are there after 0.6 s, a picture takes
  0.2 ms as before, 1.7 GB of GPU memory. A search never reads them: Moon, Mars and Titan take the same time and
  give the same route files as before.

**Rings.** A sheet in Saturn's equator, 74,510 to 140,390 km, with the opacity Voyager 2 measured every 5 km
(a star seen through the rings, NASA PDS). Lit and unlit side, Saturn's shadow on the rings and the rings' shadow on Saturn.

**Eclipses.** Planets and moons shade each other and Saturn's rings (`shadowsOn` in `app.cpp`, `sunSeen` in `renderer.cpp`).
The shading body is placed by the same light-time rule as the Sun, and each point gets the share of the Sun's disc it still
sees. That share is light, so it is turned into screen brightness (power 1 / 2.2): used directly, the half-shade came out
much too dark and the shadow's edge blurred. Checked without running the viewer:
- In the saved Titan bodies file, 36 of the 37 eclipses of the Sun and the Moon in NASA's catalogue from 2027 to 2034 happen,
  1 s off at the start and 3 minutes at the end; the Moon's shadow falls within 1.5 degrees of NASA's place. The other one, the
  Moon's on 2027-07-18, only grazes the half-shade: NASA makes Earth's shadow 75 km wider for the air, the viewer does not.
- The shader's formula, compiled for the CPU in 32-bit floats, agrees with counting 385,000 rays to the Sun at 3300
  points within 0.5%.
- X stops at 8 eclipses on Earth and 10 on the Moon during the Titan route, 1 on Earth on the Mars route, none on the Moon
  route. It skips those with half-shade only.

In the viewer: Australia on 2028-07-22 and the Moon on 2028-12-31 look like a drawing made separately from the same rules (99% of
the picture within 4 of 255 brightness steps), Europa and Ganymede cast their shadows on Jupiter, X lands on the right moment, and
a picture without an eclipse is the same to the last pixel as before.

**Fixed on the way.** Bodies near the edge of the picture were cut off straight, and Earth vanished when its centre was
beside the camera (ship camera in the parking orbit): the square a body is drawn on now faces the camera.

**Open.** The spin axes of Mars (2.1 degrees), Deimos (3.6) and Phobos (0.01) in `data/bodies_2026-01-01.txt` are off:
`pole()` in `tools/fetch_nasa_bodies.py` reads their angles in pairs, but the source has three numbers each. Only the
tiny relativistic spin term uses them, so no route changes noticeably. A corrected file would need a new ephemeris.
