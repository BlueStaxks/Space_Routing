# Space_Sim: routes from orbit to orbit through the real solar system

CUDA + OpenGL solar-system simulator (29 bodies, 1.5 post-Newtonian forces) with a
route search: from an orbit around any planet or moon to an orbit around any other,
within the limits you set for the pushes and the brake. Slingshots on the way are found
by the search itself. You set the trip at the top of `main.cpp` and press Ctrl+F5: see
[Any trip](#any-trip).

Before that there was one search per trip: the Moon, Mars and Titan. They are still here
(`s.target`), each with its own settings.

## Any trip

```cpp
s.mode = RunMode::SIM;                    // search, check, save, show; VIEW only shows what was saved
s.target = Target::TRIP;
s.trip.from = "Moon";                     // any planet or moon
s.trip.to = "Jupiter";
s.trip.fromOrbitKm = 100;                 // lowest altitude of the start orbit, km
s.trip.toOrbitKm = 5000;                  // lowest altitude of the target orbit, km
s.trip.maxPushKms = 5.5;                  // push out of the start orbit, km/s
s.trip.maxMiddleKms = 1.5;                // all pushes on the way together, km/s
s.trip.maxBrakeKms = 5.25;                // brake into the target orbit, km/s
s.trip.departureWindow = "2027-01-01,2027-12-31";
```

The other lines (highest altitudes, which planets may give a slingshot, how many, the lowest pass, the longest
flight, how long to search) are explained beside them in `main.cpp`. Wrong values are listed before anything runs.

**SIM** does these steps, on the CPU, and then opens the viewer:

1. **Bodies.** It loads a saved bodies file that covers the departure window, the longest flight and 75 days more, or
   simulates the 29 bodies once from the NASA data in `data/` (9 years take about a minute; no download). Files are
   kept in `out\bodies\` and used again by every later trip.
2. **Route finder** (`route_plan`). It tries every order of slingshots that the settings allow, with all dates, passes and
   pushes free, on two-body arcs with instant pushes. The best orders get more tries. This only picks which routes are
   worth solving.
3. **Full physics** (`route_chain`). The best plans (`s.trip.solve`) are solved with all 29 bodies and timed burns, as arcs
   from the closest point of every body that meet at one push per leg, and then shortened: every date, direction, pass and
   push may move until the limits stop it. The shortest two are worked out to the end first.
4. **Check** (`route_flight`). The route is flown again as one straight flight, from the start orbit through every burn and
   slingshot into the target orbit and 10 times around it, and once more with half the steps. It counts only if every push,
   the brake, every pass and the orbit are within what was asked for. If not, the next plan is tried.
   If no route is left, SIM says so and why: the closest plan against every limit, and what the push, the pushes on the way
   or the brake alone would have to be (searched again for each, about 10 s). It never changes your settings.
5. The route is saved in `out\bodies\<bodies file>\trip_<from>_<to>_...\` (`route_summary.txt` has every burn and
   slingshot with its time). Other settings get another folder.

**Orbits.** With a highest altitude of 0 the orbit is round if the limits allow it. Around a giant planet they often do not:
a round orbit 5000 km above Jupiter takes a brake of 17.7 km/s. Then the orbit keeps its low point and is stretched as far
as the brake (or the push) needs, and SIM says to what. If the best plan still lacks a little, it stretches the orbit
further and searches again. But the target orbit has to last: the pull of the Sun, or of a moon's planet, moves the low
point of a stretched orbit up and down, and that may be at most half of the way to the ground (around the Moon, 100 km
up, that allows 100 x 4612 km). A highest altitude that you set yourself is taken as it is.

**Slingshots.** `"auto"` uses the planets that lie on the way: those inside the asteroid belt for every trip that touches
them, the outer ones between the two ends, and a moon's own planet for the trip from or to that moon. Mercury is used only
if the trip starts or ends there. `s.trip.minSlingshots = 1` asks for a route with a slingshot even where a direct one is
shorter. A push at a slingshot (at its closest point) counts as a push on the way.

**Trips at one planet.** Between two moons of a planet (Callisto to Io), or from a planet to its own moon and back (Earth to
the Moon), the ship flies around that planet instead of the Sun. Everything else is the same: slingshots are then at the
planet's moons (`"auto"`: the big ones; a list may name any), flights take days, the longest flight is worked out from the
moons' months, and the viewer draws every line around the planet. An orbit around the planet itself has to stay inside the
orbit of the moon at the other end. For a flight between the Earth and the Moon at a time that you choose, `Target::MOON`
is still there.

**What it is not (yet).** The route it keeps is the shortest one it found, not a proven best. The model has no air, one
constant engine acceleration (`s.engineAccelMs2`) and no loss of mass, and only Saturn's flattening.

**Tested trips.** All with departures in 2027, and all passed the check. Push, pushes on the way and brake up to 5.5, 1.5
and 5.25 km/s where nothing else is said.

| trip | slingshots found | flight |
| --- | --- | --- |
| Moon 100 km to Jupiter 5000 km | none, direct | 889.0 days |
| the same with the push up to 3.5 | Earth | 1289.6 days |
| the same with `s.trip.minSlingshots = 1` | Earth | 1256.2 days |
| Earth 185 km to Jupiter 5000 km, push up to 4.2 and 0.6 on the way | Mars, Earth | 2047.7 days |
| Earth 185 km to Saturn 5000 km | Earth | 2123.9 days |
| Earth 185 km to Titan 1000 km | Earth | 2227.8 days |
| Earth 185 km to Neptune 5000 km | Mars, Earth, Jupiter | 6973.0 days |
| Earth 185 km to Mercury 300 km | Venus | 172.7 days |
| Earth 185 km to Venus 300 km | none, direct | 149.4 days |
| Earth 185 km to Mars 300 km | none, direct | 137.3 days |
| Mars 300 km to Earth 300 km | Venus | 244.1 days |
| Saturn 5000 km to Earth 300 km | none, direct | 1388.7 days |
| Io 100 km to Earth 300 km, push up to 6 | none, direct | 856.7 days |
| Ganymede 100 km to Titan 1000 km | none, direct | 1957.0 days |
| Titan 1000 km to the Moon 100 km | Earth, Earth | 2382.0 days |
| Callisto 100 km to Io 500 km, brake up to 7, as shipped | none, direct | 1.77 days |
| the same with push 1.9, 0.2 on the way, brake 3.1 and at most 2 slingshots | Ganymede, Io | 15.96 days |
| Io 100 km to Europa 100 km, push up to 3, 0.3 on the way, brake 2 | none, direct | 0.73 days |
| Io 100 km to Jupiter 5000 km, brake up to 7 | none, direct | 0.34 days |
| Jupiter 5000 km to Io 200 km, push up to 8, brake 7 | none, direct | 0.32 days |
| Titan 1000 km to Rhea 100 km, brake up to 3 | none, direct | 1.25 days |
| Titania 100 km to Miranda 20 km, brake up to 7 | none, direct | 0.47 days |
| Neptune 5000 km to Triton 200 km, brake up to 7 | none, direct | 0.43 days |
| Earth 185 km to the Moon 100 km, push up to 3.2, 0.01 on the way | none, direct | 2.07 days |
| Moon 100 km to Earth 300 km | none, direct | 0.56 days |

To try trips without editing `main.cpp`, every `s.trip` line also works on the command line:

```powershell
.\x64\Release\CudaRuntime1.exe --run-settings --target trip --mode sim --trip from=Mars --trip to=Earth --trip fromOrbitKm=300 --trip toOrbitKm=300
```

## The Moon and Mars searches

One push from a 185 km Earth parking orbit, one brake into a
100 km lunar orbit, both in the Earth-Moon plane. A forward swarm from Earth and a
time-reversed swarm from the Moon are matched on position and velocity, refined
to the shortest flight within the engine limits (push up to 3.2 km/s, brake up to
5.25 km/s), and checked with the full 29-body force sum.

The search itself treats both burns as instant. The final route that is saved and
shown is re-solved with timed burns at the engine of the original code: a constant
10.5 m/s^2, no mass loss. The push lights at the departure time and lasts up to
304.8 s (3.2 km/s), with thrust along the velocity relative to Earth. The brake
lasts up to 500 s (5.25 km/s), with thrust against the velocity relative to the Moon,
and cuts off on the circular 100 km lunar orbit.

How the timed burns are solved, after the instant refine:

- Stage A: a timed push and an instant brake. Newton on the parking-orbit angle and
  the push tilt puts the perilune at 100 km in the plane.
- Stage B: a timed brake centred on that perilune. Newton on the angle, the tilt, the
  brake ignition time and the burn time, so that at cutoff the radius is 1.837 Mm,
  the radial speed is 0, the speed is circular and the out-of-plane offset is 0.

This is done for the best prograde and the best retrograde seed. The shortest route
that passes the full-sum verify is kept.

Design: `docs/ROUTE_SEARCH_BRIEF.md`. Results per step: `docs/PROGRESS.md`.

## Where the code is

| files | what |
| --- | --- |
| `main.cpp`, `settings.h`, `config.h` | the SETTINGS block, and the constants of the search |
| `sim.cpp` | SIM and VIEW: data, ephemeris, search and saved folders for each target |
| `headless.cpp`, `checks*.cpp`, `bench_engine.cu` | command line, numerical checks, benchmarks |
| `force_model.cuh`, `nav_table.cuh`, `propagator.cuh` | the pull on the ship, where the bodies are, and the RK4 step (CPU and GPU) |
| `body_sum.*`, `flight.*`, `parallel.*`, `solve.h` | the same on the CPU with AVX2 / AVX-512, on all cores, and the linear solver |
| `nbody.cu`, `ephemeris.*`, `solar_system_data.*` | the 29-body physics, the ephemeris files, the start data |
| `swarm*.cu*`, `gpu_batches.cuh`, `matcher.cpp`, `refine.cpp`, `search.cpp` | the Moon and Mars route search |
| `route_trip.*`, `route_plan.*`, `route_chain.*`, `route_flight.*`, `route_run.*` | any trip: its settings, the route finder, the full-physics solver, the straight check flight, and the run from one to the other |
| `long_flight.*`, `dop853.h`, `bodies_cpu.*` | 8th-order flights with long steps for that solver, and the bodies files simulated on the CPU |
| `titan_swarm.cu`, `titan_search.cpp`, `titan_seed.cpp`, `titan_timed.cpp`, `titan_flight.*`, `titan_chain.h`, `shortest.*` | the Titan route: swarms, matching, chain closer, shortest flight within the limits, timed burns and check |
| `app.cpp`, `renderer.*`, `viewer_route.*`, `route_files.*` | the viewer, and the route files it reads |
| `surface_maps.*`, `body_rotation.*` | the bodies' surface maps, and how each body is turned at a given time |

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

## Body data (NASA/JPL, epoch 2026-01-01 00:00 TDB)

`data/bodies_2026-01-01.txt` holds the starting state, mass, radius and spin of
all 29 bodies, each value labelled with its source and retrieval date:

| quantity | source |
| --- | --- |
| position, velocity | JPL Horizons (DE441 + JPL satellite ephemerides), solar-system barycentre, ecliptic J2000 |
| mass | GM from NAIF `gm_de440.tpc`, stored as GM / G (G = 6.674e-5 in sim units) |
| radius, spin axis, rotation rate | IAU 2015 values from NAIF `pck00011.tpc` |
| moment of inertia factor C/MR^2 | NASA planetary fact sheets (Sun, planets, Moon); Neptune and the other moons: old value 0.4 |

`tools/fetch_nasa_bodies.py` rebuilds it for another epoch
(`--jd`, Julian date TDB) and also writes `data/horizons_2026-01-08.txt`, the
Horizons states 7 days later, used by `--check horizons`. Simulator axes are
ecliptic J2000 rotated so +Y is ecliptic north: (x, z, -y).

## Surface maps (only for the viewer)

`textures/` holds a map for every planet and moon and Saturn's rings (70 MB). `textures/SOURCES.md` lists where each
one comes from, its licence and whom to credit. Without the files the viewer draws the bodies in flat colours. A
search never reads them. To make them again (about 200 MB of downloads; needs `pip install numpy pillow`):

```powershell
python tools/fetch_textures.py
```

`tools/fetch_body_rotation.py` writes `body_rotation_table.h`, the axis and rotation of every body, from
NAIF `pck00011.tpc`.

## Ephemeris data (needed before anything runs)

Every mode reads an ephemeris: body positions every 10 s
(`int numBodies, int frames`, then body-major `double3` in Mm), and beside it
`<file>.bodies.txt` with the masses, spins and the date of frame 0. Neither is in
the repository (`*.bin` is ignored). Generate the default one (7 days from
2026-01-01 00:00 TDB) with:

```powershell
.\x64\Release\CudaRuntime1.exe --generate-ephemeris --start-day 0 --days 7 --out ephemeris.bin
```

`--start-day D` fast-forwards the physics from the body data's epoch to day D
first (about 0.7 s of GPU time per simulated day), so routes can be searched at
any date; for example `--start-day 348` starts on 2026-12-15. `--bodies FILE`
picks other body data. The generator never overwrites an existing file outside `out\`.

Files written by `--generate-ephemeris` start with `EPH1`, version 2 since
2026-12-17: the frame step and, after it, a key of what the bodies depend on (TDB
date of frame 0, integration step, physics options, a hash of the starting states,
masses and spins, and the build time). Version 1 files and the original format
still load. `--frame-step S` stores one frame every S seconds (the integration
stays at 10 s). A long build prints a progress line about once a minute (percent,
date reached, minutes left) and writes the same line to `<file>.progress.txt`.

`--saturn-j2` adds Saturn's flattening to the body physics: the J2 term only
(J2 = 0.016290573 at R = 60,330 km, Iess et al. 2019, Cassini Grand Finale
gravity field), about Saturn's spin axis, acting on every body, with the equal
and opposite pull on Saturn. It is an approximation: no J4 or higher, and no other
planet's flattening. It is off unless asked for, so the Moon and Mars routes are
unchanged. Against JPL Horizons over 7 years from 2027-06-30 it brings Titan's
position around Saturn from 150,446 km off to 431 km off
(`tools/compare_ephemeris.py`).

The old J2000 ephemeris (hand-typed starting data) is kept as
`ephemeris_j2000_legacy.bin`; a file without a `.bodies.txt` beside it is read
with those old tables. Use any ephemeris with `--ephemeris FILE`. On the old one the surface maps
face the wrong way, as its axes are mirrored and its moons do not start where they really were.

## Titan route tools

`tools/route_designer.py` picks the dates of a route to Titan before any full-physics search
(two-body legs, instant pushes, flybys as instant turns). It never aims the search. Cases:
`--case mars-check` (reproduces the Mars trip: 145.6 days, push 5.35, brake 5.25),
`--case loop` (push, one deep-space push, Earth slingshot, Saturn) and `--case venus`
(Earth-Venus-Earth-Saturn, with resonant Earth-Earth and Venus-Venus legs). Limits:
`--push-max`, `--mid-max` (the one middle push), `--brake-max`, `--earth-min-alt`,
`--venus-min-alt`, `--target-alt` (Titan orbit, default 1000 km). The Titan brake uses the
real arrival geometry: Titan circles in Saturn's equator (its 0.3 degree tilt ignored), so a
ship arriving out of that plane meets Titan's orbit only at a node and brakes harder
(at 9.08 km/s: 5.26 km/s in the equator, 6.05 km/s at 23 degrees out of it).

`CudaRuntime1.exe --titan-seed FILE.seed.txt --ephemeris FILE` flies the designer's loop route
in the full force model (all 29 bodies at 1.5PN plus Saturn's J2 on the ship, CPU) and closes it by
multiple shooting. Then it looks for the shortest flight within the limits (`shortest.h`): every date,
direction and speed of the route may move. The limits are those of instant pushes that give the same as
timed burns at the real limits (push 5.44, brake 5.24 km/s for 5.5 and 5.25 at 10.5 m/s^2; a weaker engine
loses more). Small steps do not reach every flight, so it also tries arrivals one Titan orbit (15.9 days)
earlier, as long as they fit, and starts from middle-push dates every 50 days over the whole loop.

`CudaRuntime1.exe --titan-timed titan_seed.txt --ephemeris FILE --out-dir DIR` then turns the
seed into timed burns (engine 10.5 m/s^2): the push along the Earth-relative velocity, the middle
push in a fixed direction centred on its time, the brake against the Titan-relative velocity. It
closes them as a chain, finds the shortest flight again with the timed burns, fine-tunes the whole
route as one flight (the middle push is re-aimed from the state actually reached) and checks it with
all 29 bodies at half the step and 10 Titan orbits.

### Titan from the SETTINGS block

Set `s.target = Target::TITAN;` in `main.cpp`. The Titan limits are their own lines:
`s.titan.orbitAltKm` (1000), `s.titan.maxPushKms` (5.5), `s.titan.maxMiddleKms` (1.5),
`s.titan.maxBrakeKms` (5.25), `s.titan.earthPassMinKm` (300), `s.titan.departureWindow`
(`"2027-01-01,2027-12-31"`, UTC), `s.titan.seeds` (`"both"`, `"swarm"` or `"designer"`),
with `s.parkingAltKm` and `s.engineAccelMs2` shared.
`pushStartKst` is not used: the departure is searched in the window.

- **SIM** runs: bodies file (load or build) -> route designer (dates and sequence) -> swarm search
  (swarms A, B, C, matched; each converged triple closed) and the designer's own seed -> timed burns,
  fine-tune and the 29-body check for each -> the shortest verified flight is kept -> viewer.
  With the bodies file saved and `seeds = "both"` it takes about 4 minutes on a Ryzen 9 9950X3D and an
  RTX 5080 (designer 0.7, swarms 1.7, the shortest flight 0.7 for each seed). `"designer"` alone takes about 1.5 minutes.
- **VIEW** opens the saved route for these settings at once.

Only a route that passes the 29-body check is saved. Its folder is
`out\bodies\<bodies file>\titan_park.._orbit.._push.._mid.._brake.._pass.._acc.._<year>\`
(the whole window instead of the year if it is not a full year;
`design.json`, `titan_seed.txt`, `titan_route.txt`, `route.bin`, `route_swarm.bin`, `route_info.txt`;
each seed's own run in `swarm\` and `designer\`). `route_info.txt` keeps both routes' arrival times
(`swarmInOrbitT`, `designerInOrbitT`) and which one was kept (`keptSeed` 1 swarm, 2 designer).

**How this route was found.** The route designer fixes only the dates (departure, middle push,
Earth pass, arrival) and the sequence; the swarm search is not aimed by it.

- Swarm A leaves the 185 km parking orbit: 7 days x 600 directions x 6 push sizes (3.3 to 5.5 km/s)
  x 2 plane turns = 50,400 paths, flown to the middle-push day.
- Swarm B starts at the Earth pass: 5 days x 150 directions x 8 plane angles x 4 altitudes
  (0.3, 1.5, 6, 20 thousand km) x 5 speeds (2 to 20 km/s) = 120,000 paths, flown backward to the
  middle-push day and forward to the meeting point (2032-04-28).
- Swarm C starts on the Titan orbit: 7 days x 300 directions x 12 plane angles x 6 speeds = 151,200
  paths, flown backward to the meeting point (31,211 leave Saturn).
- Matching: every B against every A (gap in position, middle push = the velocity jump, limit 1.5
  km/s) and every C (position and velocity). Then up to 16 zoom levels around the 24 best triples:
  samples around each triple's A, B and C, local slopes from those samples by least squares, a step
  to the smallest change, the spacing shrinking as it closes. Triples under 5,000 km at both joints
  (and with the middle push in its limit) are kept, distinct when their Earth passes differ by 6 h
  or 100 km.
- Each kept triple goes through the chain closer (all 29 bodies, 1.5PN) and to its shortest flight within
  the limits; the best one is tried with earlier arrivals and other middle-push dates and becomes the
  swarm seed.

What runs where: **GPU** — the swarm flights (all levels; level 1 about 1 minute, each zoom level
about 3 s). They use a reduced gravity set: the Sun (1.5PN) and Mercury, Venus, Earth, Moon, Mars,
Jupiter, Saturn (with J2), Titan, Uranus and Neptune as Newtonian point masses, from the bodies file.
**CPU** (all threads) — the matching and zoom steps, the chain closer, the timed burns, the
fine-tune and the 29-body check, and the swarm paths drawn in the viewer.

Result (2027 window): the swarms converge in 14 levels (gaps 3 km and 30 km) to four distinct triples. Both
the designer's seed and the best triple end on the same shortest flight, 2328.4 days: it leaves on 2027-09-15
at 02:17 KST, pushes again on 2028-02-17, passes the Earth at 300 km on 2030-07-07 and is in orbit on
2034-01-29 at 11:31 KST, with the push, the middle push, the brake and the Earth pass all at their limits.
Both pass the check and both are printed; the SIM keeps the shorter one. The viewer title says which seed was kept and how much later or earlier the other one arrives.

In the viewer the swarm paths are dim (A and B cyan, C orange), the route brightest. Swarm C is drawn
by default only for the paths that arrive nearest to the route's arrival (within a day); H at full
shows all.

**Venus.** With the real brake limit no Venus route fits (Earth-Venus-Earth-Saturn, with an extra
Earth or Venus pass, all fail), so the Titan route uses the Earth loop.

**Approximations.** Saturn's flattening is J2 only (no higher terms, no rings). Titan has no
atmosphere in the model, so the orbit altitude is limited only by the 100 km floor. Titan's
0.3 degree tilt to Saturn's equator is ignored by the designer (not by the full physics).

**Step size.** This route magnifies an early error about 100 million times by Titan, so the
ship's step is much finer than for the Moon or Mars (eta 0.0015 for the flight, 0.00075 for the
check, burns in 1 s and 0.5 s steps). The check also compares the two flights.

### Bodies file (Titan)

The 29 bodies are simulated once for 2981 days (2027-01-01 to 2035-03-01; the latest arrivals
plus 10 orbits), integrated at 10 s and stored every 600 s with Saturn's J2:
`out\bodies\20270101_0000UTC_2981d_600s_j2\ephemeris.bin` (about 300 MB; with the JPL start
state `bodies.txt` and the `.bodies.txt` side file). Its header records the start, the step, the
physics and the starting data, and the SIM reads it to decide:

- a saved file that covers the span (frames 600 s or finer, J2 on) is loaded:
  `Loaded bodies from <file> (built <date>, <span>, frame step 600 s)`;
- if none covers it, or `s.rebuildBodies = true;`, the SIM downloads the JPL start state for
  January 1 of the window's year and builds a new one (about 60 minutes on this machine):
  `Building bodies (expected about 60 minutes) ...`. A recorded file is never overwritten;
  a rebuild goes into a new folder with the time added. Delete old folders by hand to free disk.

The Moon and Mars targets keep their own ephemeris files and are not affected.

## Change and run (Visual Studio)

Open the solution and edit the SETTINGS block at the top of `main.cpp`. Then press
Ctrl+F5. No command line is needed.

```cpp
s.mode = RunMode::VIEW;                   // SIM: download, build, search, verify, save, then show.
                                          // VIEW: show the saved result for these settings (no search).
s.pushStartKst = "2026-12-25 18:00:00";   // push ignition, Korea time (UTC+9)
s.target = Target::MARS;                  // MOON or MARS (TRIP and TITAN have their own lines)
s.runMars = true;                         // a MARS SIM also needs this true (long ephemeris, long search)
s.parkingAltKm = 185;                     // parking orbit altitude above Earth, km (150 to 2000)
s.engineAccelMs2 = 10.5;                  // engine acceleration, m/s^2 (1 to 100)
s.lunarDirection = LunarDirection::BOTH;  // target orbit direction: BOTH, PROGRADE or RETROGRADE
//            orbit alt km | max push | max brake | longest flight d | ephemeris d (0 = auto) | stored frame s
s.moon = {        100,         3.2,       5.25,          6,                  7,                     10 };
s.mars = {        300,         5.5,       5.25,        200,                  0,                     60 };
s.viewSpeed = 0;  s.viewSwarms = "dim";  s.viewLightDelay = true;    // speed 0: whole flight in about a minute
s.viewParkedDays = 30;                    // Titan: days flown on in the Titan orbit after arrival (0 to 60; saved by SIM)
s.viewCamera = "auto";  s.viewCameraDistanceMm = 900;                // "auto" (any trip: the whole route from above; else the Earth), "ship" or a body's name
s.viewFineTune = true;                    // green fine-tune paths (F key)
s.viewMouseSensitivity = 0.0017;          // camera turn per pixel of mouse movement, radians
```

Below it, an ADVANCED block holds the search tuning: swarm grids, match sphere,
matcher tolerances, number of seeds, and integrator step factor.

**SIM** does these steps, then opens the viewer:

1. Downloads the start state from JPL Horizons. This needs Python 3 and internet,
   and happens once per start time.
2. Builds the ephemeris, once per start time and length (about 5 s).
3. Searches the route, solves the timed burns and verifies the route with the full
   29-body sum (Moon about 4 s, Mars about 7 s).

Changing only the altitudes, limits or engine reruns step 3 only.

**VIEW** opens the saved result for exactly these settings. If there is none, it
says so; switch to SIM.

Results are saved in two places:

- `out\sim\<start>KST_<days>d\` holds the start state and the ephemeris.
- `out\sim\<start>KST_<days>d\park185_lunar100_push3.2_brake5.25_acc10.5_both_<hash>\` holds
  the route, with `settings.txt` listing every value. Different settings never
  overwrite each other.

Bad values are listed, one line each, before anything runs.

**As shipped, the block is set to TRIP and SIM:** Ctrl+F5 searches the trip from the Moon to Jupiter. With VIEW it opens
the saved one at once. `s.target = Target::TITAN` with VIEW opens the saved Titan route, and `Target::MARS` the saved
Christmas Mars route. That one came from the first Mars SIM on 2026-12-15:

- 202-day ephemeris at 60 s frames, built in about 2.3 min;
- search in about 42 s (about 7 s since 2026-12-22);
- flight 146.147 days.

To run a fresh Mars search, set `s.mode = RunMode::SIM`. For the Moon, set
`s.target = Target::MOON`; with VIEW it opens the saved Moon route, with SIM it searches
again in about 4 s.

Command-line runs still work, and their options override the block:
`--run-settings --mode sim|view --push-kst "..." --parking-alt-km KM --lunar-alt-km KM`.

## Route for any date and time (one command)

```powershell
powershell -ExecutionPolicy Bypass -File tools\route_at.ps1 -Kst "2026-12-25 18:00"
powershell -ExecutionPolicy Bypass -File tools\route_at.ps1 -Kst "2026-12-25 18:00" -ParkingAltKm 300 -LunarAltKm 200
```

The time is Korea Standard Time (UTC+9). The script fetches the real state of
all 29 bodies at that instant from JPL Horizons (UTC is converted to TDB, the
time scale the physics uses; the conversion is cross-checked against Horizons),
generates a 7-day ephemeris starting there, compares a 7-day run with Horizons
(`--check horizons`), searches the route departing at that instant, and prints
the command to watch it. Everything goes to `out\route_YYYYMMDD_HHMMKST\`
(`route_summary.txt` has the departure and arrival times). It needs Python 3 and
internet access; about 20 s of GPU time.

## Viewer

```powershell
.\x64\Release\CudaRuntime1.exe --viewer
```

It plays back the route saved in `out\` (`route.bin`, `route_swarm.bin`,
`route_info.txt`) over the ephemeris. With no arguments the SETTINGS block decides
what is shown (see above).

- **Route:** the thick bright red-orange line.
- **Engine burns:** magenta. While playback is inside a burn, the title bar shows
  `BURNING push` or `BURNING brake` and the seconds left.
- **Swarms:** dim cyan for the forward swarm, dim orange for the backward
  (time-reversed) swarm. These are search paths that were not chosen.
- **Fine-tune paths:** soft green. These are the trial flights of the second stage, which
  turns the matched seeds into the route:
  - each refined seed's starting path;
  - every accepted Newton step;
  - the continuation steps up to the push limit;
  - the timed-burn solve.

  Each is flown from the push to its first perilune. At most 240 are drawn.
- **Lighting:** planets and moons are lit by the Sun alone, with a faint night side (6%); the Sun is unlit at full brightness.
  With the light delay on, the light that reaches a body left the Sun r / c earlier (8 minutes for Earth, 80 for Saturn), and
  the lit side follows that. It moves the day/night line by about 0.01 degrees at most.
- **Eclipses:** every planet and moon shades the others and Saturn's rings: a dark core where the Sun is fully covered (it
  goes down to the 6%), and a half-shade that follows the part of the Sun's disc still seen from each point, as bright as in
  a photo. The shading body stands where its shadow left it, by the same light delay. Of the 37 eclipses of the Sun and the
  Moon in NASA's list from 2027 to 2034, 36 happen within about 3 minutes of their time. Earth's air is not modelled: the other
  one (18 July 2027) only grazes the half-shade by the thickness of the air, and the eclipsed Moon turns dark, not red. The key
  **X** jumps to an eclipse.
- **Surfaces:** real maps, mostly from spacecraft pictures, turned by the IAU 2015 axis and rotation of each body: at any moment
  the right side of Earth faces the Sun, and the Moon shows its near side to Earth. Venus shows its clouds and Titan its
  ground seen in infrared, as to the eye its haze is an even orange. The five moons of Uranus are plain on the northern
  half, which Voyager 2 saw in the dark.
- **Saturn's rings:** true size and plane, brightness and gaps from Voyager's measurements. The side turned to the Sun and the
  side the light shines through look different. Saturn casts its shadow on the rings and the rings cast theirs on Saturn.
- **Ship:** a small white diamond of fixed size on screen (6 pixels from centre to corner), never mistaken for a body.
- **Titan route:** the route line is the flight itself (not rebuilt from frames); three magenta
  burns (push, middle push, brake). A yellow ring marks the middle push and a cyan ring the
  Earth pass. Keys **G** (Saturn camera) and **N** (Titan camera); `V` frame Titan draws every
  line around Titan. Lines are drawn around the Sun by default and nothing changes on its own.
  After arrival the ship stays parked for `s.viewParkedDays` (30): the SIM flies it on in the
  same model and step as the check, kept every 60 s, and the line goes with it (a coil along
  Titan's path in the Sun frame, the circle with `V` on Titan). The title shows
  "IN TITAN ORBIT, day N of 30"; playback loops at the end of the parked month. On this route
  the ship is placed on the drawn route line, so the marker sits on the line at the Earth pass
  and in the Titan orbit at any zoom.
- **Ship trail (red):** the route line itself, from the departure up to the ship, then a short
  piece to the ship; it lies on the route at any speed and zoom.

Playback runs on the wall clock: speed N means N simulated seconds per real second.
Positions are interpolated between the 10 s frames, so 1x moves smoothly. The
default is 5000x, so the about 52 h flight takes about 38 s.

| key / input | action |
| --- | --- |
| mouse | look around (the window captures the cursor) |
| scroll | zoom, 10% of the height above the surface per notch: from 1 km above Earth or the Moon (500 m from the ship) out to 10 million Mm |
| E / M / A / J / G / N / U / S | camera follows Earth / Moon / Mars / Jupiter / Saturn / Titan / Sun / ship (the title shows which, and how far). It keeps its distance, but comes close if the body could not be seen from there. On any trip U shows the whole route from above again |
| C | camera to the next body of the route: the start, every slingshot, the target, the ship |
| T / Y | Moon trip: trails relative to Earth / Sun |
| V | Mars trip: drawing frame Sun (default) / Earth / Mars (see below) |
| [ / ] | slower / faster: 1, 2, 5, 10, 20, 50 ... 100,000,000 x real time |
| R | jump to 1x real time, and back |
| X | next eclipse on the body the camera follows (Earth: of the Sun, Moon: of the Moon), played in 25 seconds. If that body has none (Mars, Titan, the Sun, the ship) it goes to Earth's next one. Eclipses with half-shade only are skipped |
| Space | pause / resume |
| H | coarse swarm paths: dim (default) / hidden / full brightness (Mars trip: full also shows every backward path, see below) |
| F | fine-tune paths (green) on / off |
| L | light delay on (default) / off (see below) |
| B | body markers on / off: a ring of fixed size marks the Sun, a planet or the Moon when it is under 3 pixels across (`s.viewMarkers`) |
| F11 | full screen on the monitor the window is on, and back (`s.viewWindow`: "maximized" by default, "fullscreen" or "window" with `s.viewWindowWidth` x `s.viewWindowHeight`) |
| 1 | search a new route from the moment on screen (title bar shows progress) |
| Esc | quit |

The title bar shows the time on screen in KST and the speed as a multiple of real time
(for example 5000x). On a Mars trip it gives the flight in days and the drawing frame.

**Drawing frame (Mars trip).** By default (`s.viewFrame = "sun"`) every line is drawn around the
Sun: each point is the object's position at that point's own time minus the Sun's position at that
time, placed at the Sun. The lines are fixed; nothing depends on the camera or the playback time,
and nothing switches by itself. Only the bodies, the ship and the markers move. Near Earth and Mars
the parking orbit, the push, the brake and the 300 km orbits appear as a stretched wave along the
planet's path, which is what they are around the Sun. Faint rings mark Earth at launch and Mars at
the brake, the two ends of the route. The backward swarm (orange) starts from Mars on many dates; by
default only the paths arriving within a day of the route's arrival are drawn, the rest lie along
Mars's path and show with H at full brightness. V switches to drawing everything around Earth or
Mars instead (the same rule with that planet in place of the Sun; swarm paths beyond three spheres
of influence fade out) and back, gliding over 1.5 s. `s.viewFrame` sets it at start.

**Markers.** The ship is a small white diamond of fixed size, on its route line. A body drawn
smaller than 3 pixels across gets a hollow ring of fixed size (B): Sun yellow, Mercury grey, Venus
pale yellow, Earth blue, Mars red, Jupiter tan, Saturn gold, Uranus cyan, Neptune deep blue, Moon
light grey. The launch ghost is dim blue and the arrival ghost dim orange.

**True scale.** Every body is drawn as a ray-cast sphere with its real mean radius
from the body file, in the same unit as the positions (Mm). Spheres have true depth,
so an orbit line hides only where it really passes behind the body, and the 185 km
parking orbit and the 100 km lunar orbit show their real clearance. Bodies and the
ship are drawn at the same instant. Everything is drawn relative to the camera
target, computed in double precision, so close up there is no jitter (32-bit
heliocentric positions would only resolve about 16 km).

**Light delay** (on by default, L toggles, `s.viewLightDelay`): the picture shows the scene as
its light reaches the camera, at the true time minus the camera's distance from its target over
the speed of light (3 s at 900 Mm, 39 min from 700 million km above the Sun). Bodies, the ship,
the route, the swarms, the trails and the markers are all drawn at that one instant, so the
185 km parking orbit, the 100 km lunar orbit and the 300 km Mars ring stay exactly around their
bodies and the ship stays on its line. An object at another distance from the camera would have
a slightly different light time, but that moves it by at most v/c, about 1/10,000 of a radian:
under a quarter of a pixel. The title clock stays the true time, and the title shows
"light delay on" or "off".

Options: `--ephemeris FILE`, `--out-dir DIR` (where routes are read and written),
`--playback-frame N`, `--focus earth|moon|ship`, `--cam-distance MM`, `--speed N`, and for unattended checks `--auto-exit S --screenshot FILE.png`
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
  `route_summary.txt`. Exit code 0 when a verified route is found. The summary has
  the timed-burn route (ignition and cutoff times of both burns, coast, gravity
  loss) next to the instant-burn solution it came from.
- `--check kepler|roundtrip|forcesplit|bodysum|mercury|planes|lambert|matcher|planetilt|arrival|finiteburn|horizons|horizons-at|all`:
  numerical checks with pass limits; reports in `out\check_*_Release.txt`. `bodysum` compares the
  AVX2 and AVX-512 body sums with the plain force model, bit for bit. `horizons` runs the
  29 bodies for 7 days and compares them with JPL Horizons. `finiteburn` searches a
  route and re-solves it with an engine 1000x and 10000x stronger. At 10000x the
  timed burns must reproduce the instant route: mid-burn angle within 0.001 deg,
  flight within 1 s, brake within 0.1 m/s. It also reports the gravity loss at the
  real engine.
- `--bench engine|swarm|match`: speed of the propagator, the two swarms and the
  matcher.

Example: a route departing 2026-01-21 (day 20).

```powershell
.\x64\Release\CudaRuntime1.exe --generate-ephemeris --start-day 20 --days 7 --out out\eph_2026_day20.bin
.\x64\Release\CudaRuntime1.exe --headless --search --ephemeris out\eph_2026_day20.bin --out-dir out\day20_2026
.\x64\Release\CudaRuntime1.exe --viewer --ephemeris out\eph_2026_day20.bin --out-dir out\day20_2026
```
