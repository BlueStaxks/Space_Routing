# Space_Sim: routes from orbit to orbit through the real solar system

CUDA + OpenGL solar-system simulator (29 bodies, 1.5 post-Newtonian forces) with a
route search: from an orbit around any planet or moon to an orbit around any other,
within the fuel your ship carries. The ship gets lighter as it burns it. Slingshots
on the way are found by the search itself. You set the trip at the top of `main.cpp` and press Ctrl+F5: see
[Any trip](#any-trip).

## Any trip

```cpp
s.mode = RunMode::SIM;                    // search, check, save, show; VIEW only shows what was saved
s.trip.from = "Moon";                     // any planet or moon
s.trip.to = "Jupiter";
s.trip.fromOrbitKm = 100;                 // lowest altitude of the start orbit, km
s.trip.toOrbitKm = 5000;                  // lowest altitude of the target orbit, km
s.trip.departureWindow = "2027-01-01,2027-12-31";
s.ship.startTons = 5000;                  // the whole ship at the start, with full tanks
s.ship.fuelPercent = 80;                  // so much of that is fuel: 4000 t, and 1000 t arrive
s.ship.ispSeconds = 900;                  // nuclear thermal engine
s.ship.thrustMN = 52.5;                   // 1.07 G at the start, more as the ship gets lighter
s.ship.maxG = 4;                          // but never more than this
```

The other lines (highest altitudes, which planets may give a slingshot, how many, the lowest pass, the longest
flight, how long to search) are explained beside them in `main.cpp`. Wrong values are listed before anything runs.

**The fastest route is the one that is there first**: the earliest arrival date of all departures in the window, not the
shortest flight. If a flight of 100 days can only leave in 110 days, one of 200 days that leaves now is there 10 days before
it, and that is the one you get. The first minute of `departureWindow` counts as now, so most trips between moons leave at
once.

**SIM** does these steps, on the CPU, and then opens the viewer:

1. **Bodies.** It loads a saved bodies file that covers the departure window, the longest flight and 75 days more, or
   simulates the 29 bodies once from the NASA data in `data/` (9 years take about a minute; no download). Files are
   kept in `out\bodies\` and used again by every later trip. The 30 days before the window, for the start orbit of a
   ship that leaves in its first minute, are worked out on the spot.
2. **Route finder** (`route_plan`, `route_timetable`). It searches every order of slingshots that the settings allow, on
   two-body arcs with instant pushes. First a timetable: every planet gets a date every few days, and between any two dates
   of two planets there are the arcs that join them, also those with one or two whole turns around the Sun on the way.
   Slingshot by slingshot it works out the least fuel that brings the ship onto each arc, so all orders are searched at all
   dates at once (Earth to Mars in 2 seconds; Mercury to Triton with up to 5 slingshots, 3992 orders, in half a minute).
   The best few hundred go to an exact optimizer that lets every date, pass and push free, far out as well, and goes down
   to the earliest arrival nearby. Then the best ones are shaken and worked out again, and so are routes that take a little
   too much but would be there sooner, until nothing better comes. Last the moons at both ends: a moon is at the right place
   only once in each of its turns, so every turn around those dates is tried. A trip around one planet takes only days:
   there the search starts from random dates instead of a timetable. All this only picks which routes are worth solving.
3. **Full physics** (`route_chain`). The best plans (`s.trip.solve`) are solved with all 29 bodies and timed burns, as arcs
   from the closest point of every body that meet at one push per leg, and then made to arrive sooner: every date, direction,
   pass and push may move until the limits stop it. The ones that arrive first, two to four, are worked out to the end first.
   The pull of all bodies can take some m/s more than a plan, so the best orders bring a second plan with 30 m/s to spare,
   for when the first just misses. Where the target is a moon, a plan that just misses is also tried some turns of the moon
   later.
4. **Check** (`route_flight`). The route is flown again as one straight flight, from the start orbit through every burn and
   slingshot into the target orbit and 10 times around it, and once more with half the time steps. The second flight is the
   more accurate one: it is the one you see. The route counts only if the fuel, every pass and the orbit are within what was
   asked for in both, if no burn begins before the one before it is over, and if both need the same pushes on the way (to
   10 mm/s). If only the fuel is over, mostly by a little, the route is solved again with that much to spare. Else the next
   plan is tried.
   If no route is left, SIM says so and why: what the closest plan takes at every burn, then what would be enough. It
   searches first with more slingshots (up to 5) and the same fuel, and names them only if a route with them passes this
   check. Then it estimates how much fuel would be enough with the slingshots you set. It never changes your settings.
5. The route is saved in `out\bodies\<bodies file>\trip_<from>_<to>_...\` (`route_summary.txt` has every burn and
   slingshot with its time). Other settings get another folder.

**The result text** (also in `route_summary.txt`) lists the flight in order of time, burn by burn. **`ENGINE ON`** is a
burn: it takes fuel and changes the ship's speed. **`ENGINE OFF`** is the time until the next burn: it takes no fuel, the ship
coasts and only gravity bends its path.

```
Earth to Venus: in orbit on 2027-05-15 05:36:01 KST, 133.858 days after leaving on 2027-01-01 09:01:00 KST
  Earth, Venus (one straight flight, 29 bodies at 1.5PN, timed burns)
  ENGINE ON is a burn: it takes fuel and changes the ship's speed. ENGINE OFF takes no fuel: the ship coasts, only gravity bends its path.
  start orbit 185 km up around Earth, 1.47 h a round
              tilted 6.6 degrees to Earth's equator, going round the way Earth turns
  ENGINE ON   burn 1 of 3: speeds up and leaves Earth
              2027-01-01 09:01:00 KST, lasts 409.90 s at 1.07 to 2.09 G, changes the speed by 5902.36 m/s
              from 185 km above 0.3 S 86.1 E, flying east (compass 97), to 611 km above 4.1 S 120.4 E
              direction: straight ahead along the flight all the time, speed around Earth 7.80 to 13.39 km/s
              fuel: 2438.3 t burned, 1561.7 t left; the ship weighs 5000.0 t before and 2561.7 t after
              leaves Earth at 8.07 km/s. Along Earth's path around the Sun that is 5.10 back, 6.07 toward the Sun, 1.48 to the north
  ENGINE OFF  for 92.2 days: flies on, far from every planet
  ENGINE ON   burn 2 of 3: slows down, far from every planet, 0.52 AU from the Sun
              2027-04-03 15:07:37 KST, lasts 44.17 s at 2.09 to 2.33 G, changes the speed by 955.05 m/s
              direction: 174.7 degrees off straight ahead: 950.9 back, 33.8 toward the Sun, 82.0 to the south, in m/s
              fixed in the sky: right ascension 167.6, declination 3.4 degrees (J2000)
              fuel: 262.7 t burned, 1299.0 t left; the ship weighs 2561.7 t before and 2299.0 t after
  ENGINE OFF  for 41.6 days: flies to Venus
```

- The places are where the burn starts and ends: the height, and the latitude and longitude of the ground below the ship.
  Heights are above a ball with the body's mean radius. The giant planets are flattened, so theirs are above the radius at the
  equator (Saturn's is 2000 km more than its mean radius): a ship that passes there stays above the air.
  The compass shows which way the ship flies there: 0 is north, 90 east.
- The first line of a burn says what it is for. At a planet or moon the engine pushes straight ahead along the flight (`speeds up`)
  or straight against it (`slows down`) for the whole burn, so the direction turns with the flight. A burn at the lowest point
  there is worth the most.
- Far out a burn keeps one direction in the sky: it is given against the ship's own path (ahead or back, toward or away from
  the Sun, north or south) and as right ascension and declination. The first line then says `speeds up` or `slows down` if the
  burn is less than 45 degrees off that, else `turns the path`.
- The G force is what the crew feels: thrust divided by the ship's mass (9.81 m/s^2 is 1 G), at the begin and at the end of the
  burn. Between the burns, slingshots too, the crew is weightless.
- `fuel` is what the burn takes out of the tanks, what is left in them, and the weight of the whole ship.
- `leaves` and `comes to` are the speed far away from the body, split up along that body's own path. North is the north side
  of the planets' plane.
- A slingshot with the engine off stands under `ENGINE OFF`. If a burn happens in it, its closest point stands under that burn.
- `fuel used` adds up all burns, in tons and in m/s, in the same order.

**The ship and its fuel.** The fuel on board (`s.ship.fuelPercent` of `s.ship.startTons`) is one limit for everything the engine
does: the push out of the start orbit, all pushes on the way and the brake. The search shares it out for the earliest arrival:
much at a slingshot, or nothing on the way and all of it at the two ends. With the exhaust at a steady speed of
Isp x 9.80665 m/s, a ship that burns all its fuel changes its speed by

    exhaust speed x ln(mass with full tanks / mass with empty tanks)

in all, however the burns are split. For Isp 900 s and 80% fuel that is 8.83 km/s x ln(5) = 14.2 km/s; SIM prints it in its first
line. Every km/s more costs more fuel than the one before:

| `fuelPercent` | 50 | 60 | 70 | 75 | 80 | 85 | 90 | 95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| km/s in all, Isp 900 | 6.1 | 8.1 | 10.6 | 12.2 | 14.2 | 16.7 | 20.3 | 26.4 |
| km/s in all, Isp 450 | 3.1 | 4.0 | 5.3 | 6.1 | 7.1 | 8.4 | 10.2 | 13.2 |

The first tons of fuel have to move the rest of it, so the first km/s takes 536 t and the last one 120 t on a ship of 5000 t. The
thrust stays the same, so the ship speeds up faster as it gets lighter: 1.07 G with full tanks and 5.35 G with empty ones,
if `s.ship.maxG` did not hold it at 4. There the engine is throttled: it then uses less fuel a second and burns a little longer for the same speed.
What counts for the route is only thrust / mass, so a ship of half the weight with half the thrust flies the same way. The ship has one
stage: it drops no empty tanks.

**Orbits.** With a highest altitude of 0 the orbit is round if the fuel is enough for that. Around a giant planet it often
is not: a round orbit 5000 km above Jupiter takes a brake of 17.7 km/s. Then the orbit keeps its low point and is stretched
as far as needed, the target orbit first, then the start orbit, and SIM says to what. If the best plan still lacks a little,
it stretches them further and searches again. A rounder orbit takes fuel that the flight could use: a highest altitude that
you set yourself can bring the ship there earlier. But the target orbit has to last: the pull of the Sun, or of a moon's planet,
moves the low point of a stretched orbit up and down, and that may be at most half of the way to the ground (around the
Moon, 100 km up, that allows 100 x 4612 km). A highest altitude that you set yourself is taken as it is.

**Slingshots.** `"auto"` uses the planets that lie on the way: those inside the asteroid belt for every trip that touches
them, the outer ones between the two ends, and a moon's own planet for the trip from or to that moon. Mercury is used only
if the trip starts or ends there. `s.trip.minSlingshots = 1` asks for a route with a slingshot even where a direct one is
there first. A push at a slingshot (at its closest point) counts as a push on the way.

Four tricks save the most time, and the route finder looks for all of them. A **push at the closest point** of a slingshot
is worth several times one far out, because the ship is fast there; it works for braking as well (Titan to the Moon brakes
at Earth, Earth to Oberon at Uranus). A **loop** of one or more years back to the same planet, with a small push at its far
end, comes back much faster than it left, so the slingshot there gives more. And a trip from a moon can **fall to its own
planet first** and push there; one to a moon can brake at its planet first.

The fourth one is a **wide loop** at the planet of a moon. The brake low above the planet then only just catches the ship, into
a loop of some weeks that goes out far past the moon. Far out, where the ship is slow, a small push turns the loop into the
plane of the moon's orbit and lifts its low end up to that orbit, and there the ship meets the moon slowly. (A trip from a
moon does the same backward.) At most moons of Saturn, Uranus and Neptune, and at the outer ones of Jupiter, that takes 1 to 3
km/s less (at Io and Europa some hundred m/s), and the ship uses them to be faster on the way: Earth to Titan is there 73 days
earlier with it, Ganymede to Titan 329 days. It pays most at Uranus, which lies on its side: a ship that comes in steeply above
or below the orbits of its moons can still reach one of them, and Earth to Oberon is there three and a half years earlier. The
result says "Uranus (wide loop)" then.

With very little fuel the best route often uses the pull of a moon near the target as well. If it would hit that moon, it is
led past it at the lowest height allowed, and the moon is then listed as one more slingshot, on top of `maxSlingshots`.

The solver moves a route bit by bit, and there may be a better one that it cannot reach that way. So on trips of more than 50
days the route that is there first gets some bigger changes once it has passed its check, and with it up to three others that
are there hardly later. A change is kept if the ship then arrives earlier and the check passes again:

- The **push at the start or the brake at the target in two or three**, with a round of some hours between them: a long burn
  gives a part of its push far from the low point, where it is worth less, and short ones do not. Between them the ship comes
  back as low as its start orbit, even if `lowestPassKm` is higher. The result says "Earth (two burns)" then, and "goes once
  around Earth" between them; it does not count as a slingshot. A straight flight from Earth to Saturn is there 17 days
  earlier with it.
- A **slow loop past the Moon**, or past another big moon of the start planet. Many good routes leave Earth with hardly more
  speed than it takes to get away, and come back some months later for the main push, low above Earth, where it is worth the
  most. With a slingshot at the Moon on the way out they can leave with less than it takes to get away, and the pull of the
  Sun and the Moon brings the ship back all the same. That saves up to 80 m/s: Earth to Saturn is there 14 days earlier. Where
  such a loop leads changes by thousands of km with every cm/s, so the program finds it by flying backward from the main push.
- A **slingshot at a big moon of the target planet just before the brake**, as Galileo did at Io before it braked at Jupiter.
  Earth to Jupiter is there 4 days earlier with it.
- Leaving or arriving **some turns of a moon** earlier or later, if the start or the target is a moon, or if one is passed
  before the brake. Moon to Io is there 9 days earlier with it. Where both ends hang on a moon, also both at once: another
  start may save just the fuel that one turn less at the arrival takes.

These slingshots at moons come on top of `maxSlingshots`, and only with `slingshots = "auto"`.

**Trips at one planet.** Between two moons of a planet (Callisto to Io), or from a planet to its own moon and back (Earth to
the Moon), the ship flies around that planet instead of the Sun. Everything else is the same: slingshots are then at the
planet's moons (`"auto"`: the big ones; a list may name any), flights take days, the longest flight is worked out from the
moons' months, and the viewer draws every line around the planet. An orbit around the planet itself has to stay inside the
orbit of the moon at the other end.

**What it is not (yet).** The route it keeps is the one that arrives first of all it found, not a proven best. The model has
no air, a ship of one stage whose engine starts and stops in an instant, no fuel lost on the way (hydrogen boils off over
months), and the flattening of six planets is only the first term of it.

**Tested trips.** All with departures in 2027 and the ship above (5000 t, Isp 900 s, 52.5 MN, at most 4 G) with another
`fuelPercent` where the table says so, and all passed the check. Every route used all of its fuel. Trips that only just have
enough fuel may be found with one amount and not with a slightly larger one.

| trip | `fuelPercent` | slingshots found | orbit stretched to, km | leaves | arrives | flight |
| --- | --- | --- | --- | --- | --- | --- |
| Callisto 100 km to Io 500 km, as shipped | 80 | none, direct | round | 2027-01-01 | 2027-01-03 | 2.02 days |
| the same, at most 2 slingshots | 45 | Ganymede, Europa | round | 2027-01-01 | 2027-01-13 | 12.05 days |
| the same, no slingshots | 46 | none, direct | Callisto 100 x 17645; Io 500 x 2404 | 2027-01-01 | 2027-01-05 | 4.18 days |
| Moon 100 km to Jupiter 5000 km | 80 | Earth, Io | Jupiter 5000 x 252288 | 2027-01-26 | 2029-02-08 | 744.4 days |
| the same | 64 | Earth, Europa | Jupiter 5000 x 1833021 | 2027-01-26 | 2029-02-26 | 761.9 days |
| the same | 29 | Earth, Mars, Earth, Io | Jupiter 5000 x 2163475; Moon 100 x 9766 | 2027-02-04 | 2032-05-30 | 1942.6 days |
| Moon 100 km to Io 100 km | 80 | Earth, Jupiter (wide loop) | round | 2027-01-26 | 2029-03-27 | 790.8 days |
| Earth 100 km to the Moon 500 km | 80 | none, direct | round | 2027-01-01 | 2027-01-01 | 0.49 days |
| Earth 185 km to the Moon 100 km | 39 | none, direct | round | 2027-01-01 | 2027-01-03 | 2.24 days |
| Moon 100 km to Earth 300 km | 80 | none, direct | round | 2027-01-01 | 2027-01-01 | 0.49 days |
| Earth 185 km to Mercury 300 km | 80 | none, direct (three burns) | round | 2027-04-25 | 2028-01-05 | 254.8 days |
| Earth 185 km to Venus 300 km | 80 | none, direct | round | 2027-01-01 | 2027-05-15 | 133.9 days |
| Earth 185 km to Mars 300 km | 80 | none, direct (two burns) | round | 2027-01-01 | 2027-04-25 | 113.9 days |
| Mars 300 km to Earth 300 km | 80 | none, direct | round | 2027-01-01 | 2027-05-03 | 122.6 days |
| Earth 185 km to Jupiter 5000 km | 80 | Moon, Earth, Io (three burns) | Jupiter 5000 x 235667 | 2027-09-15 | 2029-06-16 | 640.1 days |
| Earth 185 km to Saturn 5000 km | 80 | Moon, Earth (three burns) | Saturn 5000 x 121511 | 2027-04-19 | 2030-08-20 | 1219.1 days |
| Earth 185 km to Titan 1000 km | 80 | Moon, Earth, Saturn (wide loop) (three burns) | round | 2027-04-19 | 2030-01-23 | 1010.1 days |
| Earth 500 km to Oberon 500 km, up to 5 slingshots | 80 | Moon, Earth, Saturn, Uranus (wide loop) (three burns) | round | 2027-04-19 | 2034-04-16 | 2554.0 days |
| Earth 500 km to Umbriel 500 km, up to 5 slingshots | 80 | Moon, Earth, Saturn, Uranus (wide loop) (three burns) | round | 2027-03-22 | 2034-09-14 | 2733.3 days |
| Mercury 100 km to Triton 500 km, up to 5 slingshots | 80 | Venus, Venus, Earth, Earth, Neptune (wide loop) (two burns) | round | 2027-07-19 | 2039-05-30 | 4333.0 days |
| Triton 200 km to Mars 300 km | 80 | Neptune (wide loop), Jupiter, Earth | round | 2027-01-09 | 2037-08-16 | 3871.4 days |
| Saturn 5000 km to Earth 300 km | 80 | none, direct | Saturn 5000 x 174316 | 2027-01-01 | 2030-02-20 | 1145.8 days |
| Io 100 km to Earth 300 km | 80 | none, direct | Earth 300 x 4494 | 2027-01-02 | 2029-07-04 | 914.1 days |
| Ganymede 100 km to Titan 1000 km | 80 | Jupiter (wide loop), Saturn (wide loop) | round | 2027-01-05 | 2030-05-30 | 1240.6 days |
| Callisto 100 km to Rhea 100 km | 80 | Jupiter (wide loop), Saturn (wide loop) | round | 2027-01-08 | 2030-06-30 | 1269.0 days |
| Titan 1000 km to the Moon 100 km | 80 | Saturn (wide loop), Earth | round | 2027-01-23 | 2030-02-05 | 1108.8 days |
| Miranda 30 km to the Moon 100 km | 80 | Uranus (wide loop), Earth | round | 2027-01-06 | 2033-04-29 | 2304.9 days |
| Io 100 km to Europa 100 km | 45 | none, direct | round | 2027-01-01 | 2027-01-02 | 1.36 days |
| Io 100 km to Jupiter 5000 km | 80 | none, direct | Jupiter 5000 x 62651 | 2027-01-01 | 2027-01-01 | 0.33 days |
| Jupiter 5000 km to Io 200 km | 85 | none, direct | Jupiter 5000 x 44034 | 2027-01-01 | 2027-01-01 | 0.30 days |
| Titan 1000 km to Rhea 100 km | 80 | none, direct | round | 2027-01-01 | 2027-01-03 | 1.84 days |
| Titania 100 km to Miranda 20 km | 80 | none, direct | round | 2027-01-01 | 2027-01-02 | 0.76 days |
| Neptune 5000 km to Triton 200 km | 80 | none, direct | round | 2027-01-01 | 2027-01-01 | 0.42 days |

To try trips without editing `main.cpp`, every `s.trip` line also works on the command line with `--trip`, every `s.ship` line with `--ship`:

```powershell
.\x64\Release\CudaRuntime1.exe --run-settings --mode sim --trip from=Mars --trip to=Earth --trip fromOrbitKm=300 --trip toOrbitKm=300 --ship fuelPercent=85
```

## Where the code is

| files | what |
| --- | --- |
| `main.cpp`, `settings.h` | the SETTINGS block |
| `sim.cpp` | SIM and VIEW: the bodies file, the search, the saved folders, the viewer |
| `route_trip.*`, `route_plan.*`, `route_timetable.*`, `route_chain.*`, `route_moons.cpp`, `route_flight.*`, `route_run.*` | the search: its settings, the route finder and its timetable, the full-physics solver, its slingshots at the moons of both ends, the straight check flight, and the run from one to the other |
| `route_base.*`, `long_flight.*`, `dop853.h`, `solve.h`, `two_body.h` | what these share: flights and timed burns, 8th-order flights with long steps, the linear solver, two-body arcs |
| `bodies_cpu.*` | the bodies files simulated on the CPU |
| `force_model.cuh`, `full_ephem.cuh` | the pull on the ship, and where the bodies are at a time |
| `ship_engine.h`, `body_sum.*`, `flight.*`, `parallel.*` | the engine and the ship's mass, the same pull on the CPU with AVX2 / AVX-512, a flight in it, and work on all cores |
| `nbody.cu`, `ephemeris.*`, `solar_system_data.*` | the 29-body physics on the GPU, the bodies files, the start data |
| `app.cpp`, `renderer.*`, `viewer_route.*`, `viewer_clock.*`, `route_files.*` | the viewer, and the route files it reads |
| `surface_maps.*`, `body_rotation.*` | the bodies' surface maps, and how each body is turned at a given time |
| `headless.*`, `checks.*` | the command line and the numerical checks |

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

## Bodies files

A bodies file (ephemeris) holds where the 29 bodies are, one frame every 600 s: a header, then body-major `double3` in Mm.
Beside it, `<file>.bodies.txt` has the masses, the spins and the date of frame 0. SIM makes them itself on the CPU, with
the flattened planets, in `out\bodies\<first day>_<days>d_600s_flat\` (about 100 KB per day: 9 years are 330 MB).
A saved file that covers the trip's span is used again (not the older ones in folders that end in `_j2`: they have Saturn's
flattening alone). `s.rebuildBodies = true;` makes a new one, in a new folder with the
time added if there is one already; a recorded file is never overwritten. Delete old folders by hand to free disk.

The header starts with `EPH1`, then the frame step and a key of what the bodies depend on (TDB date of frame 0, integration
step, physics options, a hash of the starting states, masses and spins, and the build time).

The same can be made on the GPU, for any span and frame step:

```powershell
.\x64\Release\CudaRuntime1.exe --generate-ephemeris --start-day 0 --days 7 --out ephemeris.bin
```

`--start-day D` runs the physics from the body data's epoch to day D first (about 0.7 s per simulated day). The integration
step is 10 s; `--frame-step S` stores one frame every S seconds. `--flattening` adds that of the planets, `--bodies FILE` picks
other body data. A long build prints a progress line about once a minute and writes it to `<file>.progress.txt`. It never
overwrites an existing file outside `out\`.

**Flattened planets.** A planet that turns fast bulges at its equator, and that changes its pull: at a low pass over Jupiter's
or Saturn's equator it is 2% stronger, over the poles 4% weaker than that of a ball. The program has the J2 term of six planets,
about their spin axes, for the ship and for all bodies, with the equal and opposite pull on the planet:

| | J2 x 10^6 | at R, km | source |
| --- | --- | --- | --- |
| Earth | 1082.6262 | 6378.1363 | EGM2008 |
| Mars | 1956.6086 | 3396.0 | MRO110B2 |
| Jupiter | 14696.5735 | 71492 | Juno, Durante et al. 2020 |
| Saturn | 16290.573 | 60330 | Cassini Grand Finale, Iess et al. 2019 |
| Uranus | 3510.561 | 25559 | French et al. 2024 |
| Neptune | 3409.138 | 25225 | Brozovic et al. 2020 |

It is an approximation: no J4 or higher, and the other bodies are balls. Against JPL Horizons after 7 days, around their planets
(before: with Saturn's flattening alone): Io 22 km off (13,432), Europa 3 km (4,187), Ganymede and Callisto under 1 km (1,328 and
278), Miranda 1 km (1,649), Triton 2 km (93), Phobos 60 km (962), Deimos 1 km (102), the Moon 0.04 km (0.20). Mimas is the worst with
349 km. For Saturn alone it brought Titan's position over 7 years from 2027-06-30 from 150,446 km off to 431 km off
(`tools/compare_ephemeris.py`, with states from `tools/fetch_horizons_at.py`).

The old J2000 file (hand-typed starting data) is kept as `ephemeris_j2000_legacy.bin`; a file without a `.bodies.txt` beside
it is read with those old tables. On it the surface maps face the wrong way, as its axes are mirrored and its moons do not
start where they really were.

## Change and run (Visual Studio)

Open the solution, edit the SETTINGS block at the top of `main.cpp` and press Ctrl+F5. No command line is needed. The trip's
and the ship's own lines are in [Any trip](#any-trip), the others are:

```cpp
s.mode = RunMode::SIM;                    // SIM: search, check, save, then show. VIEW: show what was saved for these settings
s.rebuildBodies = false;                  // true: simulate the bodies again even if a saved file covers the span
s.viewSpeed = 0;                          // multiple of real time; 0: the whole flight in about a minute
s.viewParkedDays = 30;                    // days flown on in the target orbit after arrival (0 to 60; saved by SIM)
s.viewOtherRoutes = "dim";                // the other routes that were worked out: "dim", "hidden" or "full"
s.viewLightDelay = true;
s.viewCamera = "auto";                    // "auto" (the whole route from above), "ship" or a body's name
s.viewCameraDistanceMm = 900;             // camera distance from it (not used by "auto")
s.viewFrame = "sun";                      // the body every line is drawn around
s.viewMouseSensitivity = 0.0017;          // camera turn per pixel of mouse movement, radians
```

Bad values are listed, one line each, before anything runs. Different settings never overwrite each other's route: each trip
has its own folder, with `settings.txt` listing every value. **VIEW** opens the saved route for exactly these settings; if
there is none, it says so.

## Viewer

It opens after every SIM, and with VIEW. It plays the saved route over the bodies file.

- **Route:** the thick bright red-orange line.
- **Engine burns:** magenta. While the camera sees the ship in a burn, the title bar shows
  `ENGINE ON: first burn`, `burn at Saturn` (or another body), `burn far out` or `last burn` and the seconds left. Between the
  burns it shows `ENGINE OFF`.
- **Other routes:** dim cyan. These are the other plans that were solved in full physics and not chosen.
- **Rings:** yellow at a burn between the first and the last one, cyan at a slingshot, and faint ghosts of the start body at the
  first burn (dim blue) and of the target at the last one (dim orange).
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
- **After arrival** the ship stays in the target orbit for `s.viewParkedDays` (30): SIM flies it on in the same model as the
  check, and the line goes with it. The title shows "IN JUPITER ORBIT, day N of 30"; playback starts again after that.
- **Ship trail (red):** the route line itself, from the departure up to the ship, then a short
  piece to the ship; it lies on the route at any speed and zoom.

Playback runs on the wall clock: speed N means N simulated seconds per real second.
Positions are interpolated between the stored frames, so 1x moves smoothly. By default
the whole flight takes about a minute.

| key / input | action |
| --- | --- |
| mouse | look around (the window captures the cursor) |
| scroll | zoom, 10% of the height above the surface per notch: from 1 km above Earth or the Moon (500 m from the ship) out to 10 million Mm |
| E / M / A / J / G / N / U / S | camera follows Earth / Moon / Mars / Jupiter / Saturn / Titan / Sun / ship (the title shows which, and how far). It keeps its distance, but comes close if the body could not be seen from there. U shows the whole route from above again |
| C | camera to the next body of the route: the start, every slingshot, the target, the ship |
| V | the body everything is drawn around: the Sun (default; at one planet: that planet), the start, the target and their planets (see below) |
| [ / ] | slower / faster: 1, 2, 5, 10, 20, 50 ... 100,000,000 x real time |
| R | jump to 1x real time, and back |
| X | next eclipse on the body the camera follows (Earth: of the Sun, Moon: of the Moon), played in 25 seconds. If that body has none (Mars, Titan, the Sun, the ship) it goes to Earth's next one. Eclipses with half-shade only are skipped |
| Space | pause / resume |
| H | the other routes: dim (default) / hidden / full brightness |
| L | light delay on (default) / off (see below) |
| B | body markers on / off: a ring of fixed size marks the Sun, a planet or the Moon when it is under 3 pixels across (`s.viewMarkers`) |
| F11 | full screen on the monitor the window is on, and back (`s.viewWindow`: "maximized" by default, "fullscreen" or "window" with `s.viewWindowWidth` x `s.viewWindowHeight`) |
| Esc | quit |

The title bar shows the trip, when it leaves and arrives, its burns and slingshots, the time at the camera in KST, the clock
of the camera's target, the speed as a multiple of real time, how late the ship is seen and the body everything is drawn around.

**Drawing frame.** By default (`s.viewFrame = "sun"`) every line of a trip between planets is drawn around the Sun, and every
line of a trip at one planet around that planet: each point is the ship's position at that point's own time minus the body's
position at that time, placed at the body. The lines are fixed; nothing depends on the camera or the playback time, and
nothing switches by itself. Only the bodies, the ship and the markers move. Around the Sun, the orbits at both ends appear as
a stretched wave along the path of the planet or moon, which is what they are there. V draws everything around the next body
instead (the same rule with that body in place of the Sun), gliding over 1.5 s. `s.viewFrame` sets it at start.

**Markers.** The ship is a small white diamond of fixed size, on its route line. A body drawn
smaller than 3 pixels across gets a hollow ring of fixed size (B): Sun yellow, Mercury grey, Venus
pale yellow, Earth blue, Mars red, Jupiter tan, Saturn gold, Uranus cyan, Neptune deep blue, Moon
light grey. The moons that the trip starts from or goes to get one too.

**True scale.** Every body is drawn as a ray-cast sphere with its real mean radius
from the body file, in the same unit as the positions (Mm). Spheres have true depth,
so an orbit line hides only where it really passes behind the body, and a low orbit
shows its real clearance. Everything is drawn relative to the camera
target, computed in double precision, so close up there is no jitter (32-bit
heliocentric positions would only resolve about 16 km).

**The camera's target is the viewer's reference frame.** The camera stands still next to its target. Moving it around the
target or zooming is a jump to another place at rest there, not a speed.

- **Light delay** (on by default, L toggles, `s.viewLightDelay`): every object is seen where it was when the light that reaches
  the camera now left it. With the camera at Earth, the ship's brake at Mars is seen 8.5 minutes after it happened (trip of
  April 2027); with the camera at the ship it is seen at once, and Earth is the late one. The burn and orbit messages in the
  title follow what is seen, and the title shows how late the ship is. Off: everything as it is now.
- **The target's clock:** next to KST the title shows how far the clock of the camera's target is ahead of (+) or behind (-) the
  clocks on Earth, both set to the same time at the departure. A clock runs slower the faster it moves and the deeper it is
  in the pull of the bodies, by (v^2 / 2 + sum of GM / r) / c^2. A body's clock stands on its ground, the ship's is on board:
  +0.035 s after 114 days to Mars, +4.2 s after 13 years to Triton. The Moon's gains 56 microseconds a day on
  average, Mars's 488 (340 to 610).
- **The lines stay fixed** to the body they are drawn around, whatever the target is. An object is drawn at the place it had
  from that body when its light left, so bodies and the ship are always on their lines. Left out: the target's own speed v
  turns the directions that light comes from by at most v / c, about a third of a pixel.

Any saved route also opens with `--viewer --ephemeris FILE --out-dir DIR` (its bodies file and its folder). More options:
`--playback-frame N`, `--focus BODY|ship`, `--frame BODY|target`, `--cam-distance MM`, `--speed N`, and for unattended checks
`--auto-exit S --screenshot FILE.png` (renders off screen, no window, mouse left alone).

## Checks

```powershell
.\x64\Release\CudaRuntime1.exe --headless --check mercury
.\x64\Release\CudaRuntime1.exe --headless --check bodysum --ephemeris FILE
.\x64\Release\CudaRuntime1.exe --headless --check horizons
```

Each has a pass limit (exit code 0 on pass) and writes a report to `out\check_*_Release.txt`:

- `mercury`: the advance of Mercury's perihelion from the 1.5PN pull (43 arcseconds a century).
- `bodysum`: the AVX2 and AVX-512 body sums against the plain force model, bit for bit.
- `horizons`: the 29 bodies, flattened planets included, run for 7 days on the GPU against JPL Horizons.
- `horizons-at`: a bodies file against Horizons states at a later date (`--horizons`, a file of `tools/fetch_horizons_at.py`).
- `all`: the first three.

Every SIM also checks its own route, see [Any trip](#any-trip).
