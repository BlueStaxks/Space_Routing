"""Build a body data file (initial states, masses, radii, spins) from NASA/JPL sources.

Sources (fetched, not typed in):
  states   JPL Horizons API, DE441 + JPL satellite ephemerides, barycentric (SSB),
           ecliptic of J2000 (ICRF), TDB.        https://ssd.jpl.nasa.gov/api/horizons.api
  GM       NAIF gm_de440.tpc (DE440 and JPL satellite solutions)
                                                 https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/
  radii,   NAIF pck00011.tpc (IAU WGCCRE 2015 report: Archinal et al. 2018):
  poles,   pole right ascension/declination incl. precession and nutation terms at the epoch,
  rotation prime-meridian rate W1 (sign = sense of rotation about the IAU north pole)
  C/MR^2   NASA NSSDCA planetary fact sheets (Sun, planets, Moon), "Moment of inertia (I/MR^2)";
           not listed for Neptune; no fact sheet for the other moons -> "from old data" (0.4).
Every spin component is labelled per body: pole, rotation rate and C/MR^2, each with its source
(URL, retrieval date) or "from old data".

Output (simulation units: Mm, Mm/s, 1e24 kg; OpenGL axes GL = (x_ecl, z_ecl, -y_ecl), a proper
rotation, so ecliptic north is +Y and orbits are counter-clockwise seen from +Y):
  # comment lines, then 29 lines:
  index name mass radius spinX spinY spinZ posX posY posZ velX velY velZ
mass = GM / G with the simulator's G (6.674e-5 in these units), so mass*G reproduces GM exactly.

A second file holds the Horizons states 7 days after the epoch (same axes and units) for
`--check horizons`.

usage: python tools/fetch_nasa_bodies.py --jd 2461041.5 --out data/bodies_2026-01-01.txt
                                         --check-out data/horizons_2026-01-08.txt [--cache DIR]
"""
import argparse, datetime, math, os, re, sys, time, urllib.parse, urllib.request

BODIES = [  # simulator index order (globals / solar_system_data.cpp)
    (10, "Sun"), (199, "Mercury"), (299, "Venus"), (399, "Earth"), (499, "Mars"), (599, "Jupiter"),
    (699, "Saturn"), (799, "Uranus"), (899, "Neptune"), (301, "Moon"), (401, "Phobos"), (402, "Deimos"),
    (501, "Io"), (502, "Europa"), (503, "Ganymede"), (504, "Callisto"), (606, "Titan"), (605, "Rhea"),
    (608, "Iapetus"), (604, "Dione"), (603, "Tethys"), (602, "Enceladus"), (601, "Mimas"), (703, "Titania"),
    (704, "Oberon"), (702, "Umbriel"), (701, "Ariel"), (705, "Miranda"), (801, "Triton")]

# NASA fact sheet per body (C/MR^2 parsed from the page). Neptune's sheet lists none.
FACT = {10: "sun", 199: "mercury", 299: "venus", 399: "earth", 301: "moon", 499: "mars",
        599: "jupiter", 699: "saturn", 799: "uranus", 899: "neptune"}
# Where a spin component has no NASA/JPL/IAU value it comes from the simulator's old table
# (Henry's rule): factor 0.4 (uniform sphere), old rotation period, axis along ecliptic north.
OLD_MOI = 0.4

G_SIM = 6.674e-5
EPS = math.radians(84381.448 / 3600.0)  # obliquity of the J2000 ecliptic (as Horizons uses)


RETRIEVED = {}


def get(url, cache, name):
    path = os.path.join(cache, name) if cache else None
    if path and os.path.exists(path):
        RETRIEVED[name] = datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d")
        return open(path, encoding="latin-1").read()
    req = urllib.request.Request(url, headers={"User-Agent": "space-sim-data-fetch"})
    text = urllib.request.urlopen(req, timeout=60).read().decode("latin-1")
    RETRIEVED[name] = datetime.date.today().isoformat()
    if path:
        open(path, "w", encoding="latin-1").write(text)
    time.sleep(0.3)
    return text


def horizons(body, jd, cache, timeType="TDB"):
    """State at JD (TDB, or UT when timeType is 'UT'). Returns state, ephemeris source, JD TDB of the state."""
    p = {"format": "text", "COMMAND": f"'{body}'", "OBJ_DATA": "'YES'", "MAKE_EPHEM": "'YES'",
         "EPHEM_TYPE": "'VECTORS'", "CENTER": "'500@0'", "REF_PLANE": "'ECLIPTIC'", "REF_SYSTEM": "'ICRF'",
         "TLIST": f"'{jd}'", "TIME_TYPE": f"'{timeType}'", "OUT_UNITS": "'KM-S'", "VEC_TABLE": "'2'", "VEC_CORR": "'NONE'", "CSV_FORMAT": "'YES'"}
    t = get("https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(p), cache, f"h{body}_{jd}{'' if timeType == 'TDB' else timeType}.txt")
    m = re.search(r"\$\$SOE\s*(.*?)\s*\$\$EOE", t, re.S)
    if not m:
        sys.exit(f"Horizons returned no state for {body}:\n{t[:2000]}")
    if "Solar System Barycenter" not in t or "Ecliptic of J2000" not in t:
        sys.exit(f"Horizons reply for {body} is not barycentric / ecliptic J2000")
    f = [x.strip() for x in m.group(1).split(",")]
    state = [float(x) for x in f[2:8]]
    src = re.search(r"Target body name:.*\{source: ([^}]+)\}", t)
    return state, (src.group(1) if src else "?"), float(f[0])


def factMoi(body, cache):
    if body not in FACT: return None
    t = get(f"https://nssdc.gsfc.nasa.gov/planetary/factsheet/{FACT[body]}fact.html", cache, f"fact_{FACT[body]}.html")
    t = re.sub(r"<[^>]+>", " ", t)
    m = re.search(r"inertia\s*\(I/MR\s*2\s*\)\s*([0-9.]+)", t, re.I)
    return float(m.group(1)) if m else None


def kernel(text):
    """Assignments inside \\begindata blocks of a NAIF text kernel."""
    data, on = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("\\begindata"): on = True; continue
        if s.startswith("\\begintext"): on = False; continue
        if on: data.append(line)
    out = {}
    for name, body in re.findall(r"([A-Z0-9_]+)\s*=\s*\(([^)]*)\)", "\n".join(data)):
        vals = []
        for tok in body.replace(",", " ").split():
            tok = tok.replace("D", "E").replace("d", "e").strip("'")
            try: vals.append(float(tok))
            except ValueError: pass
        out[name] = vals
    for name, val in re.findall(r"([A-Z0-9_]+)\s*=\s*([-+0-9.EeDd]+)\s*$", "\n".join(data), re.M):
        out.setdefault(name, [float(val.replace("D", "E"))])
    return out


def pole(k, body, jd):
    d = jd - 2451545.0
    T = d / 36525.0
    ra, dec = k[f"BODY{body}_POLE_RA"], k[f"BODY{body}_POLE_DEC"]
    a = ra[0] + ra[1] * T + (ra[2] * T * T if len(ra) > 2 else 0)
    de = dec[0] + dec[1] * T + (dec[2] * T * T if len(dec) > 2 else 0)
    bary = body // 100 if body >= 100 else body
    ang = k.get(f"BODY{bary}_NUT_PREC_ANGLES")
    na, nd = k.get(f"BODY{body}_NUT_PREC_RA"), k.get(f"BODY{body}_NUT_PREC_DEC")
    if ang and (na or nd):
        n = int(k.get(f"BODY{bary}_MAX_PHASE_DEGREE", [1])[0]) + 1   # numbers per angle (Mars: 3)
        th = [math.radians(sum(c * T ** p for p, c in enumerate(ang[n * i:n * i + n]))) for i in range(len(ang) // n)]
        if na: a += sum(c * math.sin(th[i]) for i, c in enumerate(na) if i < len(th))
        if nd: de += sum(c * math.cos(th[i]) for i, c in enumerate(nd) if i < len(th))
    a, de = math.radians(a), math.radians(de)
    x, y, z = math.cos(de) * math.cos(a), math.cos(de) * math.sin(a), math.sin(de)  # ICRF equatorial
    return (x, math.cos(EPS) * y + math.sin(EPS) * z, -math.sin(EPS) * y + math.cos(EPS) * z)  # ecliptic


def gl(v):  # ecliptic J2000 -> OpenGL axes (proper rotation)
    return (v[0], v[2], -v[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jd", type=float, default=2461041.5, help="epoch, JD TDB (default 2026-01-01 00:00 TDB)")
    ap.add_argument("--utc", default=None, help='epoch in UTC instead, "YYYY-MM-DD HH:MM[:SS]" (Horizons converts to TDB)')
    ap.add_argument("--out", default="data/bodies_2026-01-01.txt")
    ap.add_argument("--check-out", default="data/horizons_2026-01-08.txt", help="Horizons states at epoch + 7 days")
    ap.add_argument("--cache", default=None, help="folder to keep the downloaded files")
    a = ap.parse_args()
    if a.cache: os.makedirs(a.cache, exist_ok=True)
    pck = kernel(get("https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc", a.cache, "pck00011.tpc"))
    gmk = kernel(get("https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc", a.cache, "gm_de440.tpc"))
    rows, notes, check, spinNotes = [], [], [], []
    utcText, tdbMinusUtc, offsetCheck = None, None, ""
    if a.utc:
        # TDB = UTC + (TAI-UTC = 37 s since 2017) + 32.184 s (TDB-TT periodic terms < 2 ms).
        u = datetime.datetime.fromisoformat(a.utc.strip().replace(" ", "T"))
        jdUt = (u - datetime.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0 + 2451545.0
        tdbMinusUtc = 37 + 32.184
        a.jd = jdUt + tdbMinusUtc / 86400.0
        utcText = u.strftime("%Y-%m-%d %H:%M:%S")
        # Cross-check with Horizons' own UT -> TDB conversion: Earth requested at the UT instant.
        eUt, _, _ = horizons(399, jdUt, a.cache, "UT")
        eTdb, _, _ = horizons(399, a.jd, a.cache)
        d = [x - y for x, y in zip(eUt[:3], eTdb[:3])]
        v = eTdb[3:]
        resid = sum(x * y for x, y in zip(d, v)) / sum(x * x for x in v)   # s
        offsetCheck = f"Horizons UT->TDB agrees within {resid * 1e3:+.2f} ms"
        if abs(resid) > 0.01: sys.exit(f"TDB-UTC offset check failed: {resid:.4f} s")
    for i, (body, name) in enumerate(BODIES):
        state, src, _ = horizons(body, a.jd, a.cache)
        later, _, _ = horizons(body, a.jd + 7, a.cache)
        check.append((i, name, gl(tuple(x * 1e-3 for x in later[:3])), gl(tuple(x * 1e-3 for x in later[3:]))))
        gm = gmk[f"BODY{body}_GM"][0]                     # km^3/s^2
        radii = pck[f"BODY{body}_RADII"]
        R = (radii[0] * radii[1] * radii[2]) ** (1 / 3)    # volumetric mean, km
        w1 = pck[f"BODY{body}_PM"][1]                     # deg/day
        omega = math.radians(w1) / 86400.0                # rad/s, signed
        moi = factMoi(body, a.cache)
        if moi is not None:
            C = moi
            csrc = (f"https://nssdc.gsfc.nasa.gov/planetary/factsheet/{FACT[body]}fact.html "
                    f"retrieved {RETRIEVED[f'fact_{FACT[body]}.html']}")
        else:
            C, csrc = OLD_MOI, "from old data (uniform sphere 0.4)"
        pcksrc = f"IAU 2015 via https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc retrieved {RETRIEVED['pck00011.tpc']}"
        spinNotes.append(f"#  spin {i:2d} {name:<9} pole: {pcksrc} | rotation {w1:+.7f} deg/day: {pcksrc} | C/MR2 {C}: {csrc}")
        mass = gm * 1e-9 / G_SIM                          # 1e24 kg
        Rm = R * 1e-3
        S = C * mass * Rm * Rm * omega                    # 1e24 kg Mm^2 / s
        p = pole(pck, body, a.jd)
        spin = gl(tuple(S * c for c in p))
        pos = gl(tuple(x * 1e-3 for x in state[:3]))
        vel = gl(tuple(x * 1e-3 for x in state[3:]))
        rows.append((i, name, mass, Rm, spin, pos, vel))
        notes.append(f"#  {i:2d} {name:<9} GM {gm:.10g} km3/s2 [gm_de440], R {R:.1f} km [pck00011], "
                     f"state [Horizons {src}]")
    jd = a.jd
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Space_Sim body data, epoch JD {jd:.9f} TDB, generated by tools/fetch_nasa_bodies.py\n"
                + (f"# epoch UTC {utcText} (KST = UTC+9), TDB - UTC = {tdbMinusUtc:.3f} s ({offsetCheck})\n" if utcText else "")
                + "# states: JPL Horizons (DE441 + satellite ephemerides), solar-system barycentre, ecliptic J2000\n"
                "# GM: NAIF gm_de440.tpc; radii, poles, rotation: NAIF pck00011.tpc (IAU 2015)\n"
                "# units: Mm, Mm/s, 1e24 kg (mass = GM/G, G = 6.674e-5); spin = C M R^2 omega along the pole\n"
                "# axes: GL = (x_ecl, z_ecl, -y_ecl)\n"
                "# retrieved: " + ", ".join(f"{k} {v}" for k, v in sorted(RETRIEVED.items()) if not k.startswith("h"))
                + f"; Horizons {min(v for k, v in RETRIEVED.items() if k.startswith('h'))}\n")
        f.write("\n".join(notes) + "\n")
        f.write("# spin components (S = C/MR2 * M * R^2 * omega along the pole):\n")
        f.write("\n".join(spinNotes) + "\n")
        f.write("# index name mass radius spinX spinY spinZ posX posY posZ velX velY velZ\n")
        for i, name, m, R, s, p, v in rows:
            f.write(f"{i} {name} {m:.17g} {R:.17g} {s[0]:.17g} {s[1]:.17g} {s[2]:.17g} "
                    f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n")
    with open(a.check_out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# JPL Horizons states at JD {jd + 7:.9f} TDB (epoch + 7 days), barycentric, same axes and units\n"
                "# index name posX posY posZ velX velY velZ\n")
        for i, name, p, v in check:
            f.write(f"{i} {name} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n")
    print(f"wrote {a.out} and {a.check_out}")


if __name__ == "__main__":
    main()
