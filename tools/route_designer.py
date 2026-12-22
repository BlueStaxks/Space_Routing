"""Two-body route designer (patched conics): picks the dates and the flyby sequence of a route before the
full-physics search. It never aims the search; the swarms still sample every direction.

Planets: Sun, the eight planets and the Moon integrated (Newtonian, DOP853) from a body file of the
project (JPL Horizons states). Legs are Sun-centred conics. Pushes are instant (timed burns cost a
little more). Flybys are instant turns at the body (patched conics); a powered pass pushes at its
closest point.

Route model
  push from the circular parking orbit (limit --push-max)
  ONE middle push (limit --mid-max), either in deep space or at the closest point of one pass;
  every other pass is unpowered (in and out speeds equal within --pass-tol)
  each pass at or above its lowest altitude (--earth-min-alt, --venus-min-alt)
  brake at Titan into a circular orbit (--target-alt): Saturn approach with its closest point on
  Titan's orbit, tangent and in Titan's plane, then one brake (best-case geometry). Mars check: brake
  straight into the Mars orbit.
Goal: earliest arrival.

How it searches (grids and a seeded local search: the same input gives the same answer, with any
number of worker processes; every row is computed on its own and read in the order below)
  1. Earth -> Saturn table: for each Earth pass day, the earliest arrival whose brake fits.
  2. Earth loop: for each pass day in order of arrival, the smallest deep-space push that brings the
     ship back to Earth on that day with a speed the pass can turn into the table's outgoing speed
     (variables: departure day, push point, bend, bend direction). The first within --mid-max wins.
  3. Venus sequences on day grids: E-V-E-S (Lambert legs), E-V-E-E-S (resonant Earth-Earth leg of
     1, 2 or 3 years) and E-V-V-E-S (resonant Venus-Venus leg of 1 or 2 Venus years).

usage
  python tools/route_designer.py --bodies FILE --case mars-check
  python tools/route_designer.py --bodies FILE --case loop --mid-max 1.5 [--earth-min-alt 300] [--fix-departure 2027-08-13]
  python tools/route_designer.py --bodies FILE --case venus --mid-max 1.5 --window 2026-12-25,2028-12-31
"""
import argparse, datetime, json, math, multiprocessing, os, pickle, sys, tempfile, threading, time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution

G_SIM = 6.674e-5
SUN, VEN, EAR, MAR, JUP, SAT, MOON = 0, 2, 3, 4, 5, 6, 9
DAY = 86400.0
AU = 149597870.7
NORTH = np.array([0.0, 1.0, 0.0])   # ecliptic north in the project's axes (x_ecl, z_ecl, -y_ecl)
TITAN_A, TITAN_MU, TITAN_R = 1221870.0, 8978.137, 2574.8   # km, km^3/s^2, km


# ---------------------------------------------------------------- worker processes
_shared = {}

def _run_part(path, fn, items):
    """In a worker: fn(shared, item) for a few items. The shared object is read once per worker."""
    if path not in _shared:
        _shared.clear()
        with open(path, "rb") as f: _shared[path] = pickle.load(f)
    return [fn(_shared[path], x) for x in items]

def _end_with_parent():
    """In a worker: end when the designer ends, even if it was killed."""
    def wait():
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()

class Workers:
    """Runs independent rows on every CPU core. A row's numbers do not depend on where or when it runs, so
    the results are the ones a plain loop gives, in the same order."""
    def __init__(self, jobs):
        self.pool = None; self.dir = None; self.files = 0
        if jobs > 1:
            os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # read by the workers when they start
            self.dir = tempfile.TemporaryDirectory(prefix="route_designer_")
            self.pool = ProcessPoolExecutor(min(jobs, 61), initializer=_end_with_parent)   # 61: the Windows limit
            for _ in range(min(jobs, 61)): self.pool.submit(int)   # a submit starts one worker: all start now, while the planets are integrated

    def rows(self, fn, shared, items, chunk=1):
        """Yields fn(shared, item) for each item, in order. Rows are computed ahead of the reader."""
        if self.pool is None:
            for x in items: yield fn(shared, x)
            return
        self.files += 1
        path = os.path.join(self.dir.name, f"shared{self.files}.pickle")
        with open(path, "wb") as f: pickle.dump(shared, f, pickle.HIGHEST_PROTOCOL)
        parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
        futures = []
        try: futures = [self.pool.submit(_run_part, path, fn, p) for p in parts]
        except BrokenProcessPool: pass
        for i, p in enumerate(parts):
            try: out = futures[i].result() if len(futures) == len(parts) else [fn(shared, x) for x in p]
            except BrokenProcessPool: out = [fn(shared, x) for x in p]   # a worker died: go on without them
            yield from out

    def close(self):
        """Drops the rows nobody read and ends the workers."""
        if self.pool is None: return
        if hasattr(self.pool, "terminate_workers"): self.pool.terminate_workers()   # Python 3.14
        else: self.pool.shutdown(wait=True, cancel_futures=True)
        self.pool = None
        try: self.dir.cleanup()
        except OSError: pass

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


# ---------------------------------------------------------------- planets
class Planets:
    def __init__(self, path, years):
        mass, rad, pos, vel = [], [], [], []
        self.saturnPole = None
        self.epoch = None
        for line in open(path, encoding="utf-8"):
            if line.startswith("# epoch UTC"):
                self.epoch = datetime.datetime.strptime(line.split("epoch UTC")[1].split("(")[0].strip(), "%Y-%m-%d %H:%M:%S")
            if self.epoch is None and line.startswith("#") and "epoch JD" in line:   # an ephemeris side file: TDB only
                jd = float(line.split("epoch JD")[1].split()[0]) - 69.184 / 86400.0
                self.epoch = datetime.datetime(2000, 1, 1, 12) + datetime.timedelta(days=jd - 2451545.0)
            if line.startswith("#") or not line.strip(): continue
            p = line.split()
            if int(p[0]) == SAT: self.saturnPole = np.array([float(x) for x in p[4:7]]); self.saturnPole /= np.linalg.norm(self.saturnPole)
            if int(p[0]) > 9: continue
            mass.append(float(p[2])); rad.append(float(p[3]))
            pos.append([float(x) for x in p[7:10]]); vel.append([float(x) for x in p[10:13]])
        self.mu = G_SIM * np.array(mass) * 1e9          # km^3/s^2
        self.radius = np.array(rad) * 1e3               # km
        n = len(mass); self.n = n
        y0 = np.concatenate([np.array(pos).ravel() * 1e3, np.array(vel).ravel() * 1e3])   # km, km/s
        mu = self.mu
        def f(t, y):
            r = y[:3 * n].reshape(n, 3); a = np.zeros((n, 3))
            for i in range(n):
                d = r - r[i]; d3 = np.sum(d * d, 1) ** 1.5; d3[i] = np.inf
                a[i] = np.sum((mu / d3)[:, None] * d, 0)
            return np.concatenate([y[3 * n:], a.ravel()])
        self.sol = solve_ivp(f, (0, years * 365.25 * DAY), y0, method="DOP853", rtol=1e-11, atol=1e-3, dense_output=True)

    def state(self, b, day):   # heliocentric km, km/s
        y = self.sol.sol(day * DAY); n = self.n
        return y[3 * b:3 * b + 3] - y[0:3], y[3 * n + 3 * b:3 * n + 3 * b + 3] - y[3 * n:3 * n + 3]

    def date(self, day): return (self.epoch + datetime.timedelta(days=float(day))).strftime("%Y-%m-%d")
    def day(self, s): return (datetime.datetime.strptime(s, "%Y-%m-%d") - self.epoch).total_seconds() / DAY


# ---------------------------------------------------------------- conics
def stumpff(z):
    if z > 1e-8: s = math.sqrt(z); return (1 - math.cos(s)) / z, (s - math.sin(s)) / s ** 3
    if z < -1e-8: s = math.sqrt(-z); return (math.cosh(s) - 1) / (-z), (math.sinh(s) - s) / s ** 3
    return 0.5, 1 / 6

def lambert(r1, r2, tof, mu):
    """Single-revolution prograde Lambert arc (universal variables, bisection). None if none."""
    R1, R2 = np.linalg.norm(r1), np.linalg.norm(r2)
    c = max(-1.0, min(1.0, float(np.dot(r1, r2)) / (R1 * R2)))
    dth = math.acos(c)
    if np.dot(np.cross(r1, r2), NORTH) < 0: dth = 2 * math.pi - dth
    if abs(1 - math.cos(dth)) < 1e-12: return None
    A = math.sin(dth) * math.sqrt(R1 * R2 / (1 - math.cos(dth)))
    sm = math.sqrt(mu)
    def y_of(z):
        C, S = stumpff(z); return R1 + R2 + A * (z * S - 1) / math.sqrt(C), C, S
    def t_of(z):
        y, C, S = y_of(z)
        if y < 0: return -1.0
        x = math.sqrt(y / C); return (x ** 3 * S + A * math.sqrt(y)) / sm
    lo, hi = -40.0, 4 * math.pi ** 2 - 1e-6
    k = 0
    while t_of(lo) < 0 and k < 200: lo = lo + 0.5; k += 1
    if not (0 <= t_of(lo) <= tof <= t_of(hi)): return None
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if t_of(mid) < tof: lo = mid
        else: hi = mid
    y, C, S = y_of(0.5 * (lo + hi))
    F = 1 - y / R1; g = A * math.sqrt(y / mu); gd = 1 - y / R2
    return (r2 - F * r1) / g, (gd * r2 - r1) / g

def kepler(r0, v0, dt, mu):
    """Universal-variable Kepler propagation by dt (negative = backwards)."""
    R0 = np.linalg.norm(r0); V0 = np.linalg.norm(v0)
    vr0 = float(np.dot(r0, v0)) / R0; alpha = 2 / R0 - V0 * V0 / mu; sm = math.sqrt(mu)
    x = sm * abs(alpha) * dt if alpha > 1e-12 else sm * dt / R0
    for _ in range(80):
        z = alpha * x * x; C, S = stumpff(z)
        F = R0 * vr0 / sm * x * x * C + (1 - alpha * R0) * x ** 3 * S + R0 * x - sm * dt
        dF = R0 * vr0 / sm * x * (1 - alpha * x * x * S) + (1 - alpha * R0) * x * x * C + R0
        dx = F / dF; x -= dx
        if abs(dx) < 1e-10: break
    z = alpha * x * x; C, S = stumpff(z)
    f = 1 - x * x / R0 * C; g = dt - x ** 3 / sm * S
    r = f * r0 + g * v0; R = np.linalg.norm(r)
    fd = sm / (R * R0) * (alpha * x ** 3 * S - x); gd = 1 - x * x / R * C
    return r, fd * r0 + gd * v0


# ---------------------------------------------------------------- Titan brake geometry
def titan_brake(V, decl, muS, rp, nPlane=360, nE=400):
    """Smallest brake into a circular Titan orbit of radius rp (km) for arrival v-inf V (km/s) at angle decl
    (rad) to Saturn's equator. Axes: k = pole; arrival direction u in the x-z plane."""
    k = np.array([0.0, 0.0, 1.0]); u = np.array([math.cos(decl), 0.0, math.sin(decl)])
    e1 = np.cross(u, k); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-12 else np.array([0.0, 1.0, 0.0])
    e2 = np.cross(u, e1)
    a = np.linspace(0, 2 * math.pi, nPlane, endpoint=False)[:, None]
    n = np.cos(a) * e1 + np.sin(a) * e2                       # hyperbola plane normals (motion sense)
    node = np.cross(k, n); nn = np.linalg.norm(node, axis=1)
    keep = nn > 1e-6                                           # an equatorial plane has no node line (nearby planes stand in)
    n = n[keep]; node = node[keep] / nn[keep, None]
    vT = math.sqrt(muS / TITAN_A)
    es = 1 + np.logspace(-4, 3, nE)[None, :]                   # eccentricities
    best = np.inf
    for sgn in (1.0, -1.0):
        P = sgn * node                                         # unit crossing point (Titan's orbit radius)
        w0 = -u[None, :]; w1 = np.cross(n, w0)                 # angle measured from -u in the motion sense
        beta = np.mod(np.arctan2(np.sum(P * w1, 1), np.sum(P * w0, 1)), 2 * math.pi)[:, None]
        thinf = np.arccos(-1 / es)
        th = beta - thinf                                      # true anomaly at the crossing
        ok = (beta < 2 * thinf) & (1 + es * np.cos(th) > 0)
        r = (muS / V ** 2) * (es ** 2 - 1) / np.where(ok, 1 + es * np.cos(th), 1)
        g = np.where(ok, r - TITAN_A, np.nan)
        sc = (np.sign(g[:, :-1]) != np.sign(g[:, 1:])) & ~np.isnan(g[:, :-1]) & ~np.isnan(g[:, 1:])
        ia, ie = np.nonzero(sc)
        if len(ia) == 0: continue
        f = g[ia, ie] / (g[ia, ie] - g[ia, ie + 1])
        e = es[0, ie] + f * (es[0, ie + 1] - es[0, ie])
        b = beta[ia, 0]; t = b - np.arccos(-1 / e)
        pp = (muS / V ** 2) * (e ** 2 - 1)
        vr = np.sqrt(muS / pp) * e * np.sin(t); vt = np.sqrt(muS / pp) * (1 + e * np.cos(t))
        Pi = P[ia]; ti = np.cross(n[ia], Pi)
        vship = vr[:, None] * Pi + vt[:, None] * ti
        vtit = vT * np.cross(k[None, :], Pi)
        vrel = np.linalg.norm(vship - vtit, axis=1)
        best = min(best, float(np.min(np.sqrt(vrel ** 2 + 2 * TITAN_MU / rp) - math.sqrt(TITAN_MU / rp))))
    return best

def titan_brake_row(shared, v):
    muS, rp, D = shared
    return [titan_brake(v, math.radians(d), muS, rp, 180, 300) for d in D]

def titan_brake_table(muS, rp, workers):
    V = np.arange(4.0, 14.01, 0.1); D = np.arange(0.0, 90.1, 1.0)
    B = np.array(list(workers.rows(titan_brake_row, (muS, rp, D), V)))
    # In Saturn's equator exactly the plane has no node line: the crossing can be anywhere, best tangential.
    vrel = np.sqrt(V ** 2 + 2 * muS / TITAN_A) - math.sqrt(muS / TITAN_A)
    B[:, 0] = np.sqrt(vrel ** 2 + 2 * TITAN_MU / rp) - math.sqrt(TITAN_MU / rp)
    # The brake grows with the angle; the plane grid is too coarse within a few degrees of the equator, so
    # take there the value of the nearest larger angle the grid resolves (slightly cautious).
    B[:, 1:] = np.minimum.accumulate(B[:, 1:][:, ::-1], axis=1)[:, ::-1]
    return V, D, B


# ---------------------------------------------------------------- limits and passes
class Case:
    def __init__(self, P, a):
        self.P = P; self.a = a
        muE = P.mu[EAR]; self.rPark = P.radius[EAR] + a.park_alt
        self.vc = math.sqrt(muE / self.rPark); self.vesc2 = 2 * muE / self.rPark
        self.minAlt = {VEN: a.venus_min_alt, EAR: a.earth_min_alt}
        self.muS = P.mu[SUN]
        self.brakeTable = None   # titan_brake_table: set before brakeTitan is used

    def push(self, vinf): return np.sqrt(vinf * vinf + self.vesc2) - self.vc

    def brakeTitan(self, vinfVec):
        """Brake into the circular Titan orbit for an arrival v-inf vector (heliocentric, relative to Saturn).
        Titan moves on a circle in Saturn's equator (its 0.3 deg tilt ignored); the ship's Saturn hyperbola
        must cross Titan's orbit where that orbit is (at a node of the hyperbola's plane), and the brake
        cancels the speed relative to Titan there. Best over every hyperbola plane and crossing (Titan's
        phase is matched by moving the arrival within half a Titan orbit). Depends on the arrival speed and
        on the arrival direction's angle to Saturn's equator: a table, interpolated."""
        V, D, B = self.brakeTable
        v = float(np.linalg.norm(vinfVec)); d = abs(math.degrees(math.asin(float(np.dot(vinfVec, self.P.saturnPole)) / v)))
        i = min(max(np.searchsorted(V, v) - 1, 0), len(V) - 2); j = min(max(np.searchsorted(D, d) - 1, 0), len(D) - 2)
        fv = (v - V[i]) / (V[i + 1] - V[i]); fd = (d - D[j]) / (D[j + 1] - D[j])
        return (1 - fv) * ((1 - fd) * B[i, j] + fd * B[i, j + 1]) + fv * ((1 - fd) * B[i + 1, j] + fd * B[i + 1, j + 1])

    def brake(self, target, vinf):
        """Brake straight into the circular orbit of a planet (the Mars check)."""
        mu = self.P.mu[target]; rp = self.P.radius[target] + self.a.target_alt
        return np.sqrt(vinf * vinf + 2 * mu / rp) - math.sqrt(mu / rp)

    def flyby(self, b, vin, vout):
        """Vectorised over the leading axes of vin/vout (..., 3). Returns (dv at the closest point, closest
        altitude km, turn deg, largest turn deg at the lowest altitude, ok: the turn fits)."""
        mu = self.P.mu[b]; rpmin = self.P.radius[b] + self.minAlt[b]
        ni, no = np.linalg.norm(vin, axis=-1), np.linalg.norm(vout, axis=-1)
        turn = np.arccos(np.clip(np.sum(vin * vout, -1) / (ni * no), -1, 1))
        def turn_at(rp): return np.arcsin(1 / (1 + rp * ni * ni / mu)) + np.arcsin(1 / (1 + rp * no * no / mu))
        tmax = turn_at(rpmin)
        lo = np.full(np.shape(ni), rpmin); hi = np.full(np.shape(ni), 1e9)
        for _ in range(50):
            mid = 0.5 * (lo + hi); big = turn_at(mid) > turn
            lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
        rp = np.where(tmax < turn, rpmin, lo)
        dv = np.abs(np.sqrt(no * no + 2 * mu / rp) - np.sqrt(ni * ni + 2 * mu / rp))
        return dv, rp - self.P.radius[b], np.degrees(turn), np.degrees(tmax), turn <= tmax + 1e-9


# ---------------------------------------------------------------- 1. Earth -> Saturn table
def saturn_row(C, t2):
    """One Earth pass day: the earliest arrival whose brake fits, and the outgoing v-inf at Earth. None if none."""
    P = C.P
    rE, vE = P.state(EAR, t2)
    for tof in np.arange(700, 2600, 3.0):
        rS, vS = P.state(SAT, t2 + tof)
        L = lambert(rE, rS, tof * DAY, C.muS)
        if L is None: continue
        vinA = float(np.linalg.norm(L[1] - vS))
        if C.brakeTitan(L[1] - vS) <= C.a.brake_max:
            return dict(t2=float(t2), tA=float(t2 + tof), vout=L[0] - vE, vinA=vinA, vinAvec=L[1] - vS)
    return None

def saturn_table(C, first, last, workers, step=2.0):
    return [r for r in workers.rows(saturn_row, C, np.arange(first, last, step), chunk=4) if r is not None]


# ---------------------------------------------------------------- 2. Earth loop
def loop_inner(C, t2, vout, window, fix_t0=None):
    """Smallest deep-space push for a loop that reaches Earth on day t2 and leaves with vout (unpowered pass)."""
    P = C.P; a = C.a
    rE2, vE2 = P.state(EAR, t2); v = float(np.linalg.norm(vout)); u = vout / v
    e1 = np.cross(u, NORTH); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    muE = P.mu[EAR]; rpE = P.radius[EAR] + a.earth_min_alt
    bm = 2 * math.asin(1 / (1 + rpE * v * v / muE))
    def legs(x):
        t0, eta, th, ph = x if fix_t0 is None else (fix_t0, *x)
        vin = v * (math.cos(th) * u + math.sin(th) * (math.cos(ph) * e1 + math.sin(ph) * e2))
        T = t2 - t0
        if T < 200: return None
        td = t0 + eta * T
        rD, vDa = kepler(rE2, vE2 + vin, -(t2 - td) * DAY, C.muS)   # back from the pass to the push point
        r0, v0 = P.state(EAR, t0)
        L = lambert(r0, rD, (td - t0) * DAY, C.muS)
        if L is None: return None
        return t0, td, rD, L, v0, vin, vDa
    def cost(x):
        g = legs(x)
        if g is None: return 1e3
        t0, td, rD, L, v0, vin, vDa = g
        return float(np.linalg.norm(vDa - L[1])) + 10 * max(0.0, float(C.push(np.linalg.norm(L[0] - v0))) - a.push_max)
    b = [(0.05, 0.95), (0, bm), (-math.pi, math.pi)]
    if fix_t0 is None: b = [window] + b
    r = differential_evolution(cost, b, seed=0, popsize=20, maxiter=150, tol=1e-8, polish=True)
    g = legs(r.x)
    if g is None: return 1e3, None
    t0, td, rD, L, v0, vin, vDa = g
    vdep = L[0] - v0
    return r.fun, dict(t0=float(t0), td=float(td), dsm=float(np.linalg.norm(vDa - L[1])), dsmAU=float(np.linalg.norm(rD)) / AU,
                       vinfDep=float(np.linalg.norm(vdep)), push=float(C.push(np.linalg.norm(vdep))), vpass=v,
                       bend=math.degrees(r.x[-2]), bendMax=math.degrees(bm), vdepVec=vdep, dsmVec=vDa - L[1], vinVec=vin)

def loop_check(C, d, row):
    """Forward replay of a loop: depart, coast, push, coast to Earth, pass, leave on the Saturn arc.
    Returns the miss at Earth (km), the pass's in/out speed mismatch, its altitude, and whether it fits."""
    P = C.P
    r0, v0 = P.state(EAR, d["t0"])
    rD, vD = kepler(r0, v0 + d["vdepVec"], (d["td"] - d["t0"]) * DAY, C.muS)
    rE, vE_ship = kepler(rD, vD + d["dsmVec"], (row["t2"] - d["td"]) * DAY, C.muS)
    rE2, vE2 = P.state(EAR, row["t2"])
    dv, alt, turn, tmax, ok = C.flyby(EAR, (vE_ship - vE2)[None], row["vout"][None])
    return float(np.linalg.norm(rE - rE2)), float(dv[0]), float(alt[0]), bool(ok[0])

def loop_row(shared, row):
    C, window, fix_t0 = shared
    return loop_inner(C, row["t2"], row["vout"], window, fix_t0)

def search_loop(C, table, window, mid_max, workers, fix_t0=None):
    t0 = time.time()
    rows = [(n, r) for n, r in enumerate(sorted(table, key=lambda r: r["tA"])) if fix_t0 is None or r["t2"] - fix_t0 >= 200]
    for (n, row), (c, d) in zip(rows, workers.rows(loop_row, (C, window, fix_t0), [r for _, r in rows])):
        if d is not None and c <= mid_max:
            d.update(t2=row["t2"], tA=row["tA"], vinA=row["vinA"], brake=float(C.brakeTitan(row["vinAvec"])), tried=n + 1, secs=time.time() - t0)
            return d, row
    return None, None

def describe_loop(C, d):
    P = C.P
    return dict(route="Earth loop", leave=P.date(d["t0"]), push=round(d["push"], 3), leaving_vinf=round(d["vinfDep"], 2),
                middle_push=round(d["dsm"], 3), middle_date=P.date(d["td"]), middle_AU=round(d["dsmAU"], 2),
                earth_pass=P.date(d["t2"]), earth_pass_vinf=round(d["vpass"], 2), bend=round(d["bend"], 1), bend_max=round(d["bendMax"], 1),
                arrive=P.date(d["tA"]), arrive_vinf=round(d["vinA"], 2), brake=round(d["brake"], 3), years=round((d["tA"] - d["t0"]) / 365.25, 2))


# ---------------------------------------------------------------- 3. Venus sequences (day grids)
def resonant_out(vB, rB, vin, T_days, k, mu, npsi=72):
    """Outgoing v-inf vectors (same speed as vin) that put the ship on an orbit of period T/k, so it meets
    the body again T later (k laps). Returns a list (may be empty)."""
    v = np.linalg.norm(vin); per = T_days * DAY / k
    aS = (mu * (per / (2 * math.pi)) ** 2) ** (1 / 3)
    s2 = mu * (2 / np.linalg.norm(rB) - 1 / aS)
    if s2 <= 0: return []
    s = math.sqrt(s2); V = np.linalg.norm(vB)
    c = (s * s - V * V - v * v) / (2 * V * v)     # cos of the angle between w and vB
    if abs(c) > 1: return []
    ub = vB / V; e1 = np.cross(ub, NORTH); e1 /= np.linalg.norm(e1); e2 = np.cross(ub, e1)
    sn = math.sqrt(1 - c * c)
    return [v * (c * ub + sn * (math.cos(p) * e1 + math.sin(p) * e2)) for p in np.linspace(0, 2 * math.pi, npsi, endpoint=False)]

def search_venus(C, table, mid_max, w0, w1, step=4.0, log=print, combine=False):
    """Earliest feasible arrival for E-V-E-S, E-V-E-E-S (1-3 year Earth loop) and E-V-V-E-S (1-2 Venus
    years). Departures and Venus passes on a step-day grid; Earth passes on the table's days."""
    P = C.P; a = C.a; tol = a.pass_tol
    tab = {int(round(r["t2"])): r for r in table}
    t2s = sorted(tab)
    SE = {t: P.state(EAR, t) for t in t2s}
    dep = np.arange(w0, w1 + 1e-9, step)
    ven = np.arange(w0 + 40, w1 + 600, step)
    SA = [P.state(EAR, t) for t in dep]; SV = [P.state(VEN, t) for t in ven]
    t0 = time.time()
    byV = {}   # Venus day index -> [(departure index, push, v-inf at Venus)]
    for i, ta in enumerate(dep):
        for j, tv in enumerate(ven):
            if not (40 <= tv - ta <= 500): continue
            L = lambert(SA[i][0], SV[j][0], (tv - ta) * DAY, C.muS)
            if L is None: continue
            p = float(C.push(np.linalg.norm(L[0] - SA[i][1])))
            if p <= a.push_max: byV.setdefault(j, []).append((i, p, L[1] - SV[j][1]))
    log(f"  Earth-Venus arcs within the push: {sum(len(v) for v in byV.values())} ({time.time() - t0:.0f} s)")
    results = {}
    def better(key, tA, info):
        if key not in results or tA < results[key]["tA"]: results[key] = dict(tA=tA, **info)
    def done(key, tA): return key in results and results[key]["tA"] <= tA
    def split(dA, dB, nameA, nameB):
        """Where the middle push goes: one pass within the limit, the other unpowered. With combine (a looser
        rule, used as a bound on what any Venus route could do), both passes may push, together within the limit."""
        if combine: return (nameA + " + " + nameB, dA + dB) if dA + dB <= mid_max else None
        if dA <= tol and dB <= mid_max: return nameB, dB
        if dB <= tol and dA <= mid_max: return nameA, dA
        return None

    # E-V-E-S: middle push at Venus or at Earth
    t0 = time.time()
    for j, lst in byV.items():
        tV = ven[j]; rV, vV = SV[j]; vins = np.array([x[2] for x in lst])
        for t2 in t2s:
            if not (60 <= t2 - tV <= 800): continue
            row = tab[t2]
            if done("E-V-E-S", row["tA"]): continue
            L = lambert(rV, SE[t2][0], (t2 - tV) * DAY, C.muS)
            if L is None: continue
            vinE = L[1] - SE[t2][1]
            dE, aE, _, _, okE = C.flyby(EAR, vinE[None], row["vout"][None])
            if not okE[0]: continue
            dV, aV, _, _, okV = C.flyby(VEN, vins, np.repeat((L[0] - vV)[None], len(vins), 0))
            for m in np.nonzero(okV)[0]:
                sp = split(dV[m], dE[0], "Venus", "Earth")
                if sp is None: continue
                where, mid = sp
                i, p, _ = lst[m]
                better("E-V-E-S", row["tA"], dict(t0=dep[i], push=p, tV=tV, vV=float(np.linalg.norm(vins[m])), altV=float(aV[m]),
                                                  tE=float(t2), vE=float(np.linalg.norm(vinE)), altE=float(aE[0]), mid=float(mid), midAt=where, vinA=row["vinA"], vinAvec=row["vinAvec"]))
                break
    log(f"  E-V-E-S done ({time.time() - t0:.0f} s)")

    # E-V-E-E-S: Venus -> Earth pass 1 -> N-year loop (k laps) -> Earth pass 2 -> Saturn.
    # Middle push at Venus or at pass 2 (pass 1 unpowered).
    t0 = time.time()
    for j, lst in byV.items():
        tV = ven[j]; rV, vV = SV[j]; vins = np.array([x[2] for x in lst])
        for t1 in np.arange(tV + 60, tV + 800, step):
            if t1 + 365 > max(t2s): break
            r1, v1 = P.state(EAR, t1)
            L = lambert(rV, r1, (t1 - tV) * DAY, C.muS)
            if L is None: continue
            vin1 = L[1] - v1
            dV, aV, _, _, okV = C.flyby(VEN, vins, np.repeat((L[0] - vV)[None], len(vins), 0))
            if not okV.any(): continue
            for N in (1, 2, 3):
                t2 = int(round(t1 + N * 365.25))
                t2 = next((t for t in (t2, t2 - 1, t2 + 1) if t in tab), None)
                if t2 is None: continue
                row = tab[t2]
                if done("E-V-E-E-S", row["tA"]): continue
                rE2, vE2 = SE[t2]
                for k in range(1, N + 1):
                    ws = resonant_out(v1, r1, vin1, t2 - t1, k, C.muS)
                    if not ws: continue
                    W = np.array(ws)
                    _, a1, _, _, ok1 = C.flyby(EAR, np.repeat(vin1[None], len(W), 0), W)
                    vin2 = (v1 + W) - vE2
                    d2, a2, _, _, ok2 = C.flyby(EAR, vin2, np.repeat(row["vout"][None], len(W), 0))
                    hit = None
                    for q in np.nonzero(ok1 & ok2)[0]:
                        for m in np.nonzero(okV)[0]:
                            sp = split(dV[m], d2[q], "Venus", "Earth (second pass)")
                            if sp: hit = (q, m, *sp); break
                        if hit: break
                    if hit:
                        q, m, where, mid = hit; i, p, _ = lst[m]
                        better("E-V-E-E-S", row["tA"], dict(t0=dep[i], push=p, tV=tV, vV=float(np.linalg.norm(vins[m])), altV=float(aV[m]),
                                                            tE1=float(t1), vE1=float(np.linalg.norm(vin1)), altE1=float(a1[q]), loop_years=N, laps=k,
                                                            tE2=float(t2), vE2=float(np.linalg.norm(vin2[q])), altE2=float(a2[q]), mid=float(mid), midAt=where, vinA=row["vinA"], vinAvec=row["vinAvec"]))
    log(f"  E-V-E-E-S done ({time.time() - t0:.0f} s)")

    # E-V-V-E-S: Venus pass 1 -> N Venus years (k laps) -> Venus pass 2 -> Earth -> Saturn.
    # Middle push at Venus pass 2 or at Earth (pass 1 unpowered).
    t0 = time.time()
    PV = 224.701
    for j, lst in byV.items():
        tV = ven[j]; rV, vV = SV[j]; vins = np.array([x[2] for x in lst])
        for N in (1, 2):
            tV2 = tV + N * PV
            rV2, vV2 = P.state(VEN, tV2)
            arcsE = {}
            for t2 in t2s:
                if 60 <= t2 - tV2 <= 800 and not done("E-V-V-E-S", tab[t2]["tA"]):
                    L = lambert(rV2, SE[t2][0], (t2 - tV2) * DAY, C.muS)
                    if L is not None:
                        vinE = L[1] - SE[t2][1]
                        dE, aE, _, _, okE = C.flyby(EAR, vinE[None], tab[t2]["vout"][None])
                        if okE[0]: arcsE[t2] = (L[0] - vV2, vinE, float(dE[0]), float(aE[0]))
            if not arcsE: continue
            for k in range(1, N + 2):
                for m in range(len(vins)):
                    ws = resonant_out(vV, rV, vins[m], N * PV, k, C.muS, npsi=36)
                    if not ws: continue
                    W = np.array(ws)
                    _, _, _, _, ok1 = C.flyby(VEN, np.repeat(vins[m][None], len(W), 0), W)
                    if not ok1.any(): continue
                    vinV2 = (vV + W[ok1]) - vV2
                    for t2, (voutV2, vinE, dE, aE) in arcsE.items():
                        row = tab[t2]
                        if done("E-V-V-E-S", row["tA"]): continue
                        d2, a2, _, _, ok2 = C.flyby(VEN, vinV2, np.repeat(voutV2[None], len(vinV2), 0))
                        for q in np.nonzero(ok2)[0]:
                            sp = split(d2[q], dE, "Venus (second pass)", "Earth")
                            if sp is None: continue
                            where, mid = sp
                            i, p, _ = lst[m]
                            better("E-V-V-E-S", row["tA"], dict(t0=dep[i], push=p, tV=tV, vV=float(np.linalg.norm(vins[m])), venus_years=N, laps=k,
                                                                tV2=tV2, altV2=float(a2[q]), tE=float(t2), vE=float(np.linalg.norm(vinE)), altE=aE,
                                                                mid=float(mid), midAt=where, vinA=row["vinA"], vinAvec=row["vinAvec"]))
                            break
    log(f"  E-V-V-E-S done ({time.time() - t0:.0f} s)")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bodies", required=True)
    ap.add_argument("--case", default="loop", choices=["loop", "venus", "mars-check"])
    ap.add_argument("--push-max", type=float, default=5.5)
    ap.add_argument("--mid-max", type=float, default=1.5)
    ap.add_argument("--brake-max", type=float, default=5.25)
    ap.add_argument("--park-alt", type=float, default=185.0)
    ap.add_argument("--target-alt", type=float, default=1000.0)
    ap.add_argument("--earth-min-alt", type=float, default=300.0)
    ap.add_argument("--venus-min-alt", type=float, default=300.0)
    ap.add_argument("--pass-tol", type=float, default=0.005, help="km/s an unpowered pass may differ (the search's fine-tune absorbs it)")
    ap.add_argument("--window", default="2027-01-01,2027-12-31", help="departure window")
    ap.add_argument("--fix-departure", default=None, help="loop only: fixed departure day")
    ap.add_argument("--combine", action="store_true", help="venus only: a looser bound, both passes may push (sum within --mid-max)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="worker processes (1: none; the answer is the same)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    with Workers(1 if a.case == "mars-check" else a.jobs) as workers: res = design(a, workers)
    if a.out:
        with open(a.out, "w") as f: json.dump(res, f, indent=1)
        if isinstance(res, dict) and "seed" in res: write_seed(a.out + ".seed.txt", res["seed"])
    return 1 if a.case == "loop" and "seed" not in res else 0   # 1: no route within the limits

def write_seed(path, sd):
    """Plain text for the C++ seed flight (--titan-seed)."""
    with open(path, "w") as f:
        f.write("# route_designer.py loop seed: JD UTC of each event; vectors km/s, heliocentric, project axes\n")
        for k, v in sd["jd_utc"].items(): f.write(f"jd_{k} {v:.9f}\n")
        for k in ("leave_vinf", "middle_dv", "earth_vinf_in", "earth_vinf_out", "saturn_vinf_in"):
            f.write(k + " " + " ".join(f"{x:.12g}" for x in sd[k]) + "\n")
        f.write(f"earth_pass_alt_km {sd['earth_pass_alt_km']:.6g}\n")

def design(a, workers):
    """The case's result: what --out stores."""
    P = Planets(a.bodies, 13)
    log = lambda s: print(s, flush=True)
    w0, w1 = (P.day(s) for s in a.window.split(","))
    res = None
    if a.case == "mars-check":
        a.target_alt = 300.0; C = Case(P, a)
        r0, v0 = P.state(EAR, 0.0)
        for tof in np.arange(100, 300, 0.05):
            rM, vM = P.state(MAR, tof)
            L = lambert(r0, rM, tof * DAY, C.muS)
            if L is None: continue
            push, brake = C.push(np.linalg.norm(L[0] - v0)), C.brake(MAR, np.linalg.norm(L[1] - vM))
            if push <= a.push_max and brake <= a.brake_max:
                res = dict(route="Earth-Mars check", leave=P.date(0), days=round(float(tof), 2), push=round(float(push), 3), brake=round(float(brake), 3)); break
        log(json.dumps(res))
    else:
        C = Case(P, a)
        t0 = time.time()
        C.brakeTable = titan_brake_table(P.mu[SAT], TITAN_R + a.target_alt, workers)
        table = saturn_table(C, P.day("2028-01-01"), P.day("2032-06-01" if a.case == "loop" else "2034-01-01"), workers)
        log(f"Earth-Saturn table: {len(table)} Earth pass days ({time.time() - t0:.0f} s); earliest arrival {P.date(min(r['tA'] for r in table)) if table else 'none within the brake limit'}")
        if a.case == "loop":
            fix = P.day(a.fix_departure) if a.fix_departure else None
            d, row = search_loop(C, table, (w0, w1), a.mid_max, workers, fix)
            if d is None: res = dict(route="Earth loop", mid_max=a.mid_max, fixed_departure=a.fix_departure, found=False)
            else:
                res = describe_loop(C, d); res.update(mid_max=a.mid_max, earth_min_alt=a.earth_min_alt, pass_days_tried=d["tried"], seconds=round(d["secs"]))
                miss, dv, alt, ok = loop_check(C, d, row)
                res.update(replay_miss_km=round(miss, 1), replay_pass_mismatch_kms=round(dv, 4), replay_pass_alt_km=round(alt), replay_turn_ok=ok)
                # For the full-physics seed: event times (JD UTC, the designer's days are whole UTC days
                # after the body file's epoch) and vectors (km/s, heliocentric, project axes).
                jd = lambda day: (P.epoch - datetime.datetime(2000, 1, 1, 12)).total_seconds() / DAY + 2451545.0 + day
                res["seed"] = dict(jd_utc=dict(leave=jd(d["t0"]), middle=jd(d["td"]), earth_pass=jd(d["t2"]), arrive=jd(d["tA"])),
                                   leave_vinf=list(d["vdepVec"]), middle_dv=list(d["dsmVec"]), earth_vinf_in=list(d["vinVec"]),
                                   earth_vinf_out=list(row["vout"]), saturn_vinf_in=list(row["vinAvec"]), earth_pass_alt_km=alt)
            log(json.dumps(res))
        else:
            r = search_venus(C, table, a.mid_max, w0, w1, log=log, combine=a.combine) if table else {}
            res = []
            for k in ("E-V-E-S", "E-V-E-E-S", "E-V-V-E-S"):
                if k not in r: res.append(dict(route=k, mid_max=a.mid_max, found=False)); log(json.dumps(res[-1])); continue
                x = r[k]; o = dict(route=k, mid_max=a.mid_max, combined_bound=a.combine, found=True)
                for f, v in x.items():
                    if f == "vinAvec": continue
                    o[f] = P.date(v) if f[0] == "t" else (round(v, 3) if isinstance(v, float) else v)
                o["brake"] = round(float(C.brakeTitan(x["vinAvec"])), 3); o["years"] = round((x["tA"] - x["t0"]) / 365.25, 2)
                res.append(o); log(json.dumps(o))
    return res

if __name__ == "__main__":
    sys.exit(main())
