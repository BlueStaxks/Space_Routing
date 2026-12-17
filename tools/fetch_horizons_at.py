"""JPL Horizons states of a few bodies some days after a body file's epoch, for checking a long
ephemeris (same axes and units as fetch_nasa_bodies.py).

  python tools/fetch_horizons_at.py --bodies out/sim/.../bodies.txt --days 146.1 --out FILE [--ids 0,6,16] [--cache DIR]
"""
import argparse, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_nasa_bodies as F

CHECK = [0, 2, 3, 4, 5, 9]   # Sun, Venus, Earth, Mars, Jupiter, Moon (simulator indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bodies", required=True)
    ap.add_argument("--days", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--ids", default=None, help="comma-separated simulator indices (default: Sun, Venus, Earth, Mars, Jupiter, Moon)")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")] if a.ids else CHECK
    if a.cache: os.makedirs(a.cache, exist_ok=True)
    head = open(a.bodies, encoding="utf-8").readline()
    m = re.search(r"epoch JD ([0-9.]+) TDB", head)
    if not m: sys.exit("no epoch in " + a.bodies)
    jd = float(m.group(1)) + a.days
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# JPL Horizons states at JD {jd:.9f} TDB (epoch + {a.days:g} days), barycentric, same axes and units\n"
                "# index name posX posY posZ velX velY velZ\n")
        for i in ids:
            body, name = F.BODIES[i]
            st, _, _ = F.horizons(body, jd, a.cache)
            p = F.gl(tuple(x * 1e-3 for x in st[:3])); v = F.gl(tuple(x * 1e-3 for x in st[3:]))
            f.write(f"{i} {name} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n")
    print("wrote " + a.out)


if __name__ == "__main__":
    main()
