"""Writes body_rotation_table.h: how every body is turned at a given time (pole and prime meridian).

Source: NAIF pck00011.tpc (IAU WGCCRE 2015 report: Archinal et al. 2018), the file the body data's poles
come from. Each angle is a polynomial in time plus sine or cosine terms (precession, nutation, libration).

usage: python tools/fetch_body_rotation.py [--cache DIR]
"""
import argparse, os
from fetch_nasa_bodies import BODIES, get, kernel

URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc"


def three(v):
    return "{ " + ", ".join(repr(x) for x in (list(v) + [0.0, 0.0])[:3]) + " }"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="folder to keep the downloaded file")
    a = ap.parse_args()
    if a.cache: os.makedirs(a.cache, exist_ok=True)
    k = kernel(get(URL, a.cache, "pck00011.tpc"))
    rows, terms = [], []
    for body, name in BODIES:
        system = body // 100 if body >= 100 else body
        size = int(k.get(f"BODY{system}_MAX_PHASE_DEGREE", [1])[0]) + 1   # numbers per angle (Mars: 3)
        ang = k.get(f"BODY{system}_NUT_PREC_ANGLES", [])
        amp = [k.get(f"BODY{body}_NUT_PREC_{n}", []) for n in ("RA", "DEC", "PM")]
        first = len(terms)
        for i in range(max(map(len, amp))):
            c = [v[i] if i < len(v) else 0.0 for v in amp]
            if any(c): terms.append(f"    {{ {three(ang[size * i:size * (i + 1)])}, {c[0]!r}, {c[1]!r}, {c[2]!r} }},   // {name}")
        rows.append(f"    {{ {', '.join(three(k[f'BODY{body}_{n}']) for n in ('POLE_RA', 'POLE_DEC', 'PM'))}, {first}, {len(terms) - first} }},   // {name}")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "body_rotation_table.h"), "w", encoding="utf-8", newline="\n") as f:
        f.write("#pragma once\n"
                "// Written by tools/fetch_body_rotation.py from NAIF pck00011.tpc (IAU 2015). Do not edit. Degrees.\n"
                "// d = days and T = Julian centuries (TDB) since J2000. Phase of a term = phase[0] + phase[1] T + phase[2] T^2.\n"
                "struct RotationTerm { double phase[3], ra, dec, pm; };   // ra and pm times sin(phase), dec times cos(phase)\n"
                "struct RotationRow {\n"
                "    double ra[3], dec[3];    // the pole: polynomials in T\n"
                "    double pm[3];            // the prime meridian: a polynomial in d\n"
                "    int first, count;        // its terms\n};\n\n"
                "static const RotationTerm kRotationTerms[] = {\n" + "\n".join(terms) + "\n};\n\n"
                "static const RotationRow kRotation[] = {   // in the simulator's body order\n" + "\n".join(rows) + "\n};\n")


if __name__ == "__main__":
    main()
