"""Compare an ephemeris file with JPL Horizons states from tools/fetch_horizons_at.py (positions relative
to the central body: Earth, Venus and Saturn about the Sun, the Moon about Earth, Titan about Saturn)."""
# Compare an EPH1 (v1 or v2) ephemeris with Horizons state files written by fetch_horizons_at.py.
# usage: compare_ephemeris.py EPH HORIZONS_FILE DAYS [HORIZONS_FILE DAYS ...]
import sys, struct, numpy as np
path = sys.argv[1]
f = open(path, 'rb'); magic, ver, nb, nf = struct.unpack('4i', f.read(16)); dt = struct.unpack('d', f.read(8))[0]
off = 24 + (64 if ver == 2 else 0)
if ver == 2:
    k = f.read(64); sj, idt, fl, _, h = struct.unpack('ddiiQ', k[:32]); built = k[32:].split(b'\0')[0].decode()
    print(f"v2 key: start JD {sj:.6f}, integration {idt} s, flags {fl}, source hash {h:016x}, built {built}")
P = np.memmap(path, dtype=np.float64, mode='r', offset=off, shape=(nb, nf, 3))
print(f"{nb} bodies, {nf} frames of {dt} s")
pairs = {(3, 0): "Earth about the Sun", (2, 0): "Venus about the Sun", (9, 3): "Moon about Earth",
         (6, 0): "Saturn about the Sun", (16, 6): "Titan about Saturn"}
for hf, days in zip(sys.argv[2::2], sys.argv[3::2]):
    H = {}
    for line in open(hf):
        if line.startswith('#') or not line.strip(): continue
        p = line.split(); H[int(p[0])] = np.array([float(x) for x in p[2:5]])
    i = round(float(days) * 86400 / dt)
    out = []
    for (b, c), name in pairs.items():
        if b in H and c in H:
            ours = P[b, i] - P[c, i]; jpl = H[b] - H[c]
            ang = np.degrees(np.arccos(np.clip(ours @ jpl / np.linalg.norm(ours) / np.linalg.norm(jpl), -1, 1)))
            out.append(f"{name} off by {np.linalg.norm(ours - jpl) * 1e3:,.1f} km ({ang:.4f} deg)")
    print(f"{hf} (+{days} d): " + "; ".join(out))
