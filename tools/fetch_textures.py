"""Downloads the surface maps the viewer draws and writes them to textures/ (about 200 MB down, 70 MB kept).

Every map ends up the same way round: equirectangular, longitude 0 in the middle, east to the right, north up.
Areas no spacecraft has seen are filled from their surroundings, and the false colours of some of NASA's maps
are toned down. textures/SOURCES.md says where each map comes from and whom to credit.

usage: python tools/fetch_textures.py [--cache DIR] [name ...]        needs: pip install numpy pillow
"""
import argparse, http.client, io, os, time, urllib.request
import numpy as np
from PIL import Image, ImageFilter

SSS = "https://www.solarsystemscope.com/textures/download/"
CELESTIA = "https://raw.githubusercontent.com/CelestiaProject/CelestiaContent/master/textures/"
NASA = "https://assets.science.nasa.gov/content/dam/science/"
PIA = NASA + "psd/photojournal/pia/"
USGS = "https://planetarymaps.usgs.gov/"
WMS = (USGS + "cgi-bin/mapserv?map=/maps/jupiter/{0}_simp_cyl.map&SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap&LAYERS={1}"
       "&STYLES=&SRS=EPSG:4326&BBOX=-180,-90,180,90&WIDTH=4096&HEIGHT=2048&FORMAT=image/png")
URANUS = "https://raw.githubusercontent.com/nasa/NASA-3D-Resources/master/Images%20and%20Textures/Uranus%20-%20{0}/Uranus%20-%20{0}.jpg"
RINGS = "https://pds-rings.seti.org/holdings/volumes/VG_28xx/VG_2801/EASYDATA/KM005/PS1P01.TAB"

SCOPE = "Solar System Scope (INOVE), CC BY 4.0"
JPL = "NASA/JPL-Caltech, public domain"
SCHENK = "NASA/JPL-Caltech/Space Science Institute/Lunar and Planetary Institute (Paul Schenk), public domain"
VOYAGER = "NASA/JPL/USGS (Voyager 2), NASA 3D Resources, public domain"

# name: (address, credit, what to do with it)
#   width       of the map kept (default 4096)
#   border      this many pixels at the source's edges are spoilt
#   line        a line is drawn along this column
#   shift       the source has longitude 180 in the middle
#   unseen      parts darker than this (0-255) were never photographed
#   half        that is about half of the globe
#   saturation, contrast: 1 leaves them as they are
#   mean        average colour the map is brought to
MAPS = {
    "sun":       (SSS + "8k_sun.jpg", SCOPE, {}),
    "mercury":   (SSS + "8k_mercury.jpg", SCOPE, dict(width=8192, mean=(142, 137, 131))),
    "venus":     (SSS + "4k_venus_atmosphere.jpg", SCOPE, {}),
    "earth":     (SSS + "8k_earth_daymap.jpg", SCOPE, dict(width=8192)),
    "mars":      (SSS + "8k_mars.jpg", SCOPE, dict(width=8192, saturation=0.75)),
    "jupiter":   (SSS + "8k_jupiter.jpg", SCOPE, {}),
    "saturn":    (SSS + "8k_saturn.jpg", SCOPE, {}),
    "uranus":    (SSS + "2k_uranus.jpg", SCOPE, dict(width=2048)),
    "neptune":   (CELESTIA + "medres/neptune.jpg", "ItzImcool, NASA/JPL, through Celestia, CC BY 4.0", dict(width=2048)),
    "moon":      (NASA + "cds/svs/a000000/a004700/a004720/lroc_color_poles_8k.tif",
                  "NASA's Scientific Visualization Studio (CGI Moon Kit), LROC, public domain", dict(width=8192)),
    "phobos":    (USGS + "mosaic/Phobos_ME_SRC_Mosaic_Global_16ppd.tif", "ESA/DLR/FU Berlin, USGS Astrogeology, public domain",
                  dict(border=12, unseen=18, contrast=0.6, mean=(112, 105, 99))),
    "deimos":    (CELESTIA + "hires/deimos.jpg", "Philip Stooke, through Celestia, CC0", dict(mean=(120, 112, 103), contrast=1.3)),
    "io":        (WMS.format("io", "SSI_VGR_color"), "NASA/JPL/USGS Astrogeology, public domain", dict(saturation=0.7)),
    "europa":    (WMS.format("europa", "GALILEO_VOYAGER"), "NASA/JPL/USGS Astrogeology, public domain",
                  dict(line=2048, unseen=6, mean=(190, 180, 163))),
    "ganymede":  (CELESTIA + "hires/ganymede.jpg", "Askaniy Anpilogov, USGS, Bjorn Jonsson, Brian Swift, NASA/JPL-Caltech/SwRI/MSSS, "
                  "through Celestia, CC BY 3.0", dict(mean=(150, 143, 134), contrast=1.2)),
    "callisto":  (WMS.format("callisto", "GALILEO_VOYAGER"), "NASA/JPL/USGS Astrogeology, public domain",
                  dict(unseen=6, contrast=0.65, mean=(118, 110, 100))),
    "titan":     (PIA + "pia22/pia22770/PIA22770.jpg", "NASA/JPL-Caltech/University of Arizona, public domain. Seen in infrared "
                  "through the haze; to the eye Titan is an even orange", dict(shift=True, contrast=0.7, mean=(196, 146, 84))),
    "rhea":      (PIA + "pia18/pia18438/PIA18438.jpg", SCHENK, dict(border=8, shift=True, saturation=0.15, mean=(168, 165, 160))),
    "iapetus":   (PIA + "pia18/pia18436/PIA18436.jpg", SCHENK, dict(border=8, shift=True, saturation=0.4)),
    "dione":     (PIA + "pia18/pia18434/PIA18434.jpg", SCHENK, dict(border=8, shift=True, saturation=0.15, mean=(168, 166, 162))),
    "tethys":    (PIA + "pia18/pia18439/PIA18439.jpg", SCHENK, dict(border=8, shift=True, saturation=0.15, mean=(180, 178, 174))),
    "enceladus": (PIA + "pia18/pia18435/PIA18435.jpg", SCHENK, dict(border=8, shift=True, saturation=0.2, mean=(196, 197, 198))),
    "mimas":     (PIA + "pia18/pia18437/PIA18437.jpg", SCHENK, dict(border=8, shift=True, saturation=0.15, mean=(158, 156, 152))),
    "titania":   (URANUS.format("Titania"), VOYAGER, dict(width=2048, unseen=5, half=True, contrast=0.8, mean=(150, 144, 138))),
    "oberon":    (URANUS.format("Oberon"), VOYAGER, dict(width=2048, unseen=5, half=True, contrast=0.55, mean=(140, 133, 126))),
    "umbriel":   (URANUS.format("Umbriel"), VOYAGER, dict(width=2048, unseen=5, half=True, mean=(112, 111, 108))),
    "ariel":     (URANUS.format("Ariel"), VOYAGER, dict(width=2048, unseen=5, half=True, mean=(162, 157, 151))),
    "miranda":   ("https://upload.wikimedia.org/wikipedia/commons/9/91/Miranda_map.jpg", "Robin Charles Gilbert / NASA (Voyager 2), "
                  "CC BY-SA 4.0", dict(unseen=5, half=True, contrast=0.8, mean=(152, 152, 153))),
    "triton":    ("https://www.lpi.usra.edu/icy_moons/images/tnmap-cyl-KH.jpg", SCHENK.replace("-Caltech/Space Science Institute", ""),
                  dict(border=8, unseen=6, saturation=0.35, mean=(168, 160, 153))),
}
RING_CREDIT = ("NASA/JPL Voyager 2 photopolarimeter (PDS Ring-Moon Systems Node, VG_2801), public domain; the colours of the main "
               "rings after Bjorn Jonsson")
# Colour of the ring bodies at these distances (Mm) from Saturn's centre: C ring, B ring, Cassini Division, A ring.
RING_COLOURS = [(75, 150, 145, 164), (82, 172, 166, 186), (91, 188, 181, 198), (93, 214, 205, 203), (101, 227, 217, 209),
                (107, 232, 224, 218), (117, 241, 234, 232), (118, 200, 198, 222), (122, 222, 220, 240), (123, 231, 225, 233),
                (130, 222, 215, 216), (136, 212, 208, 216)]


def get(url, cache, name):
    path = os.path.join(cache, name) if cache else None
    if path and os.path.exists(path): return open(path, "rb").read()
    data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "space-sim-data-fetch"}), timeout=300).read()
    if path: open(path, "wb").write(data)
    time.sleep(0.3)
    return data


def fillUnseen(x, unseen, half):
    """Fills the unseen parts from their edges: averages of ever larger blocks of seen pixels, coarse to fine.
    `half`: half the globe is unseen and the edge lies in the evening shade, so it fades to the average colour."""
    grown = Image.fromarray((unseen * 255).astype("u1")).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9))   # no small shadows
    if half:
        fade = np.asarray(grown.filter(ImageFilter.MaxFilter(x.shape[1] // 50 | 1)).filter(ImageFilter.GaussianBlur(x.shape[1] // 200)), "f4")[..., None] / 255
        return x + fade * (x[fade[..., 0] == 0].mean(0) - x)
    grown = np.asarray(grown.filter(ImageFilter.MaxFilter(21))) > 0
    weight = 1.0 - np.asarray(Image.fromarray((grown * 255).astype("u1")).filter(ImageFilter.GaussianBlur(8))).astype("f4") / 255
    weight[grown] = 0
    levels = [(x * weight[..., None], weight)]
    while levels[-1][1].shape[0] > 1:
        c, w = levels[-1]
        h, l = w.shape[0] // 2, w.shape[1] // 2
        levels.append((c.reshape(h, 2, l, 2, -1).mean((1, 3)), w.reshape(h, 2, l, 2).mean((1, 3))))
    c, w = levels[-1]
    filled = c / np.maximum(w, 1e-6)[..., None]
    for c, w in reversed(levels[:-1]):
        up = np.stack([np.asarray(Image.fromarray(filled[..., i]).resize((w.shape[1], w.shape[0]), Image.BICUBIC)) for i in range(3)], -1)
        most = np.minimum(w * 4, 1)[..., None]   # a block with a quarter of its pixels seen counts in full
        filled = up + most * (c / np.maximum(w, 1e-6)[..., None] - up)
    return filled


def joinEdges(x):
    """Takes away the step in brightness where the source's left and right edges meet, 15 degrees to each side."""
    n, near = x.shape[1] // 24, x.shape[1] // 512
    step = x[:, -near:].mean(1) - x[:, :near].mean(1)
    smooth = np.hanning(x.shape[0] // 32 + 2)[1:-1]
    pad = len(smooth) // 2
    step = np.stack([np.convolve(np.pad(step[:, i], (pad, len(smooth) - 1 - pad), "edge"), smooth / smooth.sum(), "valid") for i in range(3)], 1)
    fade = (0.5 * np.linspace(1, 0, n, dtype="f4"))[None, :, None]
    x[:, :n] += step[:, None].astype("f4") * fade
    x[:, -n:] -= (step[:, None].astype("f4") * fade)[:, ::-1]


def luminance(x): return (x @ np.array([0.299, 0.587, 0.114], "f4"))[..., None]


def convert(data, width=4096, border=0, line=None, shift=False, unseen=0, half=False, saturation=1.0, contrast=1.0, mean=None):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if border:
        w, h, b = *im.size, border
        for strip, at in (((b, 0, b + 1, h), (0, 0, b, h)), ((w - b - 1, 0, w - b, h), (w - b, 0, w, h)),
                          ((0, b, w, b + 1), (0, 0, w, b)), ((0, h - b - 1, w, h - b), (0, h - b, w, h))):
            im.paste(im.crop(strip).resize((at[2] - at[0], at[3] - at[1])), at)
    if line is not None: im.paste(im.crop((line - 1, 0, line, im.height)), (line, 0))
    im = im.resize((width, width // 2), Image.LANCZOS if im.width != width else Image.NEAREST)
    x = np.array(im, "f4")
    if unseen: x = fillUnseen(x, x.max(-1) < unseen, half)
    joinEdges(x)
    if shift: x = np.roll(x, width // 2, axis=1)
    area = np.cos(np.pi * ((np.arange(width // 2) + 0.5) / (width // 2) - 0.5))[:, None, None]
    average = lambda v: (v * area).sum((0, 1)) / (area.sum() * width)
    if saturation != 1: g = luminance(x); x = g + saturation * (x - g)
    if contrast != 1: x = x + (contrast - 1) * (luminance(x) - average(luminance(x)))
    if mean: x = x * (np.array(mean) / average(x)).astype("f4")
    return Image.fromarray(np.clip(x + 0.5, 0, 255).astype("u1"))


def rings(cache):
    """The strip surface_maps.h describes. Opacity: the light of a star that Voyager 2 saw through the rings, every 5 km."""
    r, _, _, tau = np.loadtxt(io.BytesIO(get(RINGS, cache, "saturn_rings")), delimiter=",", usecols=(0, 1, 2, 3)).T
    stopped = 1 - np.exp(-np.where(tau < 0.03, 0, tau))   # below that it is the measurement's noise
    at = np.linspace(74.51, 140.39, 8192)                 # kRingInner, kRingOuter
    colours = np.array(RING_COLOURS, "f8")
    strip = np.stack([np.interp(at, colours[:, 0], colours[:, i]) for i in (1, 2, 3)] + [255 * np.interp(at, r / 1000, stopped)], 1)
    return Image.fromarray((np.clip(strip, 0, 255) + 0.5).astype("u1")[None], "RGBA")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="only these maps (default: all; the rings are saturn_rings)")
    ap.add_argument("--cache", default=None, help="folder to keep the downloaded files")
    a = ap.parse_args()
    unknown = [n for n in a.names if n not in MAPS and n != "saturn_rings"]
    if unknown: ap.error(f"no map called {', '.join(unknown)}; there are {', '.join(MAPS)}, saturn_rings")
    Image.MAX_IMAGE_PIXELS = None
    if a.cache: os.makedirs(a.cache, exist_ok=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "textures")
    os.makedirs(out, exist_ok=True)
    failed = []
    for name in a.names or [*MAPS, "saturn_rings"]:
        try:
            if name == "saturn_rings": rings(a.cache).save(os.path.join(out, "saturn_rings.png"))
            else:
                url, _, how = MAPS[name]
                convert(get(url, a.cache, name), **how).save(os.path.join(out, name + ".jpg"), quality=92)
            print(name, flush=True)
        except (OSError, ValueError, http.client.HTTPException) as e:   # no connection, or not a picture: the viewer keeps the flat colour
            failed.append(name)
            if a.cache and os.path.exists(os.path.join(a.cache, name)): os.remove(os.path.join(a.cache, name))   # not the same bad answer again
            print(f"{name}: {e}", flush=True)
    with open(os.path.join(out, "SOURCES.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# Surface maps (written by tools/fetch_textures.py)\n\nResized, turned and recoloured by that script. Each keeps the licence of its source:\n\n")
        f.writelines(f"- {name}: {credit}. <{url}>\n" for name, (url, credit, _) in MAPS.items())
        f.write(f"- saturn_rings: {RING_CREDIT}. <{RINGS}>\n")
    if failed: raise SystemExit("not downloaded: " + ", ".join(failed) + " (run again with these names)")


if __name__ == "__main__":
    main()
