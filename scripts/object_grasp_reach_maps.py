"""M1: reach maps from the eval dumps -> numbers on stdout + an HTML fragment of SVG heat maps."""
import sys

import numpy as np

D = sys.argv[1]
NAMES = {"object": "Box", "object_cyl": "Upright cylinder", "object_ball": "Ball",
         "object_roll": "Cylinder on its side", "object_bar": "Bar, 6 cm"}
XE = np.arange(0.03, 0.2501, 0.02)      # ahead, 11 bins
YE = np.arange(-0.12, 0.1201, 0.02)     # left, 12 bins
C = 26                                  # cell px


def grid(x, y, ok):
    n = np.zeros((len(XE) - 1, len(YE) - 1))
    k = np.zeros_like(n)
    ix = np.clip(np.digitize(x, XE) - 1, 0, n.shape[0] - 1)
    iy = np.clip(np.digitize(y, YE) - 1, 0, n.shape[1] - 1)
    np.add.at(n, (ix, iy), 1)
    np.add.at(k, (ix, iy), ok)
    return k, n


def svg(k, n, title, sub, bad=False):
    """Robot at the bottom looking up: x ahead = up, y left = left."""
    nx, ny = n.shape
    w, h = ny * C + 58, nx * C + 58
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}: success by object position">',
         f'<text x="40" y="14" class="mt">{title}</text><text x="40" y="29" class="ms2">{sub}</text>']
    for i in range(nx):
        for j in range(ny):
            r = k[i, j] / max(n[i, j], 1)
            x0 = 40 + (ny - 1 - j) * C          # +y (left) drawn on the left
            y0 = 36 + (nx - 1 - i) * C
            o.append(f'<rect x="{x0}" y="{y0}" width="{C-2}" height="{C-2}" rx="3" class="{'cell bad' if bad else 'cell'}" '
                     f'fill-opacity="{0.06 + 0.94 * r:.2f}"><title>{XE[i]*100:.0f}-{XE[i+1]*100:.0f} cm ahead, '
                     f'{YE[j]*100:+.0f} to {YE[j+1]*100:+.0f} cm left: {int(k[i,j])} of {int(n[i,j])} ({r:.0%})</title></rect>')
            if r >= 0.9 and not bad:
                o.append(f'<circle cx="{x0 + C/2 - 1}" cy="{y0 + C/2 - 1}" r="2.2" class="dot"/>')
    for i in range(0, nx + 1, 2):
        o.append(f'<text x="34" y="{36 + (nx - i) * C + 3}" class="ax" text-anchor="end">{XE[i]*100:.0f}</text>')
    for j in range(0, ny + 1, 3):
        o.append(f'<text x="{40 + (ny - j) * C - 1}" y="{36 + nx * C + 13}" class="ax" text-anchor="middle">{YE[j]*100:+.0f}</text>')
    o.append('</svg>')
    return "\n".join(o)


out = []
fell = []
print("shape, cells >=90% held+standing, bounding box of those cells, in-box rate")
for key, name in NAMES.items():
    d = np.load(f"{D}/reach_{key}.npz")
    x, y = d["true"][:, 0], d["true"][:, 1]
    k, n = grid(x, y, d["standing"])
    kf, _ = grid(x, y, d["fell"])
    r = k / np.maximum(n, 1)
    good = r >= 0.9
    ii, jj = np.where(good)
    box = (XE[ii.min()], XE[ii.max() + 1], YE[jj.min()], YE[jj.max() + 1]) if good.any() else None
    # the user's box candidate: x 0.07-0.15, |y| <= 0.04
    for bx in ((0.07, 0.13, 0.03), (0.07, 0.15, 0.04), (0.05, 0.17, 0.06)):
        m = (x >= bx[0]) & (x <= bx[1]) & (np.abs(y) <= bx[2])
        print(f"  {name:22s} x {bx[0]:.2f}-{bx[1]:.2f} |y|<={bx[2]:.2f}: held+standing {d['standing'][m].mean():.0%} "
              f"held {d['held'][m].mean():.0%} fell {d['fell'][m].mean():.0%} (n={m.sum()})")
    print(f"{name}: {good.sum()} cells >= 90%, box {box}")
    for i in range(r.shape[0] - 1, -1, -1):
        print("   ", f"{XE[i]*100:4.0f}", " ".join(f"{int(v*100):3d}" for v in r[i, ::-1]), "   fell",
              " ".join(f"{int(v*100):3d}" for v in (kf / np.maximum(n, 1))[i, ::-1]))
    out.append(svg(k, n, name, "held and standing"))
    if key in ("object_cyl", "object_bar"):
        fell.append(svg(kf, n, name, "fell", bad=True))

# B: told wrong
d = np.load(f"{D}/told_wrong.npz")
err = d["told"] - d["true"]
mag = np.hypot(err[:, 0], err[:, 1])
print("\nposition told wrong (all shapes, object in the trained range):")
rows = []
for a, b in ((0, .01), (.01, .02), (.02, .03), (.03, .04), (.04, .05), (.05, .06), (.06, .09)):
    m = (mag >= a) & (mag < b)
    rows.append((a, b, m.sum(), d["standing"][m].mean(), d["held"][m].mean(), d["fell"][m].mean()))
    print(f"  error {a*100:.0f}-{b*100:.0f} cm: n={m.sum():4d} held+standing {rows[-1][3]:.0%} held {rows[-1][4]:.0%} fell {rows[-1][5]:.0%}")
# by direction of the error (told too far / too near / sideways), |err| 3-6 cm
m = (mag >= .03)
for nm, sel in (("told too far (object nearer)", err[:, 0] > .03), ("told too near (object farther)", err[:, 0] < -.03),
                ("told sideways", np.abs(err[:, 1]) > .03)):
    s_ = sel
    print(f"  {nm}: n={s_.sum()} held+standing {d['standing'][s_].mean():.0%} fell {d['fell'][s_].mean():.0%}")
compact = np.isin(d["shape"], [0, 1, 3])
for a, b in ((0, .02), (.02, .04), (.04, .09)):
    m = (mag >= a) & (mag < b) & compact
    print(f"  compact shapes, error {a*100:.0f}-{b*100:.0f} cm: held+standing {d['standing'][m].mean():.0%} fell {d['fell'][m].mean():.0%} n={m.sum()}")
print("shapes order", d["shapes"])
open(f"{D}/maps.html", "w").write('<div class="maps">\n' + "\n".join(f"<figure>{s}</figure>" for s in out + fell) + "\n</div>\n")
