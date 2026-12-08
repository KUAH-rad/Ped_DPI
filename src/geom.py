"""Map points between the cached (oriented, resized) series slices and scanner coordinates (see build_geom.py)."""
import json
from pathlib import Path

import numpy as np

G = json.load(open(Path(__file__).resolve().parent.parent / "data" / "series_geom.json"))


def _frame(g):
    D = np.array(g["direction"]); n = int(round(len(D) ** 0.5))
    return np.array(g["origin"]), np.array(g["spacing"]), D.reshape(n, n)[:3, :3]


def pix_to_world(stem, i, x, y, H, W):
    """Pixel (x, y) on cached slice i (grid H x W) -> scanner point (mm)."""
    g = G[stem]; arr = g["size"][::-1]                  # array order (z, y, x)
    rest = [k for k in range(3) if k != g["axis"]]
    a, b = arr[rest[0]], arr[rest[1]]                   # 2D shape before rot90
    oh, ow = (a, b) if g["rot90"] % 2 == 0 else (b, a)  # oriented shape before resize
    r, c = (y + 0.5) * oh / H - 0.5, (x + 0.5) * ow / W - 0.5
    if g["flip"]:
        c = ow - 1 - c
    sh = (oh, ow)
    for _ in range(g["rot90"] % 4):                     # undo np.rot90 one step at a time
        r, c = c, sh[0] - 1 - r; sh = (sh[1], sh[0])
    idx = np.zeros(3); idx[g["axis"]] = i; idx[rest[0]] = r; idx[rest[1]] = c   # array order
    o, s, D = _frame(g)
    return o + D @ (s * idx[::-1])


def world_to_slice(stem, P):
    """Continuous slice index (along the cached slice axis) of scanner point P."""
    g = G[stem]; o, s, D = _frame(g)
    idx = np.linalg.solve(D, np.asarray(P) - o) / s     # (x, y, z) index
    return float(idx[::-1][g["axis"]])
