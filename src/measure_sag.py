"""Sagittal caliper v3: two dominant Hough lines, length = longest contiguous run of mask pixels on each line."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import cv2
import numpy as np
import pandas as pd
from extract_calipers import IMG_DIR, load_excel, match_excel, yellow_mask

BAND = 1.5   # px distance from line counted as on-line
TICK_H, TICK_AP = 10, 4  # px half-width of end ticks searched (tuned against Excel)
GAP = 3      # px gap allowed inside one caliper (middle tick, jpeg loss)


def grid_mask(rgb, rows, cols):
    m = yellow_mask(rgb)
    if m.shape != (rows, cols):
        m = cv2.resize(m.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) > 0.02
    m = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)))
    if n > 2:  # drop specks (text anti-aliasing)
        keep = st[1:, cv2.CC_STAT_AREA] >= 0.1 * st[1:, cv2.CC_STAT_AREA].max()
        m = m * np.isin(lab, 1 + np.flatnonzero(keep))
    return m


def run_length(t):
    t = np.sort(np.unique(np.round(t)))
    if len(t) == 0:
        return 0.0, None
    breaks = np.flatnonzero(np.diff(t) > GAP)
    starts = np.r_[0, breaks + 1]; ends = np.r_[breaks, len(t) - 1]
    i = np.argmax(t[ends] - t[starts])
    return t[ends[i]] - t[starts[i]] + 1, (t[starts[i]], t[ends[i]])


def two_lines(m, tick):
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(float)
    hl = cv2.HoughLines(m * 255, 1, np.pi / 180, threshold=4)
    if hl is None:
        return []
    out = []
    for rho, th in np.asarray(hl).reshape(-1, 2):
        if any(min(abs(th - t), np.pi - abs(th - t)) < np.radians(40) for _, t, _, _ in out):
            continue
        nrm = np.array([np.cos(th), np.sin(th)]); d = np.array([-np.sin(th), np.cos(th)])
        dist = pts @ nrm - rho
        t = pts @ d
        on = np.abs(dist) <= BAND
        ln, span = run_length(t[on])
        if span is not None:
            # end ticks: perpendicular arms; length = distance between outermost tick positions
            arm = (np.abs(dist) > BAND) & (np.abs(dist) <= tick) & (t >= span[0] - 2) & (t <= span[1] + 2)
            pos, cnt = np.unique(np.round(t[arm]), return_counts=True)
            pos = pos[cnt >= 2]
            if len(pos) >= 2 and pos[-1] - pos[0] >= 0.5 * ln:
                ln = pos[-1] - pos[0]
        out.append((rho, th, ln, span))
        if len(out) == 2:
            break
    return out


if __name__ == "__main__":
    d = pd.read_csv("caliper_extract.csv", dtype={"pid": str, "date": str, "study_date": str})
    d = d[d.has_dcm & d.has_jpg & (d.view == "S")].copy()
    res = []
    for r in d.itertuples():
        rgb = cv2.cvtColor(cv2.imread(str(IMG_DIR / f"{r.stem}.jpg")), cv2.COLOR_BGR2RGB)
        if rgb.shape[0] % int(r.rows_):
            res.append((np.nan, np.nan, np.nan, np.nan)); continue
        m = grid_mask(rgb, int(r.rows_), int(r.cols))
        pair = []
        for tick in (TICK_H, TICK_AP):
            ls = two_lines(m, tick) + [(np.nan, np.nan, np.nan, None)] * 2
            # height = the more vertical caliper (theta near 0/pi -> line vertical)
            v = [min(t, np.pi - t) if not np.isnan(t) else np.nan for _, t, _, _ in ls[:2]]
            iv = int(np.nanargmin(v)) if not all(np.isnan(v)) else 0
            pair.append((ls[iv], ls[1 - iv]))
        (h, _), (_, ap) = pair
        res.append((h[2], ap[2], np.degrees(h[1]), np.degrees(ap[1])))
    d[["h_px", "ap_px", "h_th", "ap_th"]] = res
    d["h_mm"], d["ap_mm"] = d.h_px * d.spacing, d.ap_px * d.spacing
    x = load_excel(); x.loc[x.ap > 30, "ap"] = np.nan
    s = match_excel(d, x)
    s["err_h"], s["err_ap"] = s.h_mm - s.height, s.ap_mm - s.ap
    for n, col in [("height", "err_h"), ("AP", "err_ap")]:
        e = s[col].dropna(); a = e.abs()
        print(f"SAG {n}: n={len(e)} bias={e.median():+.2f} |err| med={a.median():.2f}  <0.5 {100*(a<0.5).mean():.0f}%  <1 {100*(a<1).mean():.0f}%  <2 {100*(a<2).mean():.0f}%  >2: {(a>2).sum()}")
    s.to_csv("measure_sag.csv", index=False)
