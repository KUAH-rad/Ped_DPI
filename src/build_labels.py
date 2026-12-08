"""Caliper -> keypoint labels on the DICOM grid (labels.csv) + cached DICOM arrays (data/cache/*.npy).

Sagittal: height line (more vertical) and AP line, 2 endpoints each. Coronal: TV line, 2 endpoints.
A label is 'clean' when the endpoint distance agrees with the Excel value within TOL mm.
Split is by patient (all studies of a patient in one split), stratified on morphology.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import cv2
import numpy as np
import pandas as pd
from extract_calipers import IMG_DIR, XLSX, read_dcm
from measure_sag import grid_mask as sag_mask, run_length, BAND, TICK_H, TICK_AP

CACHE = IMG_DIR.parent / "cache"
TOL = 1.0
# Case-level exclusions are read from a local file that is NOT part of the repository (it holds patient IDs):
# data/exclusions.csv with columns pid, view (S, C or all), reason (view "all" excludes the patient, e.g. contrast-enhanced).
_EX = IMG_DIR.parent / "exclusions.csv"
_ex = pd.read_csv(_EX, dtype=str) if _EX.exists() else pd.DataFrame(columns=["pid", "view", "reason"])
EXCLUDE_PID = set(_ex.pid[_ex.view == "all"])
EXCLUDE_VIEW = {(p, v) for p, v in zip(_ex.pid, _ex.view) if v != "all"}


def cor_mask(rgb, rows, cols):
    """Same as measure.grid_mask (measure.py runs on import): pooled, closed, specks dropped."""
    m = sag_mask(rgb, rows, cols)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def load_excel_raw():
    df = pd.read_excel(XLSX, sheet_name=0, header=None, skiprows=3)
    df = df.iloc[:, [0, 2, 7, 9, 10, 11, 13]]
    df.columns = ["no", "pid", "study", "height", "ap", "tv", "morph"]
    df = df.dropna(subset=["pid"])
    df["pid"] = df["pid"].astype(int).astype(str)
    txt = df[["height", "ap", "tv"]].astype(str).agg(" ".join, axis=1)
    # The spreadsheet marks exclusions as text in the measurement cells ('tumor', or the local-language word for
    # 'excluded'); all tumor rows are excluded.
    df["excluded"] = txt.str.contains("\uc81c\uc678") | txt.str.lower().str.contains("excluded|tumor")
    df["morph"] = df["morph"].astype(str).str.strip().str.lower().replace("nan", np.nan)
    df["study"] = pd.to_datetime(df["study"], errors="coerce").dt.strftime("%Y%m%d")
    for c in ["height", "ap", "tv"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def line_endpoints(m, tick):
    """Two dominant calipers as (p0, p1) endpoint pairs; end ticks define the ends when found."""
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(float)
    hl = cv2.HoughLines(m * 255, 1, np.pi / 180, threshold=4)
    out = []
    if hl is None:
        return out
    for rho, th in np.asarray(hl).reshape(-1, 2):
        if any(min(abs(th - t), np.pi - abs(th - t)) < np.radians(40) for t, _, _ in out):
            continue
        nrm = np.array([np.cos(th), np.sin(th)]); d = np.array([-np.sin(th), np.cos(th)])
        dist = pts @ nrm - rho; t = pts @ d
        ln, span = run_length(t[np.abs(dist) <= BAND])
        if span is None:
            continue
        t0, t1 = span
        arm = (np.abs(dist) > BAND) & (np.abs(dist) <= tick) & (t >= t0 - 2) & (t <= t1 + 2)
        pos, cnt = np.unique(np.round(t[arm]), return_counts=True)
        pos = pos[cnt >= 2]
        if len(pos) >= 2 and pos[-1] - pos[0] >= 0.5 * ln:
            t0, t1 = pos[0], pos[-1]
        # perpendicular offset: median of on-line pixels (Hough rho is quantised)
        sel = (np.abs(dist) <= BAND) & (t >= t0) & (t <= t1)
        r = rho + (np.median(dist[sel]) if sel.any() else 0)
        out.append((th, r * nrm + t0 * d, r * nrm + t1 * d))
        if len(out) == 2:
            break
    return out


def sag_points(m):
    pair = []
    for tick in (TICK_H, TICK_AP):
        ls = line_endpoints(m, tick)
        if len(ls) < 2:
            return None
        v = [min(t, np.pi - t) for t, _, _ in ls]
        iv = int(np.argmin(v))
        pair.append((ls[iv], ls[1 - iv]))
    (h, _), (_, ap) = pair
    hp = sorted([h[1], h[2]], key=lambda p: p[1])     # top, bottom
    app = sorted([ap[1], ap[2]], key=lambda p: p[0])  # anterior(left), posterior
    return np.array(hp + app)


def cor_points(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 3:
        return None
    p = np.stack([xs, ys], 1).astype(float); c = p.mean(0)
    ax = np.linalg.svd(p - c, full_matrices=False)[2][0]
    pr = (p - c) @ ax
    e = [c + pr.min() * ax, c + pr.max() * ax]
    return np.array(sorted(e, key=lambda q: q[0]))   # right(image left), left


def main():
    CACHE.mkdir(exist_ok=True)
    d = pd.read_csv("caliper_extract.csv", dtype={"pid": str, "date": str, "study_date": str})
    d = d[d.has_dcm & d.has_jpg].copy()
    x = load_excel_raw()
    m = d.merge(x, on="pid", how="left")
    multi = m.pid.map(x.pid.value_counts()).fillna(0) > 1
    m = m[~multi | (m.study.astype(str) == m.study_date.astype(str))].copy()

    rows = []
    for r in m.itertuples():
        a = read_dcm(IMG_DIR / f"{r.stem}.dcm")
        np.save(CACHE / f"{r.stem}.npy", a.astype(np.float32))
        rgb = cv2.cvtColor(cv2.imread(str(IMG_DIR / f"{r.stem}.jpg")), cv2.COLOR_BGR2RGB)
        kp, note = None, ""
        if a.shape != (int(r.rows_), int(r.cols)) or rgb.shape[0] % a.shape[0]:
            note = "grid mismatch"
        elif r.view == "S":
            kp = sag_points(sag_mask(rgb, *a.shape))
        else:
            kp = cor_points(cor_mask(rgb, *a.shape))
        row = dict(stem=r.stem, pid=r.pid, view=r.view, study=r.study_date, rows=a.shape[0], cols=a.shape[1],
                   spacing=r.spacing, series=r.series, vendor=r.vendor, age=r.age, morph=r.morph,
                   height=r.height, ap=r.ap, tv=r.tv, excluded=bool(r.excluded), note=note)
        if kp is not None:
            for i, (px, py) in enumerate(kp):
                row[f"x{i}"], row[f"y{i}"] = px, py
            L = lambda i, j: np.hypot(*(kp[i] - kp[j])) * r.spacing
            if r.view == "S":
                row["h_mm"], row["ap_mm"] = L(0, 1), L(2, 3)
            else:
                row["tv_mm"] = L(0, 1)
        rows.append(row)
    lab = pd.DataFrame(rows)
    lab["err_h"] = lab.h_mm - lab.height
    lab["err_ap"] = lab.ap_mm - lab.ap
    lab["err_tv"] = lab.tv_mm - lab.tv
    excl = lab.excluded | lab.pid.isin(EXCLUDE_PID) | np.array([(p, v) in EXCLUDE_VIEW for p, v in zip(lab.pid, lab.view)])
    lab.loc[lab.pid.isin(EXCLUDE_PID), "note"] = "contrast-enhanced"
    lab["use"] = ~excl
    ok_s = (lab.err_h.abs() < TOL) & (lab.err_ap.abs() < TOL)
    ok_c = lab.err_tv.abs() < TOL
    lab["kp_clean"] = lab.use & np.where(lab.view == "S", ok_s, ok_c)

    # patient-level split, stratified by the patient's first morphology label
    rng = np.random.default_rng(0)
    pm = lab[lab.use].groupby("pid").morph.first().fillna("na")
    split = {}
    for _, g in pm.groupby(pm):
        p = rng.permutation(g.index.values); n = len(p)
        for i, q in enumerate(p):
            split[q] = "test" if i < round(0.15 * n) else "val" if i < round(0.30 * n) else "train"
    lab["split"] = lab.pid.map(split).fillna("excluded")
    lab.to_csv("labels.csv", index=False)

    u = lab[lab.use]
    print("images", len(lab), "| usable", len(u), "| patients", u.pid.nunique(), "| excluded", (~lab.use).sum())
    print("clean keypoints:", u.groupby("view").kp_clean.agg(["sum", "count"]).to_string())
    print(u.drop_duplicates("pid").split.value_counts().to_string())
    print(u[u.view == "S"].drop_duplicates(["pid", "study"]).groupby("split").morph.value_counts().unstack().to_string())


if __name__ == "__main__":
    main()
