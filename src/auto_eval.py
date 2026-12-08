"""Fully automatic pipeline from the whole T1 series (test split): slice selection -> locator -> endpoints / morphology.

Slice-selection methods compared (same downstream main model, seed ensemble):
  radiologist : the slice the radiologist measured on (reference; reproduces test_eval up to series resampling)
  learned     : SliceNet (train_slicesel.py), crop at the median locator centre over the series
  max-length  : rule, slice on which the main model measures the largest height (sagittal) / TV (coronal)
  middle      : the middle slice of the series (naive baseline)
Measurements are compared with the recorded values; paired patient-bootstrap differences vs `radiologist`.
Only patients whose sagittal and coronal series were both content-matched are used.

python auto_eval.py [--split test] [--no-learned]
-> ../runs/eval_auto_{split}/ selection.csv, preds_*.csv, summary.csv, comparisons.csv, eval_auto.xlsx
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_argv = sys.argv; sys.argv = [sys.argv[0], "auto"]
import test_eval as TE  # noqa: E402
sys.argv = _argv
import train_slicesel as SS  # noqa: E402
import geom  # noqa: E402
from train import CROP_MM, KP_PX, LOC_MM, LOC_PX, Net, affine, warp  # noqa: E402

R = HERE.parent / "runs"
P = TE.P
GEO_SD = [2.0, 3.0, 4.0]   # SD (mm) of the coronal prior from the sagittal AP-line midpoint; chosen on validation
METHODS = (["radiologist", "learned", "learned-smooth", "learned-soft"] + [f"learned-geo{g:g}" for g in GEO_SD]
           + ["geo-only", "max-length", "middle"])
SMOOTH_MM = 1.5   # Gaussian smoothing of the selector probabilities along the slice axis (in mm)


def nets():
    loc = Net(1, 4, False, enc="effb0").to(TE.DEV)
    loc.load_state_dict(torch.load(TE.LOC, map_location=TE.DEV, weights_only=True)); loc.eval()
    paths = TE.configs()[TE.MAIN][1]
    kp = {v: [TE.load_2d(q, str(q) + ".pt") for q in paths[v]] for v in "SC"}
    mo = {v: [TE.load_2d(q, str(q) + "_morphbest.pt") for q in paths[v]] for v in "SC"}
    return loc, kp, mo


def locate(loc, img, r):
    M = affine([img.shape[1] / 2, img.shape[0] / 2], r.spacing, LOC_MM * LOC_PX, LOC_PX)
    return TE.to_src(M, LOC_PX, TE.run_net(loc, warp(img, M, LOC_PX))[0])[0]


def measure(kp, mo, img, ctr, r, v):
    M2 = affine(ctr, r.spacing, CROP_MM, KP_PX); x = warp(img, M2, KP_PX)
    pk = TE.to_src(M2, KP_PX, np.mean([TE.run_net(n, x)[0] for n in kp[v]], 0))
    pr = np.mean([TE.run_net(n, x)[1] for n in mo[v]], 0)
    L = lambda a, b: float(np.linalg.norm(pk[a] - pk[b]) * r.spacing)  # noqa: E731
    out = dict(zip(P, pr))
    out.update(dict(h_pred=L(0, 1), ap_pred=L(2, 3), apx=float((pk[2][0] + pk[3][0]) / 2), apy=float((pk[2][1] + pk[3][1]) / 2))
               if v == "S" else dict(tv_pred=L(0, 1)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--no-learned", action="store_true")
    a = ap.parse_args()
    out = R / f"eval_auto_{a.split}"; out.mkdir(exist_ok=True)
    lab = pd.read_csv(HERE / "labels.csv", dtype={"pid": str, "study": str})
    idx = pd.read_csv(HERE.parent / "data" / "series_index.csv")
    idx = idx[(idx.n_slices >= 3) & (pd.to_numeric(idx.ncc_target, errors="coerce") > 0.98)]
    lab = lab[(lab.split == a.split) & lab.stem.isin(idx.stem)]
    both = lab.groupby(["pid", "study"]).view.nunique()
    keep = both[both == 2].index
    lab = lab.set_index(["pid", "study"]).loc[keep].reset_index()
    lab = lab.sort_values(["pid", "study", "view"], ascending=[True, True, False]).reset_index(drop=True)   # sagittal first
    lab = lab[lab.stem.isin(geom.G)]
    sag_pt = {}
    print(f"{a.split}: {lab.pid.nunique()} patients, {len(lab)} series with both views matched", flush=True)
    loc, kp, mo = nets()
    sel = {}
    if not a.no_learned:
        for v in "SC":
            sel[v] = []
            for s in sorted((R / "slicesel").glob(f"slice{v}_r50_s*.pt")):
                m = SS.SliceNet().to(TE.DEV); m.load_state_dict(torch.load(s, map_location=TE.DEV, weights_only=True)); sel[v].append(m.eval())
            print(v, "slice selectors:", len(sel[v]))
    rows, srows = [], []
    for r in lab.itertuples():
        vol, t = SS.load_series(r.stem)
        ctrs = np.array([locate(loc, s, r) for s in vol]); ctr = np.median(ctrs, 0)
        per = [measure(kp, mo, vol[i], locate(loc, vol[i], r), r, r.view) for i in range(len(vol))]
        key = "h_pred" if r.view == "S" else "tv_pred"
        lens = np.array([p[key] for p in per])
        # max-length rule: ignore slices whose locator centre is far (>10 mm) from the series median (off-gland slices)
        ok = np.linalg.norm(ctrs - ctr, axis=1) * r.spacing < 10
        choice = dict(radiologist=t, middle=len(vol) // 2,
                      **{"max-length": int(np.argmax(np.where(ok, lens, -1)))})
        if sel.get(r.view):
            x = SS.stack3(vol, affine(ctr, r.spacing, SS.FOV_MM, SS.PX))
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                pr = np.mean([m(torch.from_numpy(x).to(TE.DEV)).float().softmax(0).cpu().numpy() for m in sel[r.view]], 0)
            choice["learned"] = int(pr.argmax())
            thick = float(np.load(SS.SER / f"{r.stem}.npz")["thick"])
            ks = np.arange(len(pr)); sig = max(SMOOTH_MM / thick, 0.5)
            ps = np.exp(-0.5 * ((ks[:, None] - ks[None]) / sig) ** 2) @ pr; ps /= ps.sum()
            choice["learned-smooth"] = int(ps.argmax())
            soft = {kk: float(sum(w * p[kk] for w, p in zip(ps, per))) for kk in per[0]}
            for k2 in ["geo-only"] + [f"learned-geo{g:g}" for g in GEO_SD]:   # sagittal (and fallback): same as learned-smooth
                choice[k2] = choice["learned-smooth"]
            if r.view == "S":     # gland AP-line midpoint on the automatically selected sagittal slice -> scanner coordinates
                q = per[choice["learned-smooth"]]
                sag_pt[(r.pid, r.study)] = geom.pix_to_world(r.stem, choice["learned-smooth"], q["apx"], q["apy"], r.rows, r.cols)
            elif (r.pid, r.study) in sag_pt:
                jp = geom.world_to_slice(r.stem, sag_pt[(r.pid, r.study)])
                choice["geo-only"] = int(np.clip(round(jp), 0, len(pr) - 1))
                for gs in GEO_SD:
                    pg = ps * np.exp(-0.5 * ((ks - jp) * thick / gs) ** 2)
                    choice[f"learned-geo{gs:g}"] = int(pg.argmax()) if pg.sum() > 1e-12 else choice["learned-smooth"]
        srows.append(dict(stem=r.stem, pid=r.pid, view=r.view, n_slices=len(vol), thick=float(np.load(SS.SER / f"{r.stem}.npz")["thick"]),
                          **{f"sel_{k}": v for k, v in choice.items()}))
        base = dict(stem=r.stem, pid=r.pid, study=r.study, view=r.view, morph=r.morph, vendor=r.vendor,
                    age=r.age, height=r.height, ap=r.ap, tv=r.tv)
        for k, i in choice.items():
            rows.append(dict(method=k, **base, slice=i, **per[i]))
        if "learned" in choice:   # probability-weighted measurement and morphology over all slices
            rows.append(dict(method="learned-soft", **base, slice=float(np.dot(ps, ks)), **soft))
    s = pd.DataFrame(srows); s.to_csv(out / "selection.csv", index=False)
    d = pd.DataFrame(rows)
    preds = {m: d[d.method == m].drop(columns="method").reset_index(drop=True) for m in METHODS if m in set(d.method)}
    for m, p in preds.items():
        p.to_csv(out / f"preds_{m}.csv", index=False)
    summ = []
    for m, p in preds.items():
        e = TE.long_err(p); g = TE.study_morph(p)
        lo, hi = TE.boot(lambda q: q.abs_err.mean(), e)
        row = dict(method=m, n_patients=p.pid.nunique(), mae=e.abs_err.mean(), mae_lo=lo, mae_hi=hi, within_1mm=(e.abs_err < 1).mean() * 100)
        for mm in ["height", "ap", "tv"]:
            q = e[e.meas == mm]; row[f"{mm}_mae"] = q.abs_err.mean(); row[f"{mm}_icc"] = TE.icc_a1(q.pred.values, q.ref.values)
        row.update(morph_f1=f1_score(g.t, g.pred, average="macro"), morph_kappa=cohen_kappa_score(g.t, g.pred))
        for v in "SC":
            q = s[s.view == v]
            if f"sel_{m}" in q:
                err = (q[f"sel_{m}"] - q.sel_radiologist).abs()
                row[f"{v}_exact"] = (err == 0).mean() * 100; row[f"{v}_within1"] = (err <= 1).mean() * 100
        summ.append(row)
    summ = pd.DataFrame(summ)
    comp = TE.compare(preds, [("radiologist", m) for m in METHODS[1:]])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(summ.round(3).to_string(index=False)); print(); print(comp.round(4).to_string(index=False))
    summ.to_csv(out / "summary.csv", index=False); comp.to_csv(out / "comparisons.csv", index=False)
    with pd.ExcelWriter(out / "eval_auto.xlsx") as w:
        for k, v in {"summary": summ, "comparisons": comp, "selection": s}.items():
            v.round(4).to_excel(w, sheet_name=k, index=False)


if __name__ == "__main__":
    main()
