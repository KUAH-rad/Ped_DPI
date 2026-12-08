"""End-to-end evaluation of every compared configuration on one split (val for checking, test once).

Pipeline per image: locator (runs/exp/loc_effb0_s0.pt) on the whole slice -> crop at the predicted centre ->
endpoint model(s) -> lengths in mm vs the recorded (Excel) values. Morphology: one decision per examination
(mean of sagittal + coronal probabilities). Seeds are ensembled (mean of normalised coordinates / probabilities).
Measurement uses the endpoint-best checkpoint ({tag}.pt), morphology the morphology-best one
({tag}_morphbest.pt) when it exists. 2.5D BrainSegFounder models use the same predicted centre on their slab.

python test_eval.py val|test
-> ../runs/eval_{split}/ preds_*.csv, summary.csv, comparisons.csv, subgroups.csv, morph_confusion.csv,
   ../figures_paper/Fig9_bland_altman_{split}.png
No patient names are read or written.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402
import train25d as T25  # noqa: E402
from train import CROP_MM, DEV, KP_PX, LOC_MM, LOC_PX, MORPH, Net, affine, dsnt, kps, load, warp  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
R = HERE.parent / "runs"
OUT = R / f"eval_{SPLIT}"; OUT.mkdir(exist_ok=True)
FIG = HERE.parent / "figures_paper"
P = [f"p_{m}" for m in MORPH]
rng = np.random.default_rng(0)
MAIN = "ResNet50 + morph balance (w0.3) + report"
LOC = R / "exp" / "loc_effb0_s0.pt"


def configs():
    """name -> (kind, {view: [tag paths without suffix]}). Main model fixed in advance from val."""
    e, e2, b = R / "exp", R / "exp2", R / "exp_bsf"
    two = lambda d, f: {v: [d / f.format(v=v, s=s) for s in (0, 1)] for v in "SC"}
    c = {MAIN: ("2d", two(e2, "kp{v}_r50_s{s}_mw0.3bal_rep0.1"))}
    for nm, t in [("EfficientNet-B0 fine-tune", "effb0"), ("EfficientNet-B0 frozen", "effb0_frz"), ("ResNet50 fine-tune", "r50"),
                  ("DINOv3 ViT-S fine-tune", "dino"), ("DINOv3 ViT-S frozen", "dino_frz"), ("RAD-DINO frozen", "raddino_frz")]:
        c[f"[enc] {nm}"] = ("2d", two(e, "kp{v}_" + t + "_s{s}"))
    for enc, en in [("r50", "ResNet50"), ("dino", "DINOv3")]:
        for w in ("0.3", "1"):
            c[f"[morph] {en} w{w} + balanced"] = ("2d", two(e2, "kp{v}_" + enc + "_s{s}_mw" + w + "bal"))
    for f in (10, 25, 50):
        c[f"[label] caliper {f}%"] = ("2d", two(e2, "kp{v}_r50_s{s}_frac" + str(f)))
        c[f"[label] caliper {f}% + report"] = ("2d", two(e2, "kp{v}_r50_s{s}_frac" + str(f) + "_rep0.1"))
    c["[label] caliper 100% + report"] = ("2d", two(e2, "kp{v}_r50_s{s}_rep0.1"))
    for nm, t in [("BSF pretrained fine-tune", "pre"), ("BSF pretrained frozen", "frz"), ("BSF random init", "scratch"),
                  ("BSF pretrained, centre slice only", "pre_centre"), ("BSF pretrained, 0.125 mm/px", "pre_px256")]:
        c[f"[2.5D] {nm}"] = ("25d", {v: [b / f"kp{v}_bsf_{t}_s0"] for v in "SC"})
    return c


# ------------------------------------------------------------------ models
def load_2d(p, ckpt):
    js = json.load(open(str(p) + ".json"))
    k = 4 if js.get("view", "S") == "S" else 2
    m = Net(k, 2, True, enc=js.get("enc", "effb0"), report=js.get("report_w", 0) > 0).to(DEV)
    m.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True)); return m.eval()


def load_25d(p):
    js = json.load(open(str(p) + ".json"))
    m = T25.Net25(4 if js["view"] == "S" else 2, "scratch", freeze=False).to(DEV)
    m.load_state_dict(torch.load(str(p) + ".pt", map_location=DEV, weights_only=True)); return m.eval(), js


@torch.no_grad()
def run_net(m, x):
    with torch.autocast("cuda", torch.bfloat16):
        hm, logit = m(torch.from_numpy(np.ascontiguousarray(x))[None, None].to(DEV))
    _, c = dsnt(hm)
    return c[0].float().cpu().numpy(), (None if logit is None else logit.float().softmax(-1)[0].cpu().numpy())


def to_src(M, n, c):
    p = (c + 1) / 2 * n
    return (p - M[:, 2]) @ np.linalg.inv(M[:, :2]).T


def slab_input(vol, z, M, px, centre):
    sl = np.stack([cv2.warpAffine(s, M, (px, px), flags=cv2.INTER_AREA, borderValue=0) for s in vol])
    x = np.zeros((T25.D, px, px), np.float32)
    if centre:
        x[:] = sl[int(np.argmin(np.abs(z)))]; return x
    for j, zz in enumerate(T25.Z):
        if zz < z[0] or zz > z[-1]:
            continue
        t = np.searchsorted(z, zz); t0 = max(t - 1, 0); t1 = min(t, len(z) - 1)
        w = 0 if t1 == t0 else (zz - z[t0]) / (z[t1] - z[t0])
        x[j] = (1 - w) * sl[t0] + w * sl[t1]
    return x


# ------------------------------------------------------------------ prediction
def predict_all(lab, imgs, cfgs):
    loc = Net(1, 4, False, enc="effb0").to(DEV)
    loc.load_state_dict(torch.load(LOC, map_location=DEV, weights_only=True)); loc.eval()
    base, ctrs = [], {}
    for i, r in lab.iterrows():
        img, k = imgs[r.stem], kps(r)
        M = affine([r.cols / 2, r.rows / 2], r.spacing, LOC_MM * LOC_PX, LOC_PX)
        c, _ = run_net(loc, warp(img, M, LOC_PX))
        ctr = to_src(M, LOC_PX, c)[0]; ctrs[r.stem] = ctr
        lo, hi = k.min(0), k.max(0)
        base.append(dict(stem=r.stem, pid=r.pid, study=r.study, view=r.view, morph=r.morph, kp_clean=r.kp_clean,
                         vendor=r.vendor, age=r.age, height=r.height, ap=r.ap, tv=r.tv,
                         ctr_err_mm=np.linalg.norm(ctr - k.mean(0)) * r.spacing,
                         in_box=bool(np.all(ctr >= lo - 2 / r.spacing) & np.all(ctr <= hi + 2 / r.spacing))))
    base = pd.DataFrame(base)
    base.to_csv(OUT / "detection.csv", index=False)
    slabs = None
    preds = {}
    for name, (kind, paths) in cfgs.items():
        if not all(Path(str(p) + ".pt").exists() for ps in paths.values() for p in ps):
            print("skip (missing checkpoint):", name); continue
        rows = []
        for v in "SC":
            sub = lab[lab.view == v]
            if kind == "2d":
                kp_nets = [load_2d(p, str(p) + ".pt") for p in paths[v]]
                mo_nets = [load_2d(p, str(p) + "_morphbest.pt") if Path(str(p) + "_morphbest.pt").exists() else n
                           for p, n in zip(paths[v], kp_nets)]
            else:
                if slabs is None:
                    slabs = T25.load_slabs(lab)
                kp_nets = [load_25d(p) for p in paths[v]]
            for _, r in sub.iterrows():
                M2 = affine(ctrs[r.stem], r.spacing, CROP_MM, KP_PX)
                if kind == "2d":
                    x = warp(imgs[r.stem], M2, KP_PX)
                    cs = [run_net(n, x)[0] for n in kp_nets]; ps = [run_net(n, x)[1] for n in mo_nets]
                    pk = to_src(M2, KP_PX, np.mean(cs, 0))
                else:
                    if r.stem not in slabs:
                        continue
                    cs, ps = [], []
                    for n, js in kp_nets:
                        px = js.get("px", 128); M3 = affine(ctrs[r.stem], r.spacing, CROP_MM, px)
                        c3, p3 = run_net(n, slab_input(*slabs[r.stem], M3, px, js.get("centre", False)))
                        cs.append(to_src(M3, px, c3)); ps.append(p3)
                    pk = np.mean(cs, 0)
                L = lambda a, b: np.linalg.norm(pk[a] - pk[b]) * r.spacing
                row = dict(stem=r.stem, **{q: p for q, p in zip(P, np.mean(ps, 0))},
                           kp_err_mm=np.linalg.norm(pk - kps(r), axis=1).mean() * r.spacing)
                if v == "S":
                    row.update(h_pred=L(0, 1), ap_pred=L(2, 3))
                else:
                    row.update(tv_pred=L(0, 1))
                rows.append(row)
            del kp_nets; torch.cuda.empty_cache()
        d = base.merge(pd.DataFrame(rows), on="stem")
        d.to_csv(OUT / f"preds_{name.replace(' ', '_').replace('/', '-').replace('%', 'pct')}.csv", index=False)
        preds[name] = d
        print("done", name, len(d))
    return base, preds


# ------------------------------------------------------------------ metrics
def long_err(d):
    out = []
    for m in ["height", "ap", "tv"]:
        pc = {"height": "h_pred", "ap": "ap_pred", "tv": "tv_pred"}[m]
        if pc not in d:
            continue
        e = d[["pid", "stem", pc, m, "vendor", "age", "study"]].dropna(subset=[pc, m])
        e = e[e[m] < 40]
        out.append(pd.DataFrame(dict(pid=e.pid, stem=e.stem, meas=m, pred=e[pc], ref=e[m], vendor=e.vendor.astype(str).str.split().str[0].str.capitalize(), age=e.age, study=e.study)))
    e = pd.concat(out); e["err"] = e.pred - e.ref; e["abs_err"] = e.err.abs()
    return e


def icc_a1(x, y):
    """ICC(2,1), absolute agreement, two raters."""
    Y = np.c_[x, y]; n, k = Y.shape; gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def study_morph(d):
    g = d.groupby(["pid", "study"]).agg(morph=("morph", "first"), **{q: (q, "mean") for q in P}).reset_index()
    g = g[g.morph.isin(MORPH)]
    g["t"] = g.morph.map(MORPH.index); g["pred"] = g[P].values.argmax(1)
    return g


def boot(fn, df, n=2000):
    pids = df.pid.unique(); idx = {p: np.where(df.pid.values == p)[0] for p in pids}
    v = [fn(df.iloc[np.concatenate([idx[p] for p in rng.choice(pids, len(pids))])]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def summarise(preds, base):
    rows = []
    for name, d in preds.items():
        e = long_err(d); g = study_morph(d)
        r = dict(config=name, n_images=d.stem.nunique(), n_patients=d.pid.nunique(), mae_all=e.abs_err.mean())
        r["mae_ci_low"], r["mae_ci_high"] = boot(lambda s: s.abs_err.mean(), e)
        r["within_1mm"] = (e.abs_err < 1).mean() * 100
        for m in ["height", "ap", "tv"]:
            q = e[e.meas == m]
            r[f"{m}_mae"] = q.abs_err.mean(); r[f"{m}_bias"] = q.err.mean()
            r[f"{m}_loa_low"] = q.err.mean() - 1.96 * q.err.std(); r[f"{m}_loa_high"] = q.err.mean() + 1.96 * q.err.std()
            r[f"{m}_icc"] = icc_a1(q.pred.values, q.ref.values); r[f"{m}_1mm"] = (q.abs_err < 1).mean() * 100
        r["morph_n"] = len(g); r["morph_acc"] = (g.pred == g.t).mean(); r["morph_f1"] = f1_score(g.t, g.pred, average="macro")
        r["morph_f1_ci_low"], r["morph_f1_ci_high"] = boot(lambda s: f1_score(s.t, s.pred, average="macro"), g)
        r["morph_kappa"] = cohen_kappa_score(g.t, g.pred)
        rows.append(r)
    s = pd.DataFrame(rows)
    det = dict(n_images=len(base), centre_err_median=base.ctr_err_mm.median(), centre_err_p95=base.ctr_err_mm.quantile(.95),
               centre_err_max=base.ctr_err_mm.max(), detection_rate=base.in_box.mean() * 100)
    return s, det


def compare(preds, pairs):
    from scipy.stats import binomtest
    rows = []
    for a, b in pairs:
        if a not in preds or b not in preds:
            continue
        ea, eb = long_err(preds[a]), long_err(preds[b])
        m = ea.merge(eb, on=["pid", "stem", "meas"], suffixes=("_a", "_b"))
        m["d"] = m.abs_err_b - m.abs_err_a
        lo, hi = boot(lambda s: s.d.mean(), m)
        ga, gb = study_morph(preds[a]), study_morph(preds[b])
        g = ga.merge(gb, on=["pid", "study"], suffixes=("_a", "_b"))
        f = lambda s: f1_score(s.t_b, s.pred_b, average="macro") - f1_score(s.t_a, s.pred_a, average="macro")
        flo, fhi = boot(f, g)
        ca, cb = g.pred_a == g.t_a, g.pred_b == g.t_b
        b01, b10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
        rows.append(dict(b=b, minus_a=a, mae_diff=m.d.mean(), mae_ci_low=lo, mae_ci_high=hi, n_meas=len(m),
                         f1_diff=f(g), f1_ci_low=flo, f1_ci_high=fhi, only_b_correct=b01, only_a_correct=b10,
                         mcnemar_p=binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0))
    return pd.DataFrame(rows)


def subgroups(d):
    e = long_err(d)
    e["year"] = pd.cut(e.study.str[:4].astype(int), [2003, 2014, 2019, 2026], labels=["2004–2014", "2015–2019", "2020–2026"])
    age = pd.to_numeric(e.age.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    e["age_group"] = pd.cut(age, [-1, 7, 10, 13, 18], labels=["≤7", "8–10", "11–13", "14–18"])
    rows = []
    for col in ["vendor", "year", "age_group"]:
        for k, q in e.groupby(col, observed=True):
            rows.append(dict(factor=col, level=str(k), n_meas=len(q), n_patients=q.pid.nunique(), mae=q.abs_err.mean(),
                             bias=q.err.mean(), within_1mm=(q.abs_err < 1).mean() * 100))
    return pd.DataFrame(rows)


def fig_ba(d):
    e = long_err(d)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, m, nm in zip(axes, ["height", "ap", "tv"], ["Height", "AP diameter", "TV diameter"]):
        q = e[e.meas == m]; mean = (q.pred + q.ref) / 2; b, sd = q.err.mean(), q.err.std()
        ax.scatter(mean, q.err, s=8, c="#2a78d6", alpha=0.55, lw=0)
        for y, ls in [(b, "-"), (b - 1.96 * sd, "--"), (b + 1.96 * sd, "--")]:
            ax.axhline(y, color="#52514e", lw=1, ls=ls)
        ax.text(0.98, 0.95, f"bias {b:+.2f}\nLoA {b - 1.96 * sd:+.2f} to {b + 1.96 * sd:+.2f} mm", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color="#52514e")
        ax.set_title(nm, loc="left", fontweight="bold"); ax.set_xlabel("Mean of AI and radiologist (mm)")
    axes[0].set_ylabel("AI − radiologist (mm)")
    fig.tight_layout(); fig.savefig(FIG / f"Fig9_bland_altman_{SPLIT}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    lab, imgs = load()
    lab = lab[lab.split == SPLIT].reset_index(drop=True)
    print(f"{SPLIT}: {len(lab)} images, {lab.pid.nunique()} patients")
    base, preds = predict_all(lab, imgs, configs())
    s, det = summarise(preds, base)
    pairs = [("[enc] ResNet50 fine-tune", MAIN), ("[enc] ResNet50 fine-tune", "[morph] ResNet50 w0.3 + balanced"),
             ("[morph] ResNet50 w0.3 + balanced", MAIN), ("[enc] DINOv3 ViT-S fine-tune", "[morph] DINOv3 w0.3 + balanced"),
             ("[enc] ResNet50 fine-tune", "[enc] EfficientNet-B0 fine-tune"), ("[enc] ResNet50 fine-tune", "[enc] DINOv3 ViT-S fine-tune"),
             ("[enc] ResNet50 fine-tune", "[enc] RAD-DINO frozen"), ("[enc] DINOv3 ViT-S fine-tune", "[enc] DINOv3 ViT-S frozen")]
    pairs += [(f"[label] caliper {f}%", f"[label] caliper {f}% + report") for f in (10, 25, 50)]
    pairs += [("[enc] ResNet50 fine-tune", "[label] caliper 100% + report")]
    pairs += [("[enc] ResNet50 fine-tune", f"[label] caliper {f}%") for f in (10, 25, 50)]
    pairs += [("[2.5D] BSF random init", "[2.5D] BSF pretrained fine-tune"), ("[enc] ResNet50 fine-tune", "[2.5D] BSF pretrained fine-tune"),
              ("[2.5D] BSF pretrained fine-tune", "[2.5D] BSF pretrained, centre slice only"),
              ("[2.5D] BSF pretrained fine-tune", "[2.5D] BSF pretrained, 0.125 mm/px"),
              ("[enc] ResNet50 fine-tune", "[2.5D] BSF pretrained, 0.125 mm/px")]
    c = compare(preds, pairs)
    sub = subgroups(preds[MAIN]) if MAIN in preds else pd.DataFrame()
    cm = pd.DataFrame()
    if MAIN in preds:
        g = study_morph(preds[MAIN])
        cm = pd.DataFrame(confusion_matrix(g.t, g.pred, labels=[0, 1, 2]), index=[f"true {m}" for m in MORPH],
                          columns=[f"pred {m}" for m in MORPH]).reset_index()
        fig_ba(preds[MAIN])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\ndetection:", {k: round(v, 3) for k, v in det.items()})
    print(s[["config", "n_images", "mae_all", "mae_ci_low", "mae_ci_high", "within_1mm", "height_mae", "ap_mae", "tv_mae",
             "height_icc", "ap_icc", "tv_icc", "morph_acc", "morph_f1", "morph_kappa"]].round(3).to_string(index=False))
    print(); print(c.round(4).to_string(index=False)); print(); print(sub.round(3).to_string(index=False)); print(cm.to_string(index=False))
    s.to_csv(OUT / "summary.csv", index=False); c.to_csv(OUT / "comparisons.csv", index=False)
    sub.to_csv(OUT / "subgroups.csv", index=False); cm.to_csv(OUT / "morph_confusion.csv", index=False)
    pd.DataFrame([det]).to_csv(OUT / "detection_summary.csv", index=False)
    with pd.ExcelWriter(OUT / f"eval_{SPLIT}.xlsx", engine="openpyxl") as w:
        for nm, t in [("summary", s), ("detection", pd.DataFrame([det])), ("comparisons", c), ("subgroups", sub), ("morph_confusion", cm)]:
            t.round(4).to_excel(w, sheet_name=nm, index=False)


if __name__ == "__main__":
    main()
