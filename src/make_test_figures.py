"""Manuscript figures and Table 1 from the TEST set (run after test_eval.py test).

Fig5_encoders_test.png      encoder / foundation-model comparison (MAE with patient-bootstrap CI, morphology F1)
Fig6_label_efficiency_test.png  caliper-label fraction x report labels
Fig7_examples_test.png      test examples (typical and largest errors), main model, fully automatic pipeline
Table1_characteristics.csv/.xlsx  patient characteristics by split
No patient names are read or written; example panels carry no identifiers.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], "test"]
ROOT = HERE.parent
FIG = ROOT / "figures_paper"
EV = ROOT / "runs" / "eval_test"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})
S = pd.read_csv(EV / "summary.csv").set_index("config")
MAIN = "ResNet50 + morph balance (w0.3) + report"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); print("saved", name)


def fig5():
    rows = [(MAIN, "Main model: ResNet50 + balanced morphology + report", "2D, natural-image", False),
            ("[enc] ResNet50 fine-tune", "ResNet50 (ImageNet)", "2D, natural-image", False),
            ("[enc] DINOv3 ViT-S fine-tune", "DINOv3 ViT-S (natural images, SSL)", "2D, natural-image", False),
            ("[enc] DINOv3 ViT-S frozen", "DINOv3 ViT-S, frozen", "2D, natural-image", True),
            ("[enc] EfficientNet-B0 fine-tune", "EfficientNet-B0 (ImageNet)", "2D, natural-image", False),
            ("[enc] EfficientNet-B0 frozen", "EfficientNet-B0, frozen", "2D, natural-image", True),
            ("[enc] RAD-DINO frozen", "RAD-DINO ViT-B (chest radiographs), frozen", "2D, chest radiograph FM", True),
            ("[2.5D] BSF pretrained, centre slice only", "BrainSegFounder, measurement slice*", "Brain MRI FM", False),
            ("[2.5D] BSF pretrained, 0.125 mm/px", "BrainSegFounder, slab, 0.125 mm/px*", "Brain MRI FM", False),
            ("[2.5D] BSF random init", "BrainSegFounder architecture, random init, slab*", "Brain MRI FM", False),
            ("[2.5D] BSF pretrained fine-tune", "BrainSegFounder, slab*", "Brain MRI FM", False),
            ("[2.5D] BSF pretrained frozen", "BrainSegFounder, slab, frozen*", "Brain MRI FM", True)]
    col = {"2D, natural-image": BLUE, "2D, chest radiograph FM": AQUA, "Brain MRI FM": ORANGE}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.08))
    y = np.arange(len(rows))
    for i, (k, nm, grp, frz) in enumerate(rows):
        r = S.loc[k]; c = col[grp]
        axs[0].plot([r.mae_ci_low, r.mae_ci_high], [i, i], color=MUTED, lw=1.2, zorder=2)
        axs[0].scatter(r.mae_all, i, s=46, color="white" if frz else c, edgecolor=c, lw=1.6, zorder=3)
        axs[0].text(r.mae_ci_high + 0.015, i, f"{r.mae_all:.2f}", va="center", fontsize=7.5, color=INK2)
        if k.startswith("[2.5D]"):
            axs[1].text(0.02, i, "no morphology head", va="center", fontsize=7, color=MUTED)
        else:
            axs[1].plot([r.morph_f1_ci_low, r.morph_f1_ci_high], [i, i], color=MUTED, lw=1.2, zorder=2)
            axs[1].scatter(r.morph_f1, i, s=46, color="white" if frz else c, edgecolor=c, lw=1.6, zorder=3)
            axs[1].text(r.morph_f1_ci_high + 0.015, i, f"{r.morph_f1:.2f}", va="center", fontsize=7.5, color=INK2)
    axs[0].axvline(S.loc[MAIN].mae_all, color=BLUE, lw=0.8, ls=":")
    axs[0].set_yticks(y, [r[1] for r in rows]); axs[0].invert_yaxis()
    for ax in axs:
        ax.grid(axis="y", visible=False)
    axs[0].set_xlim(0.4, 1.12); axs[1].set_xlim(0, 0.95)
    axs[0].set_xlabel("MAE vs recorded value (mm), height/AP/TV pooled"); axs[0].set_title("a  Measurement", loc="left")
    axs[1].set_xlabel("Morphology macro F1 (examination level)"); axs[1].set_title("b  Morphology", loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=g) for g, c in col.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=7, label="frozen encoder"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.06), fontsize=7.5)
    fig.text(0.0, -0.1, "Test set, fully automatic pipeline (208 images, 104 patients). Whiskers: 95% CI, 2,000 patient-level bootstrap "
             "resamples.\n*197 images (99 patients) with a matched 3D series.", fontsize=7, color=MUTED)
    save(fig, "Fig5_encoders_test")


def fig6():
    fr = [10, 25, 50, 100]
    only = [f"[label] caliper {f}%" for f in fr[:3]] + ["[enc] ResNet50 fine-tune"]
    rep = [f"[label] caliper {f}% + report" for f in fr[:3]] + ["[label] caliper 100% + report"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.3))
    for keys, nm, c, mk, dx in [(only, "caliper labels only", BLUE, "o", -0.015), (rep, "caliper + report labels", ORANGE, "s", 0.015)]:
        t = S.loc[keys]; x = np.array(fr) * (1 + dx * 3)
        axs[0].errorbar(x, t.mae_all, yerr=[t.mae_all - t.mae_ci_low, t.mae_ci_high - t.mae_all], color=c, marker=mk, ms=5,
                        lw=1.8, capsize=3, label=nm)
        axs[1].errorbar(x, t.morph_f1, yerr=[t.morph_f1 - t.morph_f1_ci_low, t.morph_f1_ci_high - t.morph_f1], color=c,
                        marker=mk, ms=5, lw=1.8, capsize=3, label=nm)
    for ax, yl, tt in [(axs[0], "MAE vs recorded value (mm)", "a  Measurement"), (axs[1], "Macro F1 (examination level)", "b  Morphology")]:
        ax.set_xscale("log"); ax.set_xticks(fr, [str(f) for f in fr]); ax.minorticks_off()
        ax.set_xlabel("Training patients with caliper labels (%)"); ax.set_ylabel(yl); ax.set_title(tt, loc="left")
    axs[0].legend(loc="upper right", fontsize=7.5)
    fig.text(0.0, -0.07, "Test set (208 images, 104 patients); ResNet50 without morphology class balancing. Whiskers: 95% patient-bootstrap CI.",
             fontsize=7, color=MUTED)
    save(fig, "Fig6_label_efficiency_test")


def fig7():
    import test_eval as TE
    from train import CROP_MM, KP_PX, LOC_MM, LOC_PX, Net, affine, kps, load, warp
    import torch
    p = pd.read_csv(EV / f"preds_{MAIN.replace(' ', '_')}.csv", dtype={"pid": str, "study": str})
    e = TE.long_err(p)
    clean = p.groupby("pid").kp_clean.all()
    per = e.groupby("pid").abs_err.mean().sort_values()
    per = per[clean.reindex(per.index).fillna(False).astype(bool)]
    morph = p.drop_duplicates("pid").set_index("pid").morph
    typical = [per[morph.reindex(per.index) == m].index[len(per[morph.reindex(per.index) == m]) // 2] for m in ("convex", "flat", "concave")]
    worst = per.index[-2:].tolist()
    pids = typical + worst
    lab, imgs = load()
    lab = lab[lab.pid.isin(pids) & (lab.split == "test")]
    loc = Net(1, 4, False, enc="effb0").to(TE.DEV)
    loc.load_state_dict(torch.load(TE.LOC, map_location=TE.DEV, weights_only=True)); loc.eval()
    paths = TE.configs()[MAIN][1]
    nets = {v: [TE.load_2d(q, str(q) + ".pt") for q in paths[v]] for v in "SC"}
    fig, axs = plt.subplots(2, len(pids), figsize=(2.05 * len(pids), 4.5), gridspec_kw=dict(wspace=0.04, hspace=0.18))
    for j, pid in enumerate(pids):
        for i, v in enumerate("SC"):
            r = lab[(lab.pid == pid) & (lab.view == v)].sort_values("study").iloc[-1]
            img, k = imgs[r.stem], kps(r)
            M = affine([r.cols / 2, r.rows / 2], r.spacing, LOC_MM * LOC_PX, LOC_PX)
            ctr = TE.to_src(M, LOC_PX, TE.run_net(loc, warp(img, M, LOC_PX))[0])[0]
            M2 = affine(ctr, r.spacing, CROP_MM, KP_PX)
            pk = TE.to_src(M2, KP_PX, np.mean([TE.run_net(n, warp(img, M2, KP_PX))[0] for n in nets[v]], 0))
            Md = affine(k.mean(0), r.spacing, 20, 256)
            ax = axs[i, j]; ax.imshow(warp(img, Md, 256), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False); ax.set_xlim(0, 256); ax.set_ylim(256, 0)
            for s in ax.spines.values():
                s.set_visible(False)
            tr = lambda q: q @ Md[:, :2].T + Md[:, 2]
            segs = [(0, 1), (2, 3)] if v == "S" else [(0, 1)]
            for a, b in segs:
                for pts, c, ls in [(tr(k), "#ffd400", "-"), (tr(pk), "#ff3df2", "--")]:
                    ax.plot(pts[[a, b], 0], pts[[a, b], 1], color=c, ls=ls, lw=1.3, marker="o", ms=2.2)
            L = lambda q, a, b: np.linalg.norm(q[a] - q[b]) * r.spacing
            if v == "S":
                txt = f"H {L(pk, 0, 1):.1f} / {r.height:.1f}\nAP {L(pk, 2, 3):.1f} / {r.ap:.1f}"
            else:
                txt = f"TV {L(pk, 0, 1):.1f} / {r.tv:.1f}"
            ax.text(4, 252, txt, color="white", fontsize=6.8, va="bottom", ha="left",
                    bbox=dict(fc="black", alpha=0.55, lw=0, pad=1.5))
            if i == 0:
                kind = "Typical" if pid in typical else "Large error"
                ax.set_title(f"{kind}\n{morph[pid]}, MAE {per[pid]:.2f} mm", fontsize=7.5, fontweight="normal", color=INK)
    axs[0, 0].set_ylabel("Sagittal", fontsize=8); axs[1, 0].set_ylabel("Coronal", fontsize=8)
    fig.text(0.12, 0.03, "Yellow solid: radiologist caliper. Magenta dashed: model (fully automatic). Values: model / recorded (mm). "
             "Reference morphology shown. 20-mm field of view.", fontsize=7, color=MUTED)
    save(fig, "Fig7_examples_test")


def table1():
    import train as T
    d = pd.read_csv(HERE / "labels.csv", dtype={"pid": str, "study": str})
    st = d[(d.split != "excluded") & (d.view == "S")].drop_duplicates(["pid", "study"]).copy()
    ex = pd.read_excel(ROOT / "data" / "labels.xlsx", sheet_name=0, header=None, skiprows=3)[[2, 4]].dropna()
    ex.columns = ["pid", "sex"]; ex["pid"] = ex.pid.astype(int).astype(str)
    st = st.merge(ex.drop_duplicates("pid"), on="pid", how="left")
    st["age_y"] = st.age.str[:3].astype(float) / st.age.str[-1].map({"Y": 1, "M": 12})
    st["vend"] = st.vendor.astype(str).str.split().str[0].str.capitalize()
    st["period"] = pd.cut(st.study.str[:4].astype(int), [2003, 2014, 2019, 2026], labels=["2004–2014", "2015–2019", "2020–2026"])
    pt = st.sort_values("study").drop_duplicates("pid", keep="last")
    out = {}
    for nm, g, gp in [("Training", st[st.split == "train"], pt[pt.split == "train"]), ("Validation", st[st.split == "val"], pt[pt.split == "val"]),
                      ("Test", st[st.split == "test"], pt[pt.split == "test"]), ("All", st, pt)]:
        n = len(gp); col = {}
        col["Patients"] = f"{n}"; col["Examinations"] = f"{len(g)}"
        col["Age, y, mean ± SD (range)"] = f"{g.age_y.mean():.1f} ± {g.age_y.std():.1f} ({g.age_y.min():.1f}–{g.age_y.max():.1f})"
        col["Girls"] = f"{(gp.sex == 'F').sum()} ({(gp.sex == 'F').mean() * 100:.0f})"
        col["Boys"] = f"{(gp.sex == 'M').sum()} ({(gp.sex == 'M').mean() * 100:.0f})"
        for v in ("Philips", "Siemens"):
            col[f"Vendor: {v}"] = f"{(g.vend == v).sum()} ({(g.vend == v).mean() * 100:.0f})"
        for pr in ["2004–2014", "2015–2019", "2020–2026"]:
            col[f"Period: {pr}"] = f"{(g.period == pr).sum()} ({(g.period == pr).mean() * 100:.0f})"
        for m, lbl in [("height", "Height, mm"), ("ap", "AP diameter, mm"), ("tv", "TV diameter, mm")]:
            x = g[m][g[m] < 40]; col[lbl] = f"{x.mean():.2f} ± {x.std():.2f}"
        for m in ["flat", "concave", "convex"]:
            col[f"Morphology: {m}"] = f"{(g.morph == m).sum()} ({(g.morph == m).mean() * 100:.0f})"
        out[nm] = col
    t = pd.DataFrame(out); t.index.name = "Characteristic"
    print(t.to_string()); print("sex missing:", pt.sex.isna().sum())
    t.to_csv(ROOT / "manuscript" / "Table1_characteristics.csv")
    return t


if __name__ == "__main__":
    fig5(); fig6(); table1(); fig7()
