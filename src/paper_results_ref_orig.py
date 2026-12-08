"""Paper Results tables + figures for the reader study, REFERENCE = ORIGINAL CLINICAL MEASUREMENT.

The reference standard is the original clinical measurement (orig).
Each rater (AI, R1, R2) is compared with orig. Non-inferiority (pre-specified margin 0.2 mm):
  delta = MAD(AI vs orig) - mean over study readers of MAD(reader vs orig), patient bootstrap 95% CI (B=2000).
  Pooled = mean over H/AP/TV. Non-inferior if CI upper < margin, superior if CI upper < 0.
Morphology: Cohen kappa vs orig per rater (case bootstrap CI) + kappa difference AI - mean(readers).
Limitation to state in the paper: AI was trained on orig-type labels (same clinical measurement convention).

Inputs: reader CSV files (runs/reader_study/responses_both/), key_both.csv.
Outputs ONLY to ../runs/reader_study/paper_results_ref_orig/ (case_id only, no patient IDs):
  Table2_size_vs_orig.csv, Table3_noninferiority_vs_orig.csv, Table4_morph_vs_orig.csv,
  TableS_interreader.csv, tables.xlsx, Fig_forest_noninferiority.png, Fig_bland_altman_vs_orig.png, Fig_morph_confusion.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score, confusion_matrix  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reader_analysis as RA  # noqa: E402

OUT = RA.RS / "paper_results_ref_orig"
NAMES = {"reader1": "R1", "reader2": "R2"}  # reader IDs -> anonymous labels
RATERS = ["AI", "R1", "R2"]
READERS = ["R1", "R2"]
MARGIN = 0.2
COL = {"AI": "#eb6834", "R1": "#2a78d6", "R2": "#1f9e89"}
INK, MUTED, GRID = "#2b2a28", "#6f6e69", "#e4e3df"


def fmt_ci(v, lo, hi, d=2):
    return f"{v:.{d}f} ({lo:.{d}f}, {hi:.{d}f})"


def size_vs_orig(long):
    rows = []
    for m, name in RA.MEAS.items():
        W = RA.wide(long, m)
        for r in RATERS:
            d = (W[r] - W["orig"]).dropna()
            lo, hi = RA.boot_ci(lambda ix: np.abs(d.reindex(ix)).mean(), d.index)
            rows.append(dict(meas=name, rater=r, n=len(d), mad=np.abs(d).mean(), mad_lo=lo, mad_hi=hi, bias=d.mean(),
                             loa_lo=d.mean() - 1.96 * d.std(), loa_hi=d.mean() + 1.96 * d.std(),
                             icc=RA.icc_a1(W[[r, "orig"]].values), within_1mm=(np.abs(d) < 1).mean() * 100))
    return pd.DataFrame(rows)


def noninf_vs_orig(long):
    Ws = {m: RA.wide(long, m) for m in RA.MEAS}
    ids = sorted(set.union(*[set(W.index) for W in Ws.values()]))

    def stat(ix, ms):
        a, h = [], []
        for m in ms:
            W = Ws[m].reindex(ix)
            a.append(np.nanmean(np.abs(W["AI"] - W["orig"])))
            h.append(np.mean([np.nanmean(np.abs(W[r] - W["orig"])) for r in READERS]))
        return np.mean(a) - np.mean(h), np.mean(a), np.mean(h)

    rows = []
    for name, ms in [*[(RA.MEAS[m], [m]) for m in RA.MEAS], ("Pooled", list(RA.MEAS))]:
        d, a, h = stat(ids, ms)
        lo, hi = RA.boot_ci(lambda ix: stat(ix, ms)[0], ids)
        rows.append(dict(meas=name, mad_ai_vs_orig=a, mad_readers_vs_orig=h, delta=d, ci_lo=lo, ci_hi=hi, margin=MARGIN,
                         noninferior=hi < MARGIN, superior=hi < 0))
    return pd.DataFrame(rows)


def morph_vs_orig(morph):
    W = morph.pivot_table(index="case_id", columns="source", values="morph", aggfunc="first")
    rows, cms = [], {}
    for r in RATERS:
        g = W[[r, "orig"]].dropna()
        rng = np.random.default_rng(RA.SEED); bs = []
        for _ in range(RA.B):
            q = g.iloc[rng.integers(0, len(g), len(g))]
            bs.append(cohen_kappa_score(q[r], q["orig"], labels=RA.MORPH))
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rows.append(dict(rater=r, n=len(g), agree=(g[r] == g["orig"]).mean() * 100, kappa=cohen_kappa_score(g[r], g["orig"]),
                         kappa_lo=lo, kappa_hi=hi, weighted_kappa=cohen_kappa_score(g[r], g["orig"], labels=RA.MORPH, weights="linear")))
        cms[r] = confusion_matrix(g["orig"], g[r], labels=RA.MORPH)
    # kappa difference AI - mean(readers), cases rated by all
    g = W[RATERS + ["orig"]].dropna()
    k = lambda q: cohen_kappa_score(q.AI, q.orig, labels=RA.MORPH) - np.mean([cohen_kappa_score(q[r], q.orig, labels=RA.MORPH) for r in READERS])  # noqa: E731
    rng = np.random.default_rng(RA.SEED); bs = [k(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(RA.B)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    rows.append(dict(rater="AI - mean(R1,R2)", n=len(g), kappa=k(g), kappa_lo=lo, kappa_hi=hi))
    return pd.DataFrame(rows), cms


def style():
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6})


def fig_forest(sz, ni, out):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    for ax, m in zip(axes[:3], RA.MEAS.values()):
        t = sz[sz.meas == m].set_index("rater").loc[RATERS[::-1]]
        y = np.arange(len(t))
        for yi, (r, row) in zip(y, t.iterrows()):
            ax.plot([row.mad_lo, row.mad_hi], [yi, yi], color=COL[r], lw=2, solid_capstyle="round")
            ax.scatter(row.mad, yi, s=46, color=COL[r], edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(row.mad_hi, yi + .22, f" {row.mad:.2f}", fontsize=8, color=INK, va="bottom", ha="right")
        ax.set_yticks(y); ax.set_yticklabels([f"{r} vs orig" for r in t.index]); ax.set_ylim(-.6, len(t) - .3)
        ax.set_xlim(0, None); ax.grid(axis="y", visible=False)
        ax.set_title(m, loc="left", fontweight="bold"); ax.set_xlabel("MAD vs original read (mm)")
    ax = axes[3]; t = ni.iloc[::-1].reset_index(drop=True); y = np.arange(len(t))
    ax.axvspan(MARGIN, max(MARGIN + .3, t.ci_hi.max() + .1), color="#f6dcd3", alpha=.6, lw=0)
    ax.axvline(0, color=MUTED, lw=.8); ax.axvline(MARGIN, color="#c0392b", lw=1, ls="--")
    ax.text(MARGIN, len(t) - .45, f" margin {MARGIN} mm", color="#c0392b", fontsize=8, va="top")
    for yi, row in t.iterrows():
        c = INK if row.noninferior else "#c0392b"
        ax.plot([row.ci_lo, row.ci_hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.scatter(row.delta, yi, s=46, color=c, marker="D", edgecolor="white", linewidth=1.2, zorder=3)
        lab = "superior" if row.superior else ("non-inferior" if row.noninferior else "NI not met")
        ax.text(1.0, yi, f"{row.delta:+.2f} [{row.ci_lo:+.2f}, {row.ci_hi:+.2f}]  {lab}", transform=ax.get_yaxis_transform(),
                fontsize=7.5, va="center", ha="left", color=c)
    ax.set_yticks(y); ax.set_yticklabels(t.meas); ax.set_ylim(-.6, len(t) - .3); ax.grid(axis="y", visible=False)
    ax.set_title("Non-inferiority (Δ = AI − readers)", loc="left", fontweight="bold"); ax.set_xlabel("Δ MAD vs original read (mm)")
    fig.tight_layout(); fig.subplots_adjust(right=.80); fig.savefig(out, dpi=300); plt.close(fig)


def fig_ba(long, out):
    fig, axs = plt.subplots(3, 3, figsize=(11, 9), sharey="col")
    for row, r in enumerate(RATERS):
        for ax, (m, name) in zip(axs[row], RA.MEAS.items()):
            W = RA.wide(long, m)[[r, "orig"]].dropna(); d = W[r] - W["orig"]; mu, sd = d.mean(), d.std()
            ax.scatter(W.mean(axis=1), d, s=12, color=COL[r], alpha=.75, edgecolor="white", linewidth=.4)
            ax.axhline(0, color=GRID, lw=1)
            for v, ls in [(mu, "-"), (mu - 1.96 * sd, "--"), (mu + 1.96 * sd, "--")]:
                ax.axhline(v, color=MUTED, ls=ls, lw=.8)
            ax.set_title(f"{name}: {r} − orig   bias {mu:+.2f}, LoA [{mu - 1.96 * sd:+.2f}, {mu + 1.96 * sd:+.2f}]",
                         loc="left", fontsize=8.5)
            ax.set_xlabel("Mean of the two (mm)"); ax.set_ylabel("Difference (mm)")
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


def fig_cm(cms, mo, out):
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, r in zip(axs, RATERS):
        cm = cms[r]; ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() * .6 else INK, fontsize=10)
        k = mo[mo.rater == r].iloc[0]
        ax.set_title(f"{r} vs orig   κ {k.kappa:.2f} ({k.kappa_lo:.2f}, {k.kappa_hi:.2f})", loc="left", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(RA.MORPH); ax.set_yticks(range(3)); ax.set_yticklabels(RA.MORPH)
        ax.set_xlabel(r); ax.set_ylabel("orig")
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    _, r, long, morph = RA.load("_both")
    long["source"] = long.source.replace(NAMES); morph["source"] = morph.source.replace(NAMES)
    sz = size_vs_orig(long); ni = noninf_vs_orig(long); mo, cms = morph_vs_orig(morph)
    inter = RA.pairwise(long[long.source != "AI"], ["orig"] + READERS)        # human-human only (orig, R1, R2), supplementary
    inter = inter[~inter.ai_pair].drop(columns="ai_pair")

    # publication-style text columns
    t2 = sz.assign(**{"MAD (95% CI)": [fmt_ci(a, b, c) for a, b, c in zip(sz.mad, sz.mad_lo, sz.mad_hi)],
                      "Bias (LoA)": [f"{b:+.2f} ({lo:+.2f}, {hi:+.2f})" for b, lo, hi in zip(sz.bias, sz.loa_lo, sz.loa_hi)],
                      "ICC": sz.icc.round(2), "Within 1 mm (%)": sz.within_1mm.round(1)})
    t3 = ni.assign(**{"Δ (95% CI)": [f"{d:+.2f} ({lo:+.2f}, {hi:+.2f})" for d, lo, hi in zip(ni.delta, ni.ci_lo, ni.ci_hi)]})
    tabs = {"Table2_size_vs_orig": t2, "Table3_noninferiority_vs_orig": t3, "Table4_morph_vs_orig": mo, "TableS_interreader": inter}
    with pd.ExcelWriter(OUT / "tables.xlsx") as w:
        for k, v in tabs.items():
            v = v.round(4); v.to_csv(OUT / f"{k}.csv", index=False); v.to_excel(w, sheet_name=k[:31], index=False)
            print(f"\n== {k}\n{v.round(3).to_string(index=False)}")
    style()
    fig_forest(sz, ni, OUT / "Fig_forest_noninferiority.png")
    fig_ba(long, OUT / "Fig_bland_altman_vs_orig.png")
    fig_cm(cms, mo, OUT / "Fig_morph_confusion.png")


if __name__ == "__main__":
    main()
