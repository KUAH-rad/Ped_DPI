"""Reader study analysis: AI vs radiologists on the 60 reader-study cases (test split).

Sources per case and measurement (height/AP on sagittal, TV on coronal):
  orig = value recorded in the original clinical report (Excel), A/B/... = study readers (session 1),
  AI   = main model (ResNet50 + morph balance + report), automatic pipeline, seed ensemble.
Main question (pre-specified): is AI-human disagreement no larger than human-human disagreement?
  delta = mean |AI - human| - mean |human - human| (all human pairs incl. orig), patient bootstrap 95% CI,
  non-inferiority if the upper bound < MARGIN mm.
Also: pairwise MAD/bias/LoA/ICC(2,1), ICC of humans with and without AI, morphology Cohen/Fleiss kappa,
AI vs human majority, intra-reader repeatability (session 2), reading time.

python reader_analysis.py [--margin 0.2]          # measurement + morphology study (60 cases)
python reader_analysis.py --both                  # size + morphology, all 104 test patients (responses_both/, key_both.csv)
python reader_analysis.py --morph                 # morphology-only study (all 104 test patients):
    responses_morph/*.csv + key_morph.csv -> analysis_morph/ (kappa with case-bootstrap CI, intra-reader kappa, time)
Inputs: ../runs/reader_study/responses/*.csv (exported by the tool), key.csv, eval_test preds.
Outputs: ../runs/reader_study/analysis/ (csv, xlsx), ../figures_paper/Fig10_reader_study.png
"""
import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RS = ROOT / "runs" / "reader_study"
AI_PRED = ROOT / "runs" / "eval_test" / "preds_ResNet50_+_morph_balance_(w0.3)_+_report.csv"
MEAS = {"h": "Height", "ap": "AP", "tv": "TV"}
MORPH = ["concave", "flat", "convex"]
B, SEED = 2000, 0


def load(sfx=""):
    key = pd.read_csv(RS / f"key{sfx}.csv", dtype={"pid": str, "study": str})
    files = sorted((RS / f"responses{sfx}").glob("*.csv"))
    if not files:
        raise SystemExit(f"no reader files in {RS / f'responses{sfx}'}")
    r = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    r = r[r.saved == 1].copy()
    r["reader"] = r.reader.astype(str); r["session"] = r.session.astype(int)
    # keep the last save per reader/session/case (re-exports overlap)
    r = r.sort_values("saved_at").groupby(["reader", "session", "case_id"]).tail(1)
    ai = pd.read_csv(AI_PRED, dtype={"pid": str, "study": str})
    s = ai[ai.view == "S"].set_index("stem"); c = ai[ai.view == "C"].set_index("stem")
    pr = lambda st, col: s.loc[st, col] if st in s.index else np.nan  # noqa: E731
    ai_rows = []
    for k in key.itertuples():
        p = np.nanmean([[s.loc[k.stem_S, m] for m in ["p_concave", "p_flat", "p_convex"]],
                        [c.loc[k.stem_C, m] for m in ["p_concave", "p_flat", "p_convex"]]], 0)
        ai_rows.append(dict(case_id=k.case_id, h=pr(k.stem_S, "h_pred"), ap=pr(k.stem_S, "ap_pred"),
                            tv=c.loc[k.stem_C, "tv_pred"], morph=MORPH[int(np.argmax(p))]))
    ai = pd.DataFrame(ai_rows)
    long = []
    for m in MEAS:
        long += [pd.DataFrame(dict(case_id=key.case_id, meas=m, source="orig", value=key[{"h": "height"}.get(m, m)]))]
        long += [pd.DataFrame(dict(case_id=ai.case_id, meas=m, source="AI", value=ai[m]))]
        s1 = r[(r.session == 1) & (r.unmeasurable == 0)]
        long += [pd.DataFrame(dict(case_id=s1.case_id, meas=m, source=s1.reader, value=s1[f"{m}_mm"]))]
    long = pd.concat(long, ignore_index=True).dropna(subset=["value"])
    morph = pd.concat([key[["case_id", "morph"]].assign(source="orig"), ai[["case_id", "morph"]].assign(source="AI"),
                       r[r.session == 1][["case_id", "morph", "reader"]].rename(columns={"reader": "source"})])
    morph = morph[morph.morph.isin(MORPH)]
    return key, r, long, morph


def wide(long, m):
    return long[long.meas == m].pivot_table(index="case_id", columns="source", values="value")


def icc_a1(X):
    """ICC(2,1), two-way random, absolute agreement, single rater. X: n x k, complete rows."""
    X = np.asarray(X, float); X = X[~np.isnan(X).any(1)]
    n, k = X.shape
    if n < 3 or k < 2:
        return np.nan
    gm = X.mean(); msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def boot_ci(fn, ids, n=B):
    rng = np.random.RandomState(SEED); ids = np.asarray(ids)
    v = [fn(rng.choice(ids, len(ids))) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


def pairwise(long, humans):
    rows = []
    for m in MEAS:
        W = wide(long, m)
        for a, b in itertools.combinations(["AI"] + humans, 2):
            if a not in W or b not in W:
                continue
            d = (W[a] - W[b]).dropna()
            lo, hi = boot_ci(lambda ix: np.abs(d.reindex(ix)).mean(), d.index)
            rows.append(dict(meas=MEAS[m], pair=f"{a} vs {b}", ai_pair=a == "AI", n=len(d), mad=np.abs(d).mean(), mad_lo=lo, mad_hi=hi,
                             bias=d.mean(), loa_lo=d.mean() - 1.96 * d.std(), loa_hi=d.mean() + 1.96 * d.std(),
                             icc=icc_a1(W[[a, b]].values), within_1mm=(np.abs(d) < 1).mean() * 100))
    return pd.DataFrame(rows)


def noninferiority(long, humans, margin):
    """delta = mean over AI-human pairs of MAD - mean over human-human pairs of MAD, per measurement and pooled."""
    out = []
    Ws = {m: wide(long, m) for m in MEAS}
    hp = list(itertools.combinations(humans, 2))

    def delta(ix, ms):
        ai_d, hh_d = [], []
        for m in ms:
            W = Ws[m].reindex(ix)
            ai_d += [np.nanmean(np.abs(W["AI"] - W[h])) for h in humans if h in W]
            hh_d += [np.nanmean(np.abs(W[a] - W[b])) for a, b in hp if a in W and b in W]
        return np.mean(ai_d) - np.mean(hh_d), np.mean(ai_d), np.mean(hh_d)

    ids = sorted(set.union(*[set(W.index) for W in Ws.values()]))
    for name, ms in [*[(MEAS[m], [m]) for m in MEAS], ("Pooled", list(MEAS))]:
        d, a, h = delta(ids, ms)
        lo, hi = boot_ci(lambda ix: delta(ix, ms)[0], ids)
        out.append(dict(meas=name, mad_ai_human=a, mad_human_human=h, delta=d, ci_lo=lo, ci_hi=hi, margin=margin,
                        noninferior=hi < margin, superior=hi < 0))
    # ICC of humans alone vs AI replacing each human in turn
    for m in MEAS:
        W = Ws[m]; hum = [h for h in humans if h in W]
        base = icc_a1(W[hum].values)
        rep = np.mean([icc_a1(W[[x for x in hum if x != h] + ["AI"]].values) for h in hum])
        out.append(dict(meas=f"{MEAS[m]} ICC", mad_ai_human=rep, mad_human_human=base, delta=rep - base))
    return pd.DataFrame(out)


def fleiss(labels):
    """labels: n_cases x n_raters (category strings), complete rows."""
    L = np.asarray(labels); n, k = L.shape
    cnt = np.stack([(L == c).sum(1) for c in MORPH], 1)
    p = cnt.sum(0) / (n * k); P = ((cnt ** 2).sum(1) - k) / (k * (k - 1))
    return (P.mean() - (p ** 2).sum()) / (1 - (p ** 2).sum())


def morph_agreement(morph, humans):
    W = morph.pivot_table(index="case_id", columns="source", values="morph", aggfunc="first")
    rows = []
    for a, b in itertools.combinations(["AI"] + humans, 2):
        if a in W and b in W:
            g = W[[a, b]].dropna()
            rng = np.random.default_rng(SEED); bs = []
            for _ in range(B):
                q = g.iloc[rng.integers(0, len(g), len(g))]
                bs.append(cohen_kappa_score(q[a], q[b], labels=MORPH))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rows.append(dict(pair=f"{a} vs {b}", n=len(g), agree=(g[a] == g[b]).mean() * 100,
                             kappa=cohen_kappa_score(g[a], g[b]), kappa_lo=lo, kappa_hi=hi,
                             weighted_kappa=cohen_kappa_score(g[a], g[b], labels=MORPH, weights="linear")))
    hum = [h for h in humans if h in W]
    g = W[hum].dropna()
    rows.append(dict(pair="Fleiss (humans)", n=len(g), kappa=fleiss(g.values)))
    if "AI" in W:
        g = W[hum + ["AI"]].dropna()
        rows.append(dict(pair="Fleiss (humans + AI)", n=len(g), kappa=fleiss(g.values)))
        maj = g[hum].mode(axis=1)
        ok = maj.notna().sum(1) == 1   # a unique majority among humans
        rows.append(dict(pair="AI vs human majority", n=int(ok.sum()), agree=(g.AI[ok] == maj[0][ok]).mean() * 100,
                         kappa=cohen_kappa_score(g.AI[ok], maj[0][ok])))
    return pd.DataFrame(rows)


def intra(r):
    rows = []
    for rd, g in r[r.unmeasurable == 0].groupby("reader"):
        if g.session.nunique() < 2:
            continue
        w = g.pivot_table(index="case_id", columns="session", values=[f"{m}_mm" for m in MEAS] + ["morph"], aggfunc="first")
        for m in MEAS:
            if f"{m}_mm" not in w:
                continue
            x = w[f"{m}_mm"].dropna()
            if len(x):
                d = x[2] - x[1]
                rows.append(dict(reader=rd, meas=MEAS[m], n=len(x), mad=np.abs(d).mean(), bias=d.mean(), icc=icc_a1(x[[1, 2]].values)))
        mo = w["morph"].dropna()
        rows.append(dict(reader=rd, meas="morph kappa", n=len(mo), icc=cohen_kappa_score(mo[1], mo[2])))
    return pd.DataFrame(rows)


def fig(pw, ni, out):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3df", "axes.edgecolor": "#b9b8b2"})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True)
    for ax, m in zip(axes, MEAS.values()):
        t = pw[pw.meas == m].sort_values("mad")
        y = np.arange(len(t))
        col = ["#eb6834" if a else "#2a78d6" for a in t.ai_pair]
        ax.errorbar(t.mad, y, xerr=[t.mad - t.mad_lo, t.mad_hi - t.mad], fmt="none", ecolor="#898781", capsize=2)
        ax.scatter(t.mad, y, c=col, s=28, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(t.pair); ax.set_title(m, loc="left", fontweight="bold"); ax.grid(axis="y", visible=False)
        r = ni[ni.meas == m]
        if len(r):
            r = r.iloc[0]; ax.text(0.98, 0.04, f"Δ {r.delta:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]", transform=ax.transAxes,
                                   ha="right", fontsize=8, color="#52514e")
    axes[1].set_xlabel("Mean absolute difference (mm)  ·  orange = AI vs human, blue = human vs human")
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--margin", type=float, default=0.2); ap.add_argument("--morph", action="store_true"); ap.add_argument("--both", action="store_true")
    a = ap.parse_args()
    sfx = "_morph" if a.morph else "_both" if a.both else ""
    key, r, long, morph = load(sfx)
    humans = ["orig"] + sorted(r[r.session == 1].reader.unique())
    out = RS / f"analysis{sfx}"; out.mkdir(exist_ok=True)
    mo = morph_agreement(morph, humans); it = intra(r)
    if not a.morph:
        pw = pairwise(long, humans); ni = noninferiority(long, humans, a.margin)
    tm = r.groupby(["reader", "session"]).seconds.describe()[["count", "mean", "50%"]].reset_index()
    tm["total_min"] = r.groupby(["reader", "session"]).seconds.sum().values / 60
    tabs = {"morphology": mo, "intra_reader": it, "reading_time": tm}
    if not a.morph:
        tabs = {"pairwise": pw, "noninferiority": ni, **tabs}
    with pd.ExcelWriter(out / "reader_study.xlsx") as w:
        for k, v in tabs.items():
            v.round(4).to_csv(out / f"{k}.csv", index=False); v.round(4).to_excel(w, sheet_name=k, index=False)
            print(f"\n== {k}\n{v.round(3).to_string(index=False)}")
    if not a.morph:
        fig(pw, ni, ROOT / "figures_paper" / f"Fig10_reader_study{sfx}.png")
    print("\nreaders:", humans[1:], "| cases measured:", r[r.session == 1].groupby("reader").case_id.nunique().to_dict())


if __name__ == "__main__":
    main()
