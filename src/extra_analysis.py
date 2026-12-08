"""Additional analyses on saved predictions (no GPU, no retraining).

1. Subgroups of the fully automatic pipeline (learned-smooth) vs radiologist-slice pipeline: vendor, period, slice thickness.
   Paired patient-bootstrap difference (auto - radiologist slice) per subgroup.
2. Split-conformal measurement intervals: calibrated on validation residuals, evaluated once on test.
   Absolute (pred +- q) and proportional (pred * (1 +- q)) versions, 90% and 95%, overall and by vendor/period.
   Done for the main model (radiologist slice, eval_test/eval_val) and the automatic pipeline (eval_auto_*).
3. Failure analysis of the automatic pipeline: per-measurement cause (slice selection vs same-slice measurement).

python extra_analysis.py  -> ../runs/extra_analysis/*.csv, *.png, extra_analysis.xlsx
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_argv = sys.argv; sys.argv = [sys.argv[0], "x"]
import test_eval as TE  # noqa: E402
sys.argv = _argv

R = HERE.parent / "runs"
OUT = R / "extra_analysis"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
MAIN = f"preds_{TE.MAIN.replace(' ', '_')}.csv"
NAME = {"height": "Height", "ap": "AP", "tv": "TV"}


def boot_ci(fn, df, n=2000):
    pids = df.pid.unique(); idx = {p: np.where(df.pid.values == p)[0] for p in pids}
    v = [fn(df.iloc[np.concatenate([idx[p] for p in rng.choice(pids, len(pids))])]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def add_factors(e, sel):
    e = e.copy()
    e["period"] = pd.cut(e.study.astype(str).str[:4].astype(int), [2003, 2014, 2019, 2026], labels=["2004–2014", "2015–2019", "2020–2026"])
    th = sel.set_index("stem").thick
    e["thick"] = e.stem.map(th)
    e["thickness"] = np.where(e.thick >= 2.5, "≥2.5 mm", "<2.5 mm")
    e["view"] = np.where(e.meas == "tv", "Coronal (TV)", "Sagittal (H, AP)")
    return e


# ------------------------------------------------------------------ 1. subgroups of the automatic pipeline
def subgroups_auto():
    sel = pd.read_csv(R / "eval_auto_test" / "selection.csv")
    ra = add_factors(TE.long_err(pd.read_csv(R / "eval_auto_test" / "preds_radiologist.csv", dtype={"pid": str, "study": str})), sel)
    au = add_factors(TE.long_err(pd.read_csv(R / "eval_auto_test" / "preds_learned-smooth.csv", dtype={"pid": str, "study": str})), sel)
    m = ra.merge(au[["pid", "stem", "meas", "abs_err", "err"]], on=["pid", "stem", "meas"], suffixes=("_r", "_a"))
    m["d"] = m.abs_err_a - m.abs_err_r
    rows = []
    for col in ["vendor", "period", "view", "thickness"]:
        for k, q in m.groupby(col, observed=True):
            lo, hi = boot_ci(lambda s: s.d.mean(), q)
            rows.append(dict(factor=col, level=str(k), n_patients=q.pid.nunique(), n_meas=len(q),
                             mae_radiologist_slice=q.abs_err_r.mean(), mae_auto=q.abs_err_a.mean(),
                             diff=q.d.mean(), diff_lo=lo, diff_hi=hi, auto_within_1mm=(q.abs_err_a < 1).mean() * 100))
    # thickness within view (thick slices are mostly the coronal 3-mm series)
    for (v, t), q in m.groupby(["view", "thickness"]):
        lo, hi = boot_ci(lambda s: s.d.mean(), q)
        rows.append(dict(factor="view × thickness", level=f"{v}, {t}", n_patients=q.pid.nunique(), n_meas=len(q),
                         mae_radiologist_slice=q.abs_err_r.mean(), mae_auto=q.abs_err_a.mean(),
                         diff=q.d.mean(), diff_lo=lo, diff_hi=hi, auto_within_1mm=(q.abs_err_a < 1).mean() * 100))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. split-conformal intervals
def cq(s, a):
    """Split-conformal quantile: ceil((n+1)(1-a))-th smallest score."""
    s = np.sort(np.asarray(s)); n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return s[min(k, n) - 1]


def conformal(val_csv, test_csv, label):
    rd = lambda p: pd.read_csv(p, dtype={"pid": str, "study": str})  # noqa: E731
    ev, et = TE.long_err(rd(val_csv)), TE.long_err(rd(test_csv))
    sel = pd.read_csv(R / "eval_auto_test" / "selection.csv")
    et = add_factors(et, pd.concat([sel, pd.read_csv(R / "eval_auto_val" / "selection.csv")]))
    rows, per = [], []
    for meas in ["height", "ap", "tv"]:
        v, t = ev[ev.meas == meas], et[et.meas == meas].copy()
        for a in [0.10, 0.05]:
            qa = cq(v.abs_err, a)
            qp = cq(v.abs_err / v.pred.abs(), a)
            t["in_abs"] = t.abs_err <= qa
            t["in_prop"] = t.abs_err <= qp * t.pred.abs()
            r = dict(pipeline=label, meas=NAME[meas], level=f"{int((1 - a) * 100)}%", n_cal=len(v), n_test=len(t),
                     half_width_abs_mm=qa, coverage_abs=t.in_abs.mean() * 100,
                     half_width_prop_pct=qp * 100, median_half_width_prop_mm=float(np.median(qp * t.pred.abs())),
                     coverage_prop=t.in_prop.mean() * 100)
            rows.append(r)
            if a == 0.10:
                for col in ["vendor", "period"]:
                    for k, q in t.groupby(col, observed=True):
                        per.append(dict(pipeline=label, meas=NAME[meas], factor=col, level=str(k), n=len(q),
                                        coverage_abs=q.in_abs.mean() * 100, coverage_prop=q.in_prop.mean() * 100))
    return pd.DataFrame(rows), pd.DataFrame(per)


# ------------------------------------------------------------------ 3. failure analysis of the automatic pipeline
def failures():
    rd = lambda p: pd.read_csv(p, dtype={"pid": str, "study": str})  # noqa: E731
    sel = pd.read_csv(R / "eval_auto_test" / "selection.csv")
    ra = TE.long_err(rd(R / "eval_auto_test" / "preds_radiologist.csv"))
    au = TE.long_err(rd(R / "eval_auto_test" / "preds_learned-smooth.csv"))
    m = ra.merge(au[["pid", "stem", "meas", "pred", "abs_err"]], on=["pid", "stem", "meas"], suffixes=("_r", "_a"))
    s = sel.set_index("stem")
    m["slice_off_mm"] = m.stem.map((s["sel_learned-smooth"] - s.sel_radiologist).abs() * s.thick)
    m["thick"] = m.stem.map(s.thick)

    def cause(r):
        if r.abs_err_a < 1.0:
            return "≤1 mm (no failure)"
        if r.slice_off_mm > 0 and r.abs_err_a - r.abs_err_r >= 0.5:
            return "slice selection"
        if r.abs_err_r >= 1.0:
            return "same-slice disagreement"
        return "other"
    m["cause"] = m.apply(cause, axis=1)
    tab = (m.groupby(["meas", "cause"]).size().unstack(fill_value=0).rename(index=NAME))
    tab["total"] = tab.sum(1)
    big = m[m.abs_err_a >= 1.0].sort_values("abs_err_a", ascending=False)
    # top-error measurements: show without patient identifiers
    top = big.head(15)[["meas", "abs_err_a", "abs_err_r", "slice_off_mm", "thick", "cause", "vendor"]].copy()
    top["meas"] = top.meas.map(NAME); top.insert(0, "rank", range(1, len(top) + 1))

    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, dpi=200)
    col = {0: "#4C78A8", 1: "#F58518", 2: "#E45756"}
    for ax, meas in zip(axs, ["height", "ap", "tv"]):
        q = m[m.meas == meas]
        b = np.digitize(q.slice_off_mm, [0.01, 2.5])   # 0: same slice, 1: <2.5 mm off, 2: >=2.5 mm off
        for k, lab in [(0, "same slice"), (1, "off by <2.5 mm"), (2, "off by ≥2.5 mm")]:
            ax.scatter(q.abs_err_r[b == k], q.abs_err_a[b == k], s=14, c=col[k], alpha=.75, label=lab, edgecolors="none")
        lim = max(4.5, float(m.abs_err_a.max()) + 0.2)
        ax.plot([0, lim], [0, lim], color="0.6", lw=1, ls="--")
        ax.axhline(1, color="0.8", lw=.8); ax.axvline(1, color="0.8", lw=.8)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_title(NAME[meas]); ax.set_xlabel("Absolute error, radiologist slice (mm)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Absolute error, automatic slice (mm)")
    axs[2].legend(frameon=False, fontsize=8, loc="upper left", title="Automatic vs radiologist slice", title_fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_auto_failures.png"); plt.close(fig)
    return tab.reset_index(), top


def fig_conformal(cf):
    q = cf[cf.level == "90%"]
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=200)
    x = np.arange(3); w = 0.35
    for j, (pl, c) in enumerate([("Radiologist slice", "#4C78A8"), ("Fully automatic", "#F58518")]):
        r = q[q.pipeline == pl].set_index("meas").loc[["Height", "AP", "TV"]]
        bars = ax.bar(x + (j - .5) * w, r.half_width_abs_mm, w * .92, color=c, label=pl)
        for bb, cov in zip(bars, r.coverage_abs):
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + .03, f"{cov:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, ["Height", "AP", "TV"]); ax.set_ylabel("90% interval half-width (± mm)")
    ax.set_title("Split-conformal 90% intervals (label: test coverage)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_conformal.png"); plt.close(fig)


def main():
    sub = subgroups_auto()
    c1, p1 = conformal(R / "eval_val" / MAIN, R / "eval_test" / MAIN, "Radiologist slice")
    c2, p2 = conformal(R / "eval_auto_val" / "preds_learned-smooth.csv", R / "eval_auto_test" / "preds_learned-smooth.csv", "Fully automatic")
    cf, cp = pd.concat([c1, c2]), pd.concat([p1, p2])
    tab, top = failures()
    fig_conformal(cf)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for k, v in [("subgroups_auto", sub), ("conformal", cf), ("conformal_by_group", cp), ("failure_causes", tab), ("failure_top15", top)]:
        print(f"\n== {k}"); print(v.round(3).to_string(index=False)); v.to_csv(OUT / f"{k}.csv", index=False)
    with pd.ExcelWriter(OUT / "extra_analysis.xlsx") as w:
        for k, v in {"subgroups_auto": sub, "conformal": cf, "conformal_by_group": cp, "failure_causes": tab, "failure_top15": top}.items():
            v.round(4).to_excel(w, sheet_name=k, index=False)


if __name__ == "__main__":
    main()
