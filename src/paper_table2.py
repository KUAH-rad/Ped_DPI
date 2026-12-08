"""Main-text Table 2: main model test performance per measurement, on the radiologist's slice (104 patients)
and fully automatic from the series (98 patients). MAE with patient-bootstrap 95% CI (B=2000), within 1 mm, bias/LoA, ICC(2,1).
Outputs only to ../runs/paper_tables/table2_main_model.csv (no patient IDs)."""
import numpy as np, pandas as pd, reader_analysis as RA
R = RA.ROOT / "runs"
SRC = {"Radiologist slice": R / "eval_test" / "preds_ResNet50_+_morph_balance_(w0.3)_+_report.csv",
       "Fully automatic": R / "eval_auto_test" / "preds_learned-smooth.csv"}
rows = []
for pipe, f in SRC.items():
    d = pd.read_csv(f, dtype={"pid": str, "study": str})
    long = []
    for m, ref, view in [("Height", "height", "S"), ("AP", "ap", "S"), ("TV", "tv", "C")]:
        col = {"Height": "h_pred", "AP": "ap_pred", "TV": "tv_pred"}[m]
        x = d[d.view == view][["pid", ref, col]].dropna().rename(columns={ref: "ref", col: "pred"}).assign(meas=m)
        long.append(x)
    L = pd.concat(long); L["err"] = L.pred - L.ref
    for m in ["Height", "AP", "TV", "Pooled"]:
        g = L if m == "Pooled" else L[L.meas == m]
        pe = g.groupby("pid").err.apply(list); ids = pe.index.values
        rng = np.random.RandomState(0); bs = []
        for _ in range(2000):
            s = rng.choice(ids, len(ids)); bs.append(np.mean(np.abs(np.concatenate(pe.loc[s].values))))
        lo, hi = np.percentile(bs, [2.5, 97.5]); e = g.err
        icc = RA.icc_a1(g[["pred", "ref"]].values) if m != "Pooled" else np.nan
        rows.append(dict(pipeline=pipe, meas=m, n_patients=g.pid.nunique(), n=len(g), mae=e.abs().mean(), lo=lo, hi=hi,
                         within1=(e.abs() < 1).mean() * 100, bias=e.mean(), loa_lo=e.mean() - 1.96 * e.std(), loa_hi=e.mean() + 1.96 * e.std(), icc=icc))
t = pd.DataFrame(rows); t.round(4).to_csv(R / "paper_tables" / "table2_main_model.csv", index=False); print(t.round(2).to_string(index=False))
