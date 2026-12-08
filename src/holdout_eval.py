"""Vendor / acquisition-year hold-out evaluation.

Each fold (train.py --holdout) moves every patient whose studies are all in the held-out group to test, drops
patients with mixed studies, and trains on the rest (runs/holdout/{fold}/). Here, per fold:
  A. hold-out model on the whole held-out group (unseen vendor / period)
  B. on the held-out patients that were also in the original test split (unseen by both models):
     hold-out model vs the main model (trained with all vendors / years) -> paired difference = generalisation gap
python holdout_eval.py  -> ../runs/eval_holdout/ summary.csv, comparisons.csv, preds_*.csv, eval_holdout.xlsx
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], "holdout"]
import test_eval as TE  # noqa: E402
import train as T  # noqa: E402

R = HERE.parent / "runs"
OUT = R / "eval_holdout"; OUT.mkdir(exist_ok=True)
FOLDS = {"vendor_Siemens": "vendor:Siemens", "vendor_Philips": "vendor:Philips", "year_2020": "year:2020"}
TAG = "kp{v}_r50_s{s}_mw0.3bal_rep0.1"


def paths(d):
    return {v: [d / TAG.format(v=v, s=s) for s in (0, 1)] for v in "SC"}


def main():
    lab_all, imgs = T.load()
    orig_test = set(lab_all.pid[lab_all.split == "test"])
    rows, comps = [], []
    for fold, spec in FOLDS.items():
        lab = T.apply_holdout(lab_all, spec)
        test = lab[lab.split == "test"].reset_index(drop=True)
        print(f"\n=== {fold}: {len(test)} images, {test.pid.nunique()} patients (orig-test overlap "
              f"{len(set(test.pid) & orig_test)})", flush=True)
        TE.OUT = OUT / fold; TE.OUT.mkdir(exist_ok=True)
        TE.LOC = R / "holdout" / fold / "loc_effb0_s0.pt"
        hname = f"hold-out model ({fold})"
        base, pa = TE.predict_all(test, imgs, {hname: ("2d", paths(R / "holdout" / fold))})
        s, det = TE.summarise(pa, base)
        rows.append(s.assign(fold=fold, subset="all held-out", **{f"det_{k}": v for k, v in det.items()}))
        # subset unseen by both: original test patients inside the held-out group
        sub = test[test.pid.isin(orig_test)].reset_index(drop=True)
        TE.LOC = R / "exp" / "loc_effb0_s0.pt"
        base_m, pm = TE.predict_all(sub, imgs, {TE.MAIN: ("2d", paths(R / "exp2"))})
        both = {hname: pa[hname][pa[hname].pid.isin(orig_test)], TE.MAIN: pm[TE.MAIN]}
        s2, _ = TE.summarise(both, base_m)
        rows.append(s2.assign(fold=fold, subset="held-out ∩ original test"))
        comps.append(TE.compare(both, [(TE.MAIN, hname)]).assign(fold=fold))
    s = pd.concat(rows, ignore_index=True); c = pd.concat(comps, ignore_index=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(s[["fold", "subset", "config", "n_images", "n_patients", "mae_all", "mae_ci_low", "mae_ci_high", "within_1mm",
             "height_icc", "ap_icc", "tv_icc", "morph_f1", "morph_kappa"]].round(3).to_string(index=False))
    print(); print(c.round(4).to_string(index=False))
    s.to_csv(OUT / "summary.csv", index=False); c.to_csv(OUT / "comparisons.csv", index=False)
    with pd.ExcelWriter(OUT / "eval_holdout.xlsx", engine="openpyxl") as w:
        s.round(4).to_excel(w, sheet_name="summary", index=False); c.round(4).to_excel(w, sheet_name="comparisons", index=False)


if __name__ == "__main__":
    main()
