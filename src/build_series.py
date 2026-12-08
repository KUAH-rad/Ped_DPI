"""Cache the WHOLE 3D series of every measurement image, for automatic measurement-slice selection.

Same matching/orientation as build_slabs.py (nii_map.csv, NCC > 0.98). Every slice of the series is oriented like
the DICOM and resized to the DICOM grid. Target = index of the slice the radiologist measured on.
Saves ../data/series/{stem}.npz: vol (N,H,W float16), target (int), thick (mm). Index: ../data/series_index.csv
CPU only.
"""
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from build_slabs import NII, ROOT  # noqa: E402

OUT = ROOT / "data" / "series"; OUT.mkdir(exist_ok=True)


def job(r):
    try:
        ref = np.load(ROOT / "data" / "cache" / f"{r['stem']}.npy")
        vol = sitk.GetArrayFromImage(sitk.ReadImage(str(NII / r["folder"] / r["nii"]))).astype(np.float32)
        if vol.ndim == 4:
            vol = vol[0]
        ax, c = int(r["axis"]), int(r["slice"])
        sl = []
        for i in range(vol.shape[ax]):
            s = np.rot90(np.take(vol, i, axis=ax), int(r["rot90"]))
            s = s[:, ::-1] if int(r["flip"]) else s
            if s.shape != ref.shape:
                s = cv2.resize(np.ascontiguousarray(s), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
            sl.append(np.ascontiguousarray(s))
        v = np.stack(sl)
        a, b = v[c], ref.astype(np.float32)
        ncc = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-6))
        np.savez_compressed(OUT / f"{r['stem']}.npz", vol=v.astype(np.float16), target=np.int16(c), thick=np.float32(r["thick"]))
        return r["stem"], len(v), c, float(r["thick"]), ncc
    except Exception as e:   # noqa: BLE001
        return r["stem"], 0, -1, np.nan, str(e)[:80]


def main():
    import re
    d = pd.read_csv(ROOT / "src" / "nii_map.csv", dtype={"pid": str})
    d = d[d.ncc > 0.98]
    lab = pd.read_csv(ROOT / "src" / "labels.csv", dtype={"pid": str, "study": str})[["stem", "study"]]
    x = pd.read_excel(ROOT / "data" / "labels.xlsx", sheet_name=0, header=None, skiprows=3)[[1, 2, 7]].dropna(subset=[2])
    x.columns = ["anony", "pid", "study"]; x["pid"] = x.pid.astype(int).astype(str)
    x["study"] = pd.to_datetime(x.study, errors="coerce").dt.strftime("%Y%m%d")
    folders = {re.match(r"(AN_ID_\d+)", f.name)[1]: f.name for f in NII.iterdir() if f.name.startswith("AN_ID")}
    d = d.merge(lab, on="stem").merge(x, on=["pid", "study"], how="left")
    d["folder"] = d.anony.map(folders)
    d = d[d.folder.notna()]
    rows = d[["stem", "folder", "nii", "slice", "axis", "rot90", "flip", "thick"]].to_dict("records")
    if len(sys.argv) > 1:
        rows = rows[: int(sys.argv[1])]
    with Pool(6) as p:
        res = p.map(job, rows, chunksize=4)
    r = pd.DataFrame(res, columns=["stem", "n_slices", "target", "thick", "ncc_target"])
    r.to_csv(ROOT / "data" / "series_index.csv", index=False)
    print(len(r), "series | failed", (r.n_slices == 0).sum(), "| target NCC median", pd.to_numeric(r.ncc_target, errors="coerce").median())
    r["view"] = r.stem.str[-2]
    print(r[r.n_slices > 0].groupby("view")[["n_slices", "thick"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
