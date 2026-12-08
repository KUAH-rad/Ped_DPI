"""Cache the 3D neighbourhood ("slab") of every measurement slice from the nii series, for 2.5D models.

Uses nii_map.csv (content-matched series, slice index, in-plane orientation). For each matched image:
native slices within ±SLAB_MM of the measurement slice, oriented like the DICOM, resized to the DICOM grid.
Saves ../data/slabs/{stem}.npz with vol (D,H,W float32) and z (mm offsets, centre = 0).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parent.parent
NII = ROOT / "data" / "nii"  # NIfTI conversion of the whole MRI examinations (one folder per anonymized examination)
OUT = ROOT / "data" / "slabs"; OUT.mkdir(exist_ok=True)
SLAB_MM = 8.0


def job(r):
    try:
        ref = np.load(ROOT / "data" / "cache" / f"{r['stem']}.npy")
        vol = sitk.GetArrayFromImage(sitk.ReadImage(str(NII / r["folder"] / r["nii"]))).astype(np.float32)
        if vol.ndim == 4:
            vol = vol[0]
        ax, c, th = int(r["axis"]), int(r["slice"]), float(r["thick"])
        k = int(np.ceil(SLAB_MM / th))
        idx = [i for i in range(c - k, c + k + 1) if 0 <= i < vol.shape[ax]]
        sl = []
        for i in idx:
            s = np.rot90(np.take(vol, i, axis=ax), int(r["rot90"]))
            s = s[:, ::-1] if int(r["flip"]) else s
            if s.shape != ref.shape:
                s = cv2.resize(np.ascontiguousarray(s), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
            sl.append(np.ascontiguousarray(s))
        v = np.stack(sl).astype(np.float32)
        ci = idx.index(c)
        a, b = v[ci], ref
        ncc = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-6))
        z = (np.array(idx) - c) * th
        np.savez_compressed(OUT / f"{r['stem']}.npz", vol=v, z=z.astype(np.float32))
        return r["stem"], len(idx), th, ncc
    except Exception as e:   # noqa: BLE001
        return r["stem"], 0, np.nan, str(e)[:80]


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
    with Pool(10) as p:
        res = p.map(job, rows, chunksize=4)
    r = pd.DataFrame(res, columns=["stem", "n_slices", "thick", "ncc_centre"])
    r.to_csv(ROOT / "data" / "slabs_index.csv", index=False)
    print(len(r), "slabs | failed", (r.n_slices == 0).sum(), "| centre NCC median", pd.to_numeric(r.ncc_centre, errors="coerce").median())
    print(r.groupby(r.thick.round(1)).n_slices.describe().to_string())


if __name__ == "__main__":
    main()
