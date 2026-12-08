"""Scanner geometry of every cached series (NIfTI header only), for the sagittal -> coronal slice prior.

For each stem: NIfTI origin/spacing/direction/size plus the orientation used by build_series.py (axis, rot90, flip)
and the 2D shape before resizing to the DICOM grid. Saves ../data/series_geom.json. CPU only, no pixel data read.
"""
import json
import re
import sys

import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from build_slabs import NII, ROOT  # noqa: E402


def main():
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
    out = {}
    for r in d.itertuples():
        rd = sitk.ImageFileReader(); rd.SetFileName(str(NII / r.folder / r.nii)); rd.ReadImageInformation()
        size = list(rd.GetSize())[:3]
        out[r.stem] = dict(origin=list(rd.GetOrigin())[:3], spacing=list(rd.GetSpacing())[:3],
                           direction=list(rd.GetDirection()), size=size, ndim=rd.GetDimension(),
                           axis=int(r.axis), rot90=int(r.rot90), flip=int(r.flip))
    json.dump(out, open(ROOT / "data" / "series_geom.json", "w"))
    print(len(out), "series")


if __name__ == "__main__":
    main()
