"""Extract yellow caliper annotations from JPGs and check them against DICOM + Excel."""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

# data/images: DICOM + PACS screen captures of the measurement images; data/labels.xlsx: recorded measurements
ROOT = Path(__file__).resolve().parent.parent / "data"
IMG_DIR = ROOT / "images"
XLSX = ROOT / "labels.xlsx"
OUT = Path(__file__).parent

NAME_RE = re.compile(r"^(\d+)_([CSs])0(?:_(\d+))?\.(dcm|jpg)$")


def yellow_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= 20) & (h <= 40) & (s >= 80) & (v >= 120)).astype(np.uint8)


def segments(mask):
    """Long straight segments in the caliper mask (HoughP), merged by orientation."""
    lines = cv2.HoughLinesP(mask * 255, 1, np.pi / 180, threshold=8, minLineLength=6, maxLineGap=3)
    if lines is None:
        return []
    return [tuple(int(v) for v in l) for l in np.asarray(lines).reshape(-1, 4)]


def caliper_lengths(mask):
    """Return lengths (px) of main caliper lines: the 1-2 longest roughly-distinct segments.

    Ticks at caliper ends are short and perpendicular, so the longest segments are the measurements.
    """
    segs = segments(mask)
    out = []
    for x1, y1, x2, y2 in sorted(segs, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        ln = np.hypot(x2 - x1, y2 - y1)
        if all(min(abs(ang - a), 180 - abs(ang - a)) > 30 for a, _ in out):
            out.append((ang, ln))
        if len(out) == 2:
            break
    return out


def read_dcm(path):
    """Pixel array of a single-slice (JPEG-lossless) DICOM via SimpleITK's GDCM."""
    try:
        return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))[0].astype(np.float32)
    except RuntimeError:
        # ITK refuses zero slice spacing: patch the header on a temp copy
        ds = pydicom.dcmread(path)
        ds.SliceThickness = 1
        ds.SpacingBetweenSlices = 1
        tmp = OUT / "_tmp.dcm"
        ds.save_as(tmp)
        return sitk.GetArrayFromImage(sitk.ReadImage(str(tmp)))[0].astype(np.float32)


def load_excel():
    df = pd.read_excel(XLSX, sheet_name=0, header=None, skiprows=3)
    df = df.iloc[:, [0, 2, 7, 9, 10, 11, 13]]
    df.columns = ["no", "pid", "study", "height", "ap", "tv", "morph"]
    df = df.dropna(subset=["pid"])
    df["pid"] = df["pid"].astype(int).astype(str)
    df["morph"] = df["morph"].astype(str).str.strip().str.lower().replace("nan", np.nan)
    df["study"] = pd.to_datetime(df["study"], errors="coerce").dt.strftime("%Y%m%d")
    for c in ["height", "ap", "tv"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def match_excel(d, x):
    """Join image rows to Excel rows by PID; patients with several Excel rows also match on study date."""
    m = d.merge(x, on="pid", how="left")
    multi = m.pid.map(x.pid.value_counts()).fillna(0) > 1
    return m[~multi | (m.study.astype(str) == m.study_date.astype(str))]


def main():
    files = {}
    for f in IMG_DIR.iterdir():
        m = NAME_RE.match(f.name)
        if m:
            pid, view, date, ext = m.groups()
            files.setdefault((pid, view.upper(), date or ""), {})[ext] = f

    rows = []
    for (pid, view, date), fs in sorted(files.items()):
        r = dict(pid=pid, view=view, date=date, has_dcm="dcm" in fs, has_jpg="jpg" in fs,
                 stem=fs.get("jpg", fs.get("dcm")).stem)
        if "dcm" in fs:
            try:
                hdr = pydicom.dcmread(fs["dcm"], stop_before_pixels=True)
                r.update(rows_=hdr.Rows, cols=hdr.Columns,
                         spacing=float(hdr.PixelSpacing[0]) if "PixelSpacing" in hdr else np.nan,
                         series=str(hdr.get("SeriesDescription", "")), vendor=str(hdr.get("Manufacturer", "")),
                         field=hdr.get("MagneticFieldStrength"), age=str(hdr.get("PatientAge", "")),
                         study_date=str(hdr.get("StudyDate", "")))
            except Exception as e:
                r["dcm_err"] = str(e)
        if "jpg" in fs:
            rgb = cv2.cvtColor(cv2.imread(str(fs["jpg"])), cv2.COLOR_BGR2RGB)
            r["jpg_h"], r["jpg_w"] = rgb.shape[:2]
            m = yellow_mask(rgb)
            r["yellow_px"] = int(m.sum())
            if m.sum():
                ys, xs = np.nonzero(m)
                r.update(bx0=xs.min(), by0=ys.min(), bx1=xs.max(), by1=ys.max())
                cl = caliper_lengths(m)
                for i, (ang, ln) in enumerate(cl):
                    r[f"l{i}_ang"], r[f"l{i}_px"] = ang, ln
            # alignment: correlate jpg gray with dcm outside yellow
            if "dcm" in fs and "dcm_err" not in r:
                a = read_dcm(fs["dcm"])
                g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                if a.shape == g.shape:
                    keep = cv2.dilate(m, np.ones((7, 7), np.uint8)) == 0
                    r["ncc"] = float(np.corrcoef(a[keep], g[keep])[0, 1])
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "caliper_extract.csv", index=False)
    print(df.describe(include="all").T.to_string())


if __name__ == "__main__":
    sys.exit(main())
