# Data (not included)

Patient images, measurements and reports are not shared. The scripts expect this local layout:

| Path | Content |
|---|---|
| `data/images/` | Measurement images per examination: DICOM (`{id}_S0.dcm`, `{id}_C0.dcm`) and the PACS screen capture with the radiologist calipers (`{id}_S0.jpg`, `{id}_C0.jpg`); S = sagittal, C = coronal |
| `data/labels.xlsx` | Recorded measurements per examination (height, AP, TV in mm; upper-border morphology) |
| `data/exclusions.csv` | Optional case-level exclusions: `pid,view,reason` (view `S`, `C` or `all`) |
| `data/report_list.xlsx` | MRI report texts, for report-label extraction (run offline) |
| `data/nii/` | Whole T1-weighted series as NIfTI, for automatic slice selection and the 2.5D comparison |

All identifiers must be removed or replaced with study codes before use.
