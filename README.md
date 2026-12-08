# Pediatric Pituitary MRI Measurement from Routine Radiologist Calipers

Code for the study "Automated Measurement and Morphology Classification of the Pituitary Gland on Pediatric MRI Learned from Routine Radiologist Calipers".

A two-stage model learns from calipers that radiologists drew during routine reading. A locator finds the gland on the whole slice. An endpoint model then regresses the caliper endpoints (height and AP diameter on sagittal T1-weighted images, transverse diameter on coronal images) and classifies upper-border morphology (convex, flat or concave). It uses a feature pyramid network decoder with DSNT (soft-argmax). An optional slice selector picks the measurement slice from the whole T1-weighted series.

Patient data and trained model weights are not included.

## Repository layout

```
src/
  extract_calipers.py      caliper (yellow overlay) extraction from PACS screen captures
  measure_sag.py           sagittal caliper separation (Hough transform; height vs AP)
  build_labels.py          caliper endpoints on the DICOM grid, label QC (1 mm vs recorded value), patient-level split
  extract_report_labels.py report-derived labels with a local LLM (offline)
  encoders.py              EfficientNet-B0, ResNet50, DINOv3 ViT-S/16, RAD-DINO encoders (5-level feature maps)
  train.py                 locator and endpoint/morphology model (FPN + DSNT)
  train25d.py              BrainSegFounder (3D, SwinUNETR) comparison on slabs
  build_slabs.py, build_series.py, build_geom.py, geom.py   whole-series caches and geometry
  train_slicesel.py        measurement-slice selector (one model per view)
  test_eval.py             end-to-end evaluation of all configurations (val or test split)
  auto_eval.py             fully automatic pipeline (slice selection -> locator -> endpoints)
  holdout_eval.py          vendor and acquisition-period hold-out evaluation
  extra_analysis.py        subgroups, split-conformal intervals, failure analysis
  reader_analysis.py, paper_results_ref_orig.py   reader study analysis (noninferiority, kappa)
  paper_table2.py, make_test_figures.py           manuscript tables and figures
data/README.md             expected local data layout (data not included)
```

## Key parameters (as reported in the paper)

| Step | Parameter | Value | Code |
|---|---|---|---|
| Label QC | Caliper length vs recorded value | within 1 mm | `build_labels.py` (`TOL`) |
| Split | Patient level, stratified by morphology | 70 : 15 : 15 | `build_labels.py` |
| Intensity | Normalization | 1st–99.5th percentile to [0, 1], clip 1.2 | `train.py`, `train_slicesel.py` |
| Locator | Input | whole slice, 0.8 mm/px, 320 × 320 (256-mm FOV), output stride 4 | `train.py` (`LOC_MM`, `LOC_PX`) |
| Endpoint model | Input | 32-mm crop, 0.125 mm/px, 256 × 256, output stride 2 | `train.py` (`CROP_MM`, `KP_PX`) |
| Decoder | FPN | 96 channels, two 3 × 3 conv + BN + ReLU | `train.py` |
| Coordinates | DSNT | spatial softmax expectation; JS regularizer to Gaussian, SD 2 output px | `train.py` (`gauss_reg`) |
| Augmentation | Geometry / intensity | rotation ±10°, scale ±10%, ×0.85–1.15, offset ±0.08, gamma 0.8–1.25, coronal flip 50% | `train.py` |
| Crop jitter | Training | SD 1.5 mm (endpoint model); ±30 px (locator) | `train.py` |
| Optimization | AdamW, one-cycle (10% warm-up) | lr 1e-3 heads, 4e-4 CNN / 5e-5 ViT encoder; wd 1e-4; batch 24; bfloat16 | `train.py` |
| Epochs | Locator / endpoint model | 60 / 100 | `train.py` |
| Morphology | Loss | cross-entropy, label smoothing 0.1, dropout 0.3; weight 0.3 with inverse-frequency class weights (main) | `train.py` |
| Report labels | Loss weight | 0.1 | `train.py` (`--report_w`) |
| Ensemble | Seeds | 0 and 1, averaged | `test_eval.py` |
| Slice selector | Input | 3 adjacent slices, 64-mm crop, 0.25 mm/px; 3-mm center jitter | `train_slicesel.py` |
| Slice selector | Training | soft target 0.8 / 0.1 / 0.1; lr 2e-4 encoder, 1e-3 heads; 30 epochs; accumulation 4 | `train_slicesel.py` |
| Slice selection | Inference | Gaussian smoothing along slices, SD 1.5 mm (≥ 0.5 slice) | `auto_eval.py` (`SMOOTH_MM`) |
| Series matching | NCC threshold | > 0.98 | `build_series.py` |
| Statistics | Bootstrap | 2,000 patient-level resamples, percentile 95% CI | `test_eval.py`, `reader_analysis.py` |
| Reader study | Noninferiority margin | 0.2 mm | `paper_results_ref_orig.py` (`MARGIN`) |
| Conformal | Split-conformal | calibrated on validation residuals, 90% / 95% | `extra_analysis.py` |

## Usage

Run the scripts from `src/`. Outputs are written to `../runs/`.

```bash
pip install -r requirements.txt
cd src
python extract_calipers.py && python measure_sag.py && python build_labels.py   # labels.csv
python extract_report_labels.py                                                 # optional report labels
python train.py loc --enc effb0 --seed 0                                        # locator
python train.py kp S --enc r50 --morph_w 0.3 --balanced --report_w 0.1 --seed 0 # sagittal endpoints + morphology
python train.py kp C --enc r50 --morph_w 0.3 --balanced --report_w 0.1 --seed 0 # coronal endpoint + morphology
python test_eval.py val                                                         # model selection on validation
python build_series.py && python build_geom.py && python train_slicesel.py S --seed 0
python auto_eval.py --split val
```

The test split is evaluated once, after all choices are fixed (`python test_eval.py test`, `python auto_eval.py --split test`).

Pretrained encoder weights are loaded from the local Hugging Face cache (`~/.cache/huggingface/hub`): timm, smp-hub ResNet50, DINOv3 and RAD-DINO. BrainSegFounder weights go in `weights/`.

## Notes

- No patient images, identifiers, measurements or trained weights are distributed.
- License: [to be added]
- Citation: [to be added after publication]
