# CAD-to-Real Assembly Part Presence Verification

A modular, CPU-only computer vision pipeline that checks, for every part listed in the CAD JSON, whether it is **PRESENT**, **ABSENT**, **UNCERTAIN** or **NOT_VISIBLE** in a real photograph.

## Result on the sample (`0000`)
| Status | Count | Notes |
|---|---|---|
| PRESENT | 6 | Box, Side cover-1, Bolts_M8_3, Bolts_M8_4, Bolts_M10_1, Bolts_M10_5 |
| ABSENT | 2 | **Bolts_M8_1, Bolts_M8_2** (the two empty top holes in the plate) |
| UNCERTAIN | 14 | Tiny slivers (< 3000 px): not scored, never called ABSENT |
| NOT_VISIBLE | 10 | Fully hidden in the CAD view (zero mask area) |

![Result](outputs/0000_result.png)

Green = present, red = absent, amber = uncertain. Per-part scores are in `outputs/0000_report.json` and `outputs/0000_scores.png`.

## Problem Statements
- **Problem 1 (working code):** this repository (`run.py`, `src/`).
- **Problem 2 (architecture for location and dimension checks):** [`docs/architecture.md`](docs/architecture.md) and the diagram [`docs/architecture.png`](docs/architecture.png). A small prototype is in `src/location_check.py`.

## Approach
1. **Load** the CAD render, the real photo, the stencil mask (part IDs in the red channel) and the JSON. One binary mask per part is cleaned with morphological closing.
2. **Align** the CAD to the real image. Identity, GrabCut homography and ECC homography are compared, and the best one is kept (see below).
3. **Status rules:** area = 0 -> `NOT_VISIBLE`; area < 3000 px -> `UNCERTAIN`; otherwise the part is scored.
4. **Scoring:** large parts use normalised SSIM plus boundary-edge recall. Fasteners (3000-50,000 px) use boundary-edge recall (0.45), interior gradient (0.25), LAB ring contrast against the surrounding plate (0.15) and real-vs-CAD edge correlation (0.15). The weights are hand-chosen, not learned.
5. **Decision:** thresholds come from the largest gap in the sorted scores, with an UNCERTAIN band around the midpoint.
6. **Visualise:** numbered markers on both images, a legend, a summary panel, zoomed crops of absent parts and a JSON report.

## How to Run
```bash
pip install -r requirements.txt
# Optional: pip install -r requirements-optional.txt
python run.py --data data --out outputs --validate   # about 1 minute
./run_all.sh                                          # also stress, ablation, location (about 4 minutes)
```
Individual modes: `python run.py --data data --out outputs --validate [--stress] [--ablate] [--location]`.

## Repository Layout
`run.py` (CLI), `src/` (data_loader, alignment, scoring, visualization, stress_test, ablation, location_check), `validate.py`, `data/` (sample inputs), `outputs/` (results), `docs/` (architecture).

## Alignment Comparison (`0000`)
| Method | Edge-IoU | Mask-IoU |
|---|---|---|
| **Identity (chosen)** | **0.5479** | **0.9776** |
| Homography (GrabCut) | 0.4188 | 0.9697 |
| ECC Homography | 0.5244 | 0.9653 |

Identity was kept because the CAD silhouette already overlaps the real box well (Mask-IoU 0.98) and neither homography nor ECC improved on it. Edge-IoU is only about 0.55, so the fit is good but not exact.

## Why These Thresholds
`ABSENT <= 0.2644` and `PRESENT >= 0.3244`. They are derived automatically from the largest gap in the sorted scores (0.179 for Bolts_M8_2 vs 0.410 for Bolts_M10_1), with a +/-0.03 UNCERTAIN band around the midpoint (0.2944).

## Validation (`0000`)
| Part | Expected | Predicted | Score | Result |
|---|---|---|---|---|
| Bolts_M8_1 | ABSENT | ABSENT | 0.132 | PASS |
| Bolts_M8_2 | ABSENT | ABSENT | 0.179 | PASS |
| Bolts_M8_3 | PRESENT | PRESENT | 0.471 | PASS |
| Bolts_M8_4 | PRESENT | PRESENT | 0.444 | PASS |
| Bolts_M10_1 | PRESENT | PRESENT | 0.410 | PASS |
| Bolts_M10_5 | PRESENT | PRESENT | 0.541 | PASS |
| Box | PRESENT | PRESENT | 0.653 | PASS |
| Side cover-1 | PRESENT | PRESENT | 0.558 | PASS |

False ABSENT on hidden or sliver parts: 0.

**Caveat:** the expected labels come from my visual inspection of the photo, and the thresholds were derived from the same 8 scored parts. This is a consistency check, not an independent accuracy measurement. The 1.00 precision and recall should not be read as generalisable.

## Synthetic Stress Test (`n=30` variants)
20 "fake-absent" variants (bolt inpainted away, plus photometric perturbations) and 10 "fake-present" variants (a bolt crop pasted into an empty hole).
- All 20 fake-absent variants were labelled correctly (tn=20, fp=0).
- All 10 pasted-bolt variants were missed (tp=0, fn=10).
- Accuracy 0.667, ROC-AUC 0.67, PRESENT-class precision and recall 0.0.
- The pasted crops likely look unrealistic (no matching lighting, perspective or boundary edges), but this was not verified. The result suggests the scorer depends on edge agreement with the CAD render. This is the main known weakness.

## Ablation (on the stress set; indicative, not conclusive)
Dropping `interior_grad` lowers AUC from 0.67 to 0.36, so it carries most of the signal. Dropping `edge_sim` raises AUC to 0.755, which suggests that metric adds noise. With only 30 variants these differences are not statistically conclusive. Weight changes of +/-20% change no statuses on the real image, and changing `min_area` to 1500 or 6000 px changes 2 statuses each.

## Mini Problem 2 Location Check (`--location`) - prototype only
Bolt centres come from an edge-based geometric fit. When the fit is missing or more than 50 px from the CAD centre, the bolt is reported as `NOT_MEASURED` (the case for Bolts_M10_1 and Bolts_M10_5). For Bolts_M8_3 and Bolts_M8_4 the detected offsets are 3.73 mm and 2.46 mm (22.8 and 15.1 px) and are flagged MISPLACED. This is most likely detector and residual-alignment noise, not a confirmed defect. The mm values use an assumed 300 mm Box width and a near-planar view, so this is only a proof of concept.

## Limitations
- **Single-sample validation:** one image and 8 visually labelled parts. See the caveat above.
- **Single-view occlusion:** 10 parts are hidden and 14 are slivers. A second camera view is needed for full coverage.
- **Weak robustness:** the pasted-bolt stress test has recall 0.
- **2D registration:** homography and ECC cannot correct large out-of-plane viewpoint changes, which would need 6-DoF PnP.
- **Hand-set weights:** the score weights and the 3000 px sliver cut-off are not learned or calibrated on a large set.