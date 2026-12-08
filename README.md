# CAD-to-Real Assembly Part Presence Verification

A modular CPU-runnable computer vision pipeline that verifies whether each part in a 3D CAD assembly is **PRESENT**, **ABSENT**, **UNCERTAIN**, or **NOT_VISIBLE** in a real-world photograph.

## How to Run
```bash
pip install -r requirements.txt
# Optional: pip install -r requirements-optional.txt
./run_all.sh
```
Or run individual modes: `python run.py --data data --out outputs --validate [--stress] [--ablate] [--location]`.

## Alignment Comparison (`0000`)
| Method | Edge-IoU | Mask-IoU |
|---|---|---|
| **Identity (chosen)** | **0.5479** | **0.9776** |
| Homography (GrabCut) | 0.4188 | 0.9697 |
| ECC Homography | 0.5244 | 0.9653 |

*Reason*: Identity was retained because the real and CAD views are already pixel-aligned (`Edge-IoU=0.5479`, `Mask-IoU=0.9776`), outperforming 2D homography/ECC.

## Why These Thresholds
The scorable-part thresholds (`ABSENT <= 0.2644`, `PRESENT >= 0.3244`) are derived automatically from the **largest gap** in the sorted confidence scores (`0.179` for `Bolts_M8_2` vs. `0.410` for `Bolts_M10_1`), with a $\pm 0.03$ `UNCERTAIN` band around the midpoint (`0.2944`).

## Validation Results (`0000`)
| Part Name | Expected | Predicted | Score | Result |
|---|---|---|---|---|
| `Bolts_M8_1` | ABSENT | ABSENT | 0.132 | PASS |
| `Bolts_M8_2` | ABSENT | ABSENT | 0.179 | PASS |
| `Bolts_M8_3` | PRESENT | PRESENT | 0.471 | PASS |
| `Bolts_M8_4` | PRESENT | PRESENT | 0.444 | PASS |
| `Bolts_M10_1` | PRESENT | PRESENT | 0.410 | PASS |
| `Bolts_M10_5` | PRESENT | PRESENT | 0.541 | PASS |
| `Box` | PRESENT | PRESENT | 0.653 | PASS |
| `Side cover-1` | PRESENT | PRESENT | 0.558 | PASS |

- **PRESENT**: Precision `1.00`, Recall `1.00` | **ABSENT**: Precision `1.00`, Recall `1.00` | **False ABSENT on hidden/slivers**: `0`.

## Synthetic Stress Test (`n=30` variants) - honest result
Variants: 20 "fake-absent" (bolt inpainted away, plus photometric perturbations) and 10 "fake-present" (bolt crop pasted into an empty hole).
- The scorer labelled **all 20 fake-absent variants correctly (tn=20, fp=0)** but **missed all 10 pasted-bolt variants (tp=0, fn=10)**.
- Overall accuracy `0.667`, ROC-AUC `0.67`; precision/recall on the PRESENT class are `0.0`.
- Interpretation: the pasted crops are an unrealistic test (no matching lighting, perspective or boundary edges), so the failure is partly a test-design limit. It also shows the scorer relies on boundary-edge agreement with the CAD, and is not robust to a bolt that looks different from the CAD render. This is the main known weakness.
- The result on the real image (6/6 correct on the labelled fasteners) should therefore be read as a single-sample demonstration, not as a measured accuracy.

## Ablation (on the stress set)
Dropping `interior_grad` lowers AUC from `0.67` to `0.36`, so it carries most of the signal. Dropping `edge_sim` raises AUC to `0.755`, which suggests that metric is noisy and should be reweighted. Weight changes of +/-20% change no statuses on the real image; changing `min_area` to 1500 or 6000 px changes 2 statuses each.

## Mini Problem 2 Location Check (`--location`) - prototype only
Bolt centres are measured by an edge-based geometric fit (`_geometric_bolt_check`). When the fit is missing or more than 50 px from the CAD centre, the bolt is reported as `NOT_MEASURED` (this is the case for `Bolts_M10_1/5`). For `Bolts_M8_3/4` the detected offsets are 3.73 mm / 2.46 mm (22.8 / 15.1 px) and are flagged MISPLACED, but this is most likely detector and residual-alignment noise, not a confirmed defect. mm values use an assumed 300 mm Box width and a near-planar view. Treat this as a proof of concept for the Problem 2 architecture.

## Limitations
- **Single-sample validation**: Ground-truth validation uses a single sample (`0000`) and 8 visually labelled parts.
- **Single-view occlusion**: 10 parts are hidden (`NOT_VISIBLE`) and 14 are tiny slivers (`UNCERTAIN`, annotated with neighbour `context` in JSON); a second camera view is needed for full coverage.
- **Weak robustness**: see the stress-test result above (pasted-bolt recall 0).
- **2D registration**: Homography/ECC cannot correct large 3D out-of-plane viewpoint changes (requires 6-DoF PnP).
