# Architecture: Location & Dimension Verification (CAD vs. Real)

## 1. System Overview
Extending the 2D presence pipeline to verify **3D location** and **physical dimensions (mm)** requires calibrated image acquisition, 6-DoF CAD-to-image registration, real-image instance segmentation, and metric tolerance checking.

![Architecture Diagram](architecture.png)

```mermaid
flowchart LR
    A["Image Acquisition<br/>(Calibrated Camera + Fixture)"] --> B["6-DoF Pose Estimation<br/>(PnP / Render-and-Compare)"]
    B --> C["CAD Projection<br/>(Expected Masks & Keypoints)"]
    A --> D["Real Instance Segmentation<br/>(YOLO-Seg / Mask R-CNN / SAM)"]
    C --> E["Per-Part Geometric Comparison<br/>(IoU, Centroid, Hausdorff, BBox)"]
    D --> E
    E --> F["Pixel-to-mm Conversion<br/>(Intrinsics + Pose / Scale Marker)"]
    F --> G["Tolerance Decision<br/>(OK / Misplaced / Wrong Size / Missing)"]
    G --> H["Deviation Heatmap & Report"]
```

## 2. Pipeline Stages
1. **Image Acquisition**: Fixed industrial camera with known intrinsics ($K$, distortion coefficients) obtained via checkerboard calibration, rigid part fixture, and diffuse ring/bar lighting to suppress specular glare.
2. **6-DoF Pose Estimation / Registration**: Estimate the assembly's 6-DoF pose $(R, t)$ relative to the camera using PnP (2D–3D correspondences from keypoints/edges) refined by edge-based render-and-compare.
3. **Real-Image Instance Segmentation**: Segment each physical part in the real photo using a fine-tuned **YOLO-Seg** or **Mask R-CNN** (or **SAM** prompted by projected CAD bounding boxes).
4. **Per-Part Geometric Comparison**: Mask IoU, symmetric Chamfer / 95th-percentile Hausdorff distance, centroid offset $(\Delta x, \Delta y)$, orientation offset $\Delta\theta$, and oriented bounding-box dimensions $(w, h)$.
5. **Pixel-to-mm Conversion**: Using camera intrinsics $K$ and estimated depth $Z$ from the 6-DoF pose (or a co-planar scale marker), convert pixel errors to millimeters: $\Delta X_{\text{mm}} = \Delta u \cdot Z / f_x$.
6. **Tolerance-Based Decision**: Classify each part as `OK`, `MISPLACED` ($\|\Delta c\|_{\text{mm}} > \tau_{\text{pos}}$), `WRONG_SIZE` ($\|\Delta d\|_{\text{mm}} > \tau_{\text{dim}}$), or `MISSING` ($\text{IoU} < \tau_{\text{iou}}$).
7. **Reporting & Visualization**: Render per-part deviation heatmaps (color-coded by mm error) alongside JSON inspection logs.

## 3. Applied to This Dataset
- **Perspective Tilt**: `BG_00.png` is not strictly fronto-parallel, so a homography (for planar faces like `Side cover-1`) or 6-DoF PnP (for the full 3D `Box`) is required before metric measurement.
- **Scale Calibration**: Use the known CAD `Box` width/height in mm (or a co-planar fiducial marker) to compute the pixel-to-mm scale factor.
- **Example Tolerances**: Bolt center offset $\le 1.5\text{ mm}$; M8/M10 bolt head across-flats within $\pm 0.5\text{ mm}$.
- **Multi-View Requirement**: 10 parts in `0000.json` are completely occluded (`NOT_VISIBLE`) and 14 are tiny slivers (`UNCERTAIN`) in this single view; a second orthogonal/rear camera view is required for 100% assembly coverage.

## 4. Alternative Approaches & Synthetic Data
- **RGB-D / Stereo + ICP**: Capture point clouds and align directly to the 3D CAD mesh via ICP, eliminating 2D scale ambiguity.
- **Multi-View Capture**: Synchronized cameras around the fixture resolve single-view occlusions.
- **PatchCore**: Memory-bank anomaly detection for unmodeled defects without per-part CAD masks.
- **Synthetic Data (Domain Randomization)**: Render CAD in Blender/Isaac Sim with randomized HDRI lighting, metallic/roughness materials, and backgrounds to train YOLO-Seg / Mask R-CNN.

## 5. Metrics, Targets & Roadmap
| Metric | Target | Notes |
|---|---|---|
| Presence Precision / Recall | $\ge 0.98$ / $\ge 0.98$ | Per scorable part |
| Mean Position Error | $\le 0.5\text{ mm}$ | Centroid offset vs. CAD |
| Mean Dimension Error | $\le 0.3\text{ mm}$ | Across-flats / OBB size |
| Latency (GPU / CPU) | $\le 150\text{ ms}$ / $\le 2\text{ s}$ | Per-frame inspection |

**Roadmap**:
- **Phase 0 (Implemented Demo)**: `src/location_check.py` (`--location`) measures 2D fastener center offsets in mm using an assumed `Box` width (`300 mm`) on a near-planar view.
- **Phase 1**: Calibrated 2D fixture with a physical checkerboard/scale target + SAM/YOLO-Seg + tolerances from the engineering drawing.
- **Phase 2**: 6-DoF PnP + domain-randomized synthetic training.
- **Phase 3**: Multi-view (second camera for occluded fasteners) / RGB-D ICP metrology.
