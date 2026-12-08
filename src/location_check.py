"""Mini Problem 2 Demo: 2D location offset check (pixels -> mm) for present fasteners."""

from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import PartInfo
from src.scoring import PartResult, _geometric_bolt_check

# ASSUMPTION: Physical width of the Box in mm (used for pixel-to-mm scale on near-planar view).
ASSUMED_BOX_WIDTH_MM = 300.0
DEFAULT_TOLERANCE_MM = 2.0


def run_location_check(
    real_bgr: np.ndarray,
    parts: List[PartInfo],
    results: List[PartResult],
    out_png: str,
    box_width_mm: float = ASSUMED_BOX_WIDTH_MM,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
) -> Dict[str, object]:
    """Check detected vs expected CAD center for each PRESENT fastener."""
    part_map = {p.pixel_value: p for p in parts}
    box_part = max([p for p in parts if p.area > 0], key=lambda p: p.area)
    ys_b, xs_b = np.where(box_part.mask > 0)
    box_width_px = float(xs_b.max() - xs_b.min())
    mm_per_px = box_width_mm / max(box_width_px, 1.0)

    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)

    loc_results = []
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(real_rgb)

    for r in results:
        if r.status != "PRESENT" or r.area > 50_000:
            continue
        p = part_map[r.pixel_value]
        ys, xs = np.where(p.mask > 0)
        cad_cx, cad_cy = float(xs.mean()), float(ys.mean())
        _, _, det_center = _geometric_bolt_check(real_gray, p.mask)
        measured = not (det_center is None or np.hypot(det_center[0] - cad_cx, det_center[1] - cad_cy) > 50.0)
        if not measured:
            # No reliable detection: do NOT report a fake 0 mm offset.
            ax.plot(cad_cx, cad_cy, "o", color="cyan", markersize=6)
            ax.text(cad_cx + 25, cad_cy - 15, f"{r.name}: NOT MEASURED", color="white", fontsize=8.5,
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor="#888888", alpha=0.85, edgecolor="none"))
            loc_results.append({"name": r.name, "cad_center_px": [round(cad_cx, 1), round(cad_cy, 1)],
                                "detected_center_px": None, "offset_px": None, "offset_mm": None,
                                "status": "NOT_MEASURED"})
            continue
        det_cx, det_cy = det_center

        offset_px = float(np.hypot(det_cx - cad_cx, det_cy - cad_cy))
        offset_mm = offset_px * mm_per_px
        loc_status = "OK" if offset_mm <= tolerance_mm else "MISPLACED"
        color = "#00cc00" if loc_status == "OK" else "#ee2222"

        ax.plot(cad_cx, cad_cy, "o", color="cyan", markersize=6, label="CAD expected" if not loc_results else "")
        ax.plot(det_cx, det_cy, "x", color=color, markersize=8, markeredgewidth=2)
        ax.annotate(
            "",
            xy=(det_cx, det_cy),
            xytext=(cad_cx, cad_cy),
            arrowprops=dict(arrowstyle="->", color=color, lw=2),
        )
        ax.text(
            det_cx + 25,
            det_cy - 15,
            f"{r.name}: {offset_mm:.2f} mm ({loc_status})",
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.85, edgecolor="none"),
        )
        loc_results.append(
            {
                "name": r.name,
                "cad_center_px": [round(cad_cx, 1), round(cad_cy, 1)],
                "detected_center_px": [round(det_cx, 1), round(det_cy, 1)],
                "offset_px": round(offset_px, 2),
                "offset_mm": round(offset_mm, 2),
                "status": loc_status,
            }
        )

    ax.set_title(
        f"Location Check (Assumed Box Width = {box_width_mm:.0f} mm, Tol <= {tolerance_mm:.1f} mm)",
        fontsize=12,
        fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    return {
        "assumed_box_width_mm": box_width_mm,
        "mm_per_px": round(mm_per_px, 5),
        "tolerance_mm": tolerance_mm,
        "fasteners": loc_results,
    }
