"""Visualization: result overlay with numbered legend, score bar chart, absent zooms, and JSON report."""

import json
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from src.data_loader import PartInfo
from src.scoring import PartResult


STATUS_COLORS_RGB = {
    "PRESENT": (0, 210, 0),
    "ABSENT": (230, 30, 30),
    "UNCERTAIN": (255, 180, 0),
}

STATUS_HEX = {
    "PRESENT": "#00cc00",
    "ABSENT": "#ee2222",
    "UNCERTAIN": "#ffaa00",
    "NOT_VISIBLE": "#888888",
}


def _overlay_masks(
    img_rgb: np.ndarray,
    parts: List[PartInfo],
    results: List[PartResult],
    alpha: float = 0.35,
) -> np.ndarray:
    """Overlay colored part masks and contours onto an RGB image (skipping NOT_VISIBLE)."""
    out = img_rgb.astype(np.float32).copy()
    part_map = {p.pixel_value: p for p in parts}

    for r in results:
        if r.status == "NOT_VISIBLE":
            continue
        p = part_map.get(r.pixel_value)
        if p is None or p.area == 0:
            continue
        color = np.array(STATUS_COLORS_RGB[r.status], dtype=np.float32)
        m = p.mask > 0
        a = 0.12 if p.area > 100_000 else alpha
        out[m] = out[m] * (1.0 - a) + color * a

        contours, _ = cv2.findContours(p.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = 5 if r.status == "ABSENT" else 3
        cv2.drawContours(out, contours, -1, color.tolist(), thickness=thickness)

    return np.clip(out, 0, 255).astype(np.uint8)


def save_result_figure(
    sample_name: str,
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    parts: List[PartInfo],
    results: List[PartResult],
    out_path: str,
) -> None:
    """Save [Real | CAD | Legend & Summary] with numbered markers so no text overlaps."""
    real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
    cad_rgb = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2RGB)

    real_ov = _overlay_masks(real_rgb, parts, results)
    cad_ov = _overlay_masks(cad_rgb, parts, results)

    fig = plt.figure(figsize=(21, 8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.55], wspace=0.06)
    ax_real = fig.add_subplot(gs[0, 0])
    ax_cad = fig.add_subplot(gs[0, 1])
    ax_leg = fig.add_subplot(gs[0, 2])

    ax_real.imshow(real_ov)
    ax_real.set_title(f"{sample_name} — Real Image (Presence Overlay)", fontsize=13, fontweight="bold")
    ax_real.axis("off")

    ax_cad.imshow(cad_ov)
    ax_cad.set_title(f"{sample_name} — CAD Render (Presence Overlay)", fontsize=13, fontweight="bold")
    ax_cad.axis("off")

    # Numbered markers for scorable parts (PRESENT / ABSENT)
    part_map = {p.pixel_value: p for p in parts}
    scorable = [r for r in results if r.status in ("PRESENT", "ABSENT")]
    legend_lines = []
    for idx, r in enumerate(scorable, start=1):
        p = part_map[r.pixel_value]
        ys, xs = np.where(p.mask > 0)
        cx, cy = float(xs.mean()), float(ys.mean())
        # Offset Box & Side cover-1 slightly so they don't collide at center
        if r.name == "Box":
            cy -= 120
        elif r.name == "Side cover-1":
            cy += 120

        c_hex = STATUS_HEX[r.status]
        for ax in (ax_real, ax_cad):
            ax.text(
                cx,
                cy,
                str(idx),
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="circle,pad=0.25", facecolor=c_hex, alpha=0.9, edgecolor="white", linewidth=1),
            )
        legend_lines.append((idx, r, c_hex))

    # Right panel: Legend & Summary
    ax_leg.axis("off")
    n_pres = sum(1 for r in results if r.status == "PRESENT")
    n_abs = sum(1 for r in results if r.status == "ABSENT")
    n_unc = sum(1 for r in results if r.status == "UNCERTAIN")
    n_nv = sum(1 for r in results if r.status == "NOT_VISIBLE")
    absent_names = [r.name for r in results if r.status == "ABSENT"]

    summary_txt = (
        f"SUMMARY ({len(results)} total parts)\n"
        f"  PRESENT:     {n_pres}\n"
        f"  ABSENT:      {n_abs}\n"
        f"  UNCERTAIN:   {n_unc} (slivers)\n"
        f"  NOT_VISIBLE: {n_nv} (occluded)\n\n"
        f"ABSENT PARTS:\n  " + (", ".join(absent_names) if absent_names else "None")
    )
    ax_leg.text(
        0.02,
        0.98,
        summary_txt,
        transform=ax_leg.transAxes,
        fontsize=10,
        fontfamily="monospace",
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f4f4f4", edgecolor="#cccccc"),
    )

    y_pos = 0.66
    ax_leg.text(0.02, y_pos, "SCORED PARTS LEGEND:", transform=ax_leg.transAxes, fontsize=10, fontweight="bold", va="top")
    y_pos -= 0.045
    for idx, r, c_hex in legend_lines:
        ax_leg.text(
            0.02,
            y_pos,
            f"[{idx}] {r.name:<15} {r.status:<7} ({r.confidence:.2f})",
            transform=ax_leg.transAxes,
            fontsize=9.5,
            fontfamily="monospace",
            color=c_hex,
            fontweight="bold",
            va="top",
        )
        y_pos -= 0.045

    legend_patches = [
        mpatches.Patch(color="#00cc00", label="PRESENT"),
        mpatches.Patch(color="#ee2222", label="ABSENT"),
        mpatches.Patch(color="#ffaa00", label="UNCERTAIN (sliver)"),
    ]
    ax_leg.legend(handles=legend_patches, loc="lower left", fontsize=9.5, frameon=True)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_scores_chart(
    results: List[PartResult],
    thresh_absent: float,
    thresh_present: float,
    out_path: str,
) -> None:
    """Save bar chart of scorable part scores with PRESENT/ABSENT thresholds."""
    scorable = [r for r in results if r.status in ("PRESENT", "ABSENT", "UNCERTAIN") and r.area >= 3000]
    scorable.sort(key=lambda r: r.confidence)

    names = [r.name for r in scorable]
    scores = [r.confidence for r in scorable]
    colors = [STATUS_HEX[r.status] for r in scorable]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, scores, color=colors, edgecolor="#333333", height=0.6)
    ax.axvline(thresh_absent, color="#ee2222", linestyle="--", linewidth=1.8, label=f"ABSENT <= {thresh_absent:.3f}")
    ax.axvline(thresh_present, color="#00aa00", linestyle="--", linewidth=1.8, label=f"PRESENT >= {thresh_present:.3f}")
    ax.axvspan(thresh_absent, thresh_present, color="#ffaa00", alpha=0.15, label="UNCERTAIN band")

    for bar, sc in zip(bars, scores):
        ax.text(sc + 0.015, bar.get_y() + bar.get_height() / 2, f"{sc:.3f}", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Presence Confidence Score", fontsize=11, fontweight="bold")
    ax.set_title("Per-Part Presence Scores & Data-Driven Thresholds", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_absent_zooms(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    parts: List[PartInfo],
    results: List[PartResult],
    out_path: str,
) -> None:
    """Save zoomed Real vs CAD crops for each ABSENT part."""
    absent_results = [r for r in results if r.status == "ABSENT"]
    if not absent_results:
        return

    part_map = {p.pixel_value: p for p in parts}
    real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
    cad_rgb = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2RGB)
    h, w = real_rgb.shape[:2]

    n = len(absent_results)
    fig, axes = plt.subplots(n, 2, figsize=(8, 3.8 * n))
    if n == 1:
        axes = np.array([axes])

    for row, r in enumerate(absent_results):
        p = part_map[r.pixel_value]
        ys, xs = np.where(p.mask > 0)
        pad = 60
        y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
        x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)

        r_crop = real_rgb[y1:y2, x1:x2].copy()
        c_crop = cad_rgb[y1:y2, x1:x2].copy()
        m_crop = p.mask[y1:y2, x1:x2]
        contours, _ = cv2.findContours(m_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(r_crop, contours, -1, (230, 30, 30), 3)
        cv2.drawContours(c_crop, contours, -1, (230, 30, 30), 3)

        axes[row, 0].imshow(r_crop)
        axes[row, 0].set_title(f"{r.name} — Real (ABSENT, score={r.confidence:.3f})", fontsize=10, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(c_crop)
        axes[row, 1].set_title(f"{r.name} — CAD Expected Location", fontsize=10, fontweight="bold")
        axes[row, 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_json_report(
    sample_name: str,
    align_info: Dict[str, object],
    thresholds: Tuple[float, float],
    results: List[PartResult],
    out_path: str,
) -> None:
    """Save per-part presence report as JSON."""
    payload = {
        "sample": sample_name,
        "alignment": align_info,
        "thresholds": {
            "absent_max": thresholds[0],
            "present_min": thresholds[1],
        },
        "summary": {
            "total_parts": len(results),
            "present": sum(1 for r in results if r.status == "PRESENT"),
            "absent": sum(1 for r in results if r.status == "ABSENT"),
            "uncertain": sum(1 for r in results if r.status == "UNCERTAIN"),
            "not_visible": sum(1 for r in results if r.status == "NOT_VISIBLE"),
        },
        "deep_feature_status": "skipped (torch not installed)",
        "parts": [
            {
                "name": r.name,
                "pixel_value": r.pixel_value,
                "area_px": r.area,
                "status": r.status,
                "confidence": r.confidence,
                "geometry_found": r.geometry_found,
                "geometry_fit": r.geometry_fit,
                "context": r.context,
                "metrics": r.metrics,
            }
            for r in results
        ],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
