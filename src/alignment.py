"""CAD-to-Real image alignment using GrabCut silhouette + Homography + ECC."""

from typing import Dict, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _edge_iou(real_gray: np.ndarray, cad_gray: np.ndarray, fg_mask: np.ndarray) -> float:
    """Compute dilated Canny edge IoU between real and CAD inside fg_mask."""
    fg = fg_mask > 0
    if fg.sum() == 0:
        return 0.0
    e_real = cv2.Canny(real_gray, 50, 150) > 0
    e_cad = cv2.Canny(cad_gray, 50, 150) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    e_real_d = cv2.dilate(e_real.astype(np.uint8), k) > 0
    e_cad_d = cv2.dilate(e_cad.astype(np.uint8), k) > 0
    inter = np.logical_and(e_real_d, e_cad_d) & fg
    union = np.logical_or(e_real_d, e_cad_d) & fg
    return float(inter.sum()) / max(float(union.sum()), 1.0)


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = m1 > 0
    b2 = m2 > 0
    inter = np.logical_and(b1, b2).sum()
    union = np.logical_or(b1, b2).sum()
    return float(inter) / max(float(union), 1.0)


def _segment_real_box(real_bgr_small: np.ndarray, cad_fg_small: np.ndarray) -> np.ndarray:
    """Segment the real box silhouette using GrabCut seeded by the CAD foreground mask."""
    gc_mask = np.full(cad_fg_small.shape, cv2.GC_BGD, dtype=np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(cad_fg_small, k_dil) > 0
    eroded = cv2.erode(cad_fg_small, k_ero) > 0

    gc_mask[dilated] = cv2.GC_PR_BGD
    gc_mask[cad_fg_small > 0] = cv2.GC_PR_FGD
    gc_mask[eroded] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(real_bgr_small, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)

    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Keep largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(labels == largest, 255, 0).astype(np.uint8)
    return fg


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _contour_quad(mask: np.ndarray) -> np.ndarray:
    """Extract 4 ordered corner points from the largest contour of a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) == 4:
        return _order_quad_points(approx)
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    return _order_quad_points(box)


def align_cad_to_real(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    mask_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Register CAD and its mask to the Real image via GrabCut + Homography + ECC.

    Returns: (aligned_cad_bgr, aligned_mask_2d, align_info_dict)
    """
    h, w = real_bgr.shape[:2]
    if cad_bgr.shape[:2] != (h, w):
        cad_bgr = cv2.resize(cad_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_2d = cv2.resize(mask_2d, (w, h), interpolation=cv2.INTER_NEAREST)

    scale = 0.25
    r_small_bgr = cv2.resize(real_bgr, (0, 0), fx=scale, fy=scale)
    r_small_g = cv2.cvtColor(r_small_bgr, cv2.COLOR_BGR2GRAY)
    c_small_g = cv2.resize(cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY), (0, 0), fx=scale, fy=scale)
    cad_fg_small = cv2.resize(((mask_2d > 0).astype(np.uint8) * 255), (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    real_fg_small = _segment_real_box(r_small_bgr, cad_fg_small)
    before_edge_iou = _edge_iou(r_small_g, c_small_g, cad_fg_small)
    before_mask_iou = _mask_iou(real_fg_small, cad_fg_small)

    # Initial homography from 4-corner box contours
    cad_quad = _contour_quad(cad_fg_small)
    real_quad = _contour_quad(real_fg_small)
    H_small, _ = cv2.findHomography(cad_quad, real_quad, cv2.RANSAC, 5.0)
    if H_small is None:
        H_small = np.eye(3, dtype=np.float32)
    else:
        H_small = H_small.astype(np.float32)

    # Refine with ECC MOTION_HOMOGRAPHY on blurred edge maps
    r_edge = cv2.GaussianBlur(cv2.Canny(r_small_g, 40, 120).astype(np.float32), (5, 5), 0)
    c_edge = cv2.GaussianBlur(cv2.Canny(c_small_g, 40, 120).astype(np.float32), (5, 5), 0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)

    def _eval_h(H_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        S = np.diag([scale, scale, 1.0]).astype(np.float32)
        S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0]).astype(np.float32)
        H_f = S_inv @ H_mat @ S
        a_cad = cv2.warpPerspective(cad_bgr, H_f, (w, h), flags=cv2.INTER_LINEAR)
        a_msk = cv2.warpPerspective(mask_2d, H_f, (w, h), flags=cv2.INTER_NEAREST)
        c_sm = cv2.resize(cv2.cvtColor(a_cad, cv2.COLOR_BGR2GRAY), (0, 0), fx=scale, fy=scale)
        fg_sm = cv2.resize(((a_msk > 0).astype(np.uint8) * 255), (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        return a_cad, a_msk, _edge_iou(r_small_g, c_sm, fg_sm), _mask_iou(real_fg_small, fg_sm)

    cad_hom, msk_hom, hom_e_iou, hom_m_iou = _eval_h(H_small)

    ecc_e_iou, ecc_m_iou = hom_e_iou, hom_m_iou
    cad_ecc, msk_ecc = cad_hom, msk_hom
    try:
        _, H_ecc = cv2.findTransformECC(
            r_edge, c_edge, H_small.copy(), cv2.MOTION_HOMOGRAPHY, criteria
        )
        cad_ecc, msk_ecc, ecc_e_iou, ecc_m_iou = _eval_h(H_ecc)
    except cv2.error:
        pass

    candidates = [
        ("identity", cad_bgr, mask_2d, before_edge_iou, before_mask_iou, "Identity retained: already aligned (highest Edge-IoU & Mask-IoU)"),
        ("homography", cad_hom, msk_hom, hom_e_iou, hom_m_iou, "Homography won: highest Edge-IoU & Mask-IoU"),
        ("ecc_homography", cad_ecc, msk_ecc, ecc_e_iou, ecc_m_iou, "ECC homography won: highest Edge-IoU & Mask-IoU"),
    ]
    best = max(candidates, key=lambda c: (c[3] + c[4]))
    method, aligned_cad, aligned_mask, after_edge_iou, after_mask_iou, reason = best

    info = {
        "method": method,
        "reason": reason,
        "before_edge_iou": round(before_edge_iou, 4),
        "after_edge_iou": round(after_edge_iou, 4),
        "before_mask_iou": round(before_mask_iou, 4),
        "after_mask_iou": round(after_mask_iou, 4),
        "table": {
            "identity": {"edge_iou": round(before_edge_iou, 4), "mask_iou": round(before_mask_iou, 4)},
            "homography": {"edge_iou": round(hom_e_iou, 4), "mask_iou": round(hom_m_iou, 4)},
            "ecc_homography": {"edge_iou": round(ecc_e_iou, 4), "mask_iou": round(ecc_m_iou, 4)},
        },
    }
    return aligned_cad, aligned_mask, info


def save_alignment_preview(
    real_bgr: np.ndarray,
    cad_before_bgr: np.ndarray,
    cad_after_bgr: np.ndarray,
    align_info: Dict[str, object],
    out_path: str,
) -> None:
    """Save side-by-side Before vs After CAD edge overlays on Real."""
    real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)

    def _overlay_edges(cad_bgr: np.ndarray) -> np.ndarray:
        edges = cv2.Canny(cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        vis = real_rgb.copy()
        vis[edges > 0] = (0, 255, 255)  # Cyan in RGB
        return vis

    vis_before = _overlay_edges(cad_before_bgr)
    vis_after = _overlay_edges(cad_after_bgr)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    t = align_info["table"]
    fig.suptitle(
        f"Alignment Comparison — {align_info['reason']}\n"
        f"Identity: Edge={t['identity']['edge_iou']:.4f}, Mask={t['identity']['mask_iou']:.4f}  |  "
        f"Homography: Edge={t['homography']['edge_iou']:.4f}, Mask={t['homography']['mask_iou']:.4f}  |  "
        f"ECC: Edge={t['ecc_homography']['edge_iou']:.4f}, Mask={t['ecc_homography']['mask_iou']:.4f}",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].imshow(vis_before)
    axes[0].set_title(
        f"Before Alignment\nEdge-IoU={align_info['before_edge_iou']:.4f} | Mask-IoU={align_info['before_mask_iou']:.4f}",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].axis("off")

    axes[1].imshow(vis_after)
    axes[1].set_title(
        f"After Alignment ({align_info['method']})\nEdge-IoU={align_info['after_edge_iou']:.4f} | Mask-IoU={align_info['after_mask_iou']:.4f}",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
