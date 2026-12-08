"""Per-part presence scoring with image-normalized metrics and data-driven thresholds."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from src.data_loader import PartInfo


@dataclass
class PartResult:
    name: str
    pixel_value: int
    area: int
    status: str  # PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE
    confidence: float
    metrics: Dict[str, float]
    geometry_found: Optional[bool] = None
    geometry_fit: Optional[float] = None
    context: Optional[str] = None


def _safe_crop_bbox(mask: np.ndarray, pad: int = 20):
    ys, xs = np.where(mask > 0)
    h, w = mask.shape[:2]
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + pad + 1)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    return y1, y2, x1, x2


def _estimate_bg_grad_stats(real_gray: np.ndarray, parts: List[PartInfo]) -> Tuple[float, float]:
    """Estimate background plate gradient mean & std from the largest structural part (Box)."""
    box_parts = sorted([p for p in parts if p.area > 0], key=lambda p: p.area, reverse=True)
    if not box_parts:
        return 5.0, 5.0
    box_mask = box_parts[0].mask > 0
    gx = cv2.Sobel(real_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(real_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    vals = mag[box_mask]
    return float(np.mean(vals)), float(np.std(vals))


def _ring_contrast_lab(real_bgr: np.ndarray, roi_mask: np.ndarray) -> float:
    """LAB color distance between eroded part interior and surrounding ring."""
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_ring_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_ring_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))

    interior = cv2.erode(roi_mask, k_ero) > 0
    if interior.sum() < 30:
        interior = roi_mask > 0
    ring = (cv2.dilate(roi_mask, k_ring_out) > 0) & ~(cv2.dilate(roi_mask, k_ring_in) > 0)
    if ring.sum() < 30 or interior.sum() == 0:
        return 0.0

    lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean_in = lab[interior].mean(axis=0)
    mean_ring = lab[ring].mean(axis=0)
    dist = float(np.linalg.norm(mean_in - mean_ring))
    # Normalize: Delta-E ~30+ is strong contrast
    return max(0.0, min(1.0, dist / 35.0))


def _interior_grad_norm(real_gray: np.ndarray, roi_mask: np.ndarray, bg_mean: float, bg_std: float) -> float:
    """Interior gradient energy normalized by the image's own Box/plate gradient stats."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    eroded = cv2.erode(roi_mask, k) > 0
    if eroded.sum() < 30:
        eroded = roi_mask > 0
    gx = cv2.Sobel(real_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(real_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mean_g = float(np.mean(mag[eroded]))
    ref = max(bg_mean + 2.0 * bg_std, 1e-3)
    return max(0.0, min(1.0, mean_g / ref))


def _boundary_edge_recall(real_gray: np.ndarray, roi_mask: np.ndarray) -> float:
    """Fraction of the CAD part boundary supported by real Canny edges."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    boundary = (cv2.dilate(roi_mask, k) - cv2.erode(roi_mask, k)) > 0
    if boundary.sum() == 0:
        return 0.0
    edges_r = cv2.Canny(real_gray, 40, 120)
    edges_r_d = cv2.dilate(edges_r, k) > 0
    return float(np.logical_and(boundary, edges_r_d).sum()) / float(boundary.sum())


def _gradient_similarity(real_gray: np.ndarray, cad_gray: np.ndarray, roi_mask: np.ndarray) -> float:
    """Cosine similarity of Sobel gradient magnitudes within roi_mask."""
    gx_r = cv2.Sobel(real_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(real_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_r = np.hypot(gx_r, gy_r)

    gx_c = cv2.Sobel(cad_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(cad_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_c = np.hypot(gx_c, gy_c)

    m = roi_mask > 0
    vr, vc = mag_r[m], mag_c[m]
    nr, nc = float(np.linalg.norm(vr)), float(np.linalg.norm(vc))
    if nr < 1e-6 or nc < 1e-6:
        return 0.0
    return max(0.0, min(1.0, float(np.dot(vr, vc) / (nr * nc))))


def _ssim_in_mask(real_gray: np.ndarray, cad_gray: np.ndarray, roi_mask: np.ndarray) -> float:
    """Compute SSIM on mean/std-normalized grayscale crops."""
    if min(real_gray.shape[:2]) < 7:
        return 0.5
    r_f = real_gray.astype(np.float32)
    c_f = cad_gray.astype(np.float32)
    m = roi_mask > 0
    if m.sum() < 10:
        return 0.5
    r_norm = (r_f - r_f[m].mean()) / (r_f[m].std() + 1e-5)
    c_norm = (c_f - c_f[m].mean()) / (c_f[m].std() + 1e-5)
    r_u8 = np.clip((r_norm * 40 + 128), 0, 255).astype(np.uint8)
    c_u8 = np.clip((c_norm * 40 + 128), 0, 255).astype(np.uint8)
    _, ssim_map = ssim(r_u8, c_u8, full=True)
    val = float(np.mean(ssim_map[m]))
    return max(0.0, min(1.0, (val + 1.0) / 2.0))


def _geometric_bolt_check(
    real_gray: np.ndarray, roi_mask: np.ndarray
) -> Tuple[bool, float, Optional[Tuple[float, float]]]:
    """Independent edge-based hexagon/circle fit inside the dilated expected bolt region."""
    ys, xs = np.where(roi_mask > 0)
    if len(xs) == 0:
        return False, 0.0, None
    h, w = real_gray.shape[:2]
    pad = 25
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    crop = real_gray[y1:y2, x1:x2]
    cad_area = float((roi_mask > 0).sum())
    cad_r = np.sqrt(cad_area / np.pi)

    # 1. Contour approxPolyDP (5-7 vertices for hex bolt head)
    edges = cv2.Canny(cv2.GaussianBlur(crop, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_poly_score = 0.0
    best_center: Optional[Tuple[float, float]] = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.35 * cad_area or area > 2.0 * cad_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if 5 <= len(approx) <= 7:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = x1 + M["m10"] / M["m00"]
                cy = y1 + M["m01"] / M["m00"]
                area_ratio = min(area, cad_area) / max(area, cad_area)
                if area_ratio > best_poly_score:
                    best_poly_score = area_ratio
                    best_center = (float(cx), float(cy))

    # 2. HoughCircles fallback
    hough_score = 0.0
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(crop, (5, 5), 0),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, int(cad_r)),
        param1=100,
        param2=25,
        minRadius=max(10, int(0.6 * cad_r)),
        maxRadius=int(1.4 * cad_r),
    )
    if circles is not None:
        cx_c, cy_c, r_c = circles[0][0]
        hough_score = min(float(r_c), float(cad_r)) / max(float(r_c), float(cad_r))
        if best_center is None:
            best_center = (float(x1 + cx_c), float(y1 + cy_c))

    fit_quality = max(best_poly_score, hough_score)
    return fit_quality >= 0.55, round(float(fit_quality), 4), best_center


def derive_thresholds(scores: List[float], band_half_width: float = 0.03) -> Tuple[float, float]:
    """Derive (thresh_absent, thresh_present) from the largest gap in sorted scores."""
    if len(scores) < 2:
        return 0.40, 0.50
    s = sorted(scores)
    gaps = [s[i + 1] - s[i] for i in range(len(s) - 1)]
    best_i = int(np.argmax(gaps))
    mid = 0.5 * (s[best_i] + s[best_i + 1])
    return round(mid - band_half_width, 4), round(mid + band_half_width, 4)


def score_parts(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    parts: List[PartInfo],
    min_area_px: int = 3000,
    thresh_present: Optional[float] = None,
    thresh_absent: Optional[float] = None,
    fastener_weights: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[List[PartResult], Tuple[float, float]]:
    """Score each part and return (results, (thresh_absent, thresh_present))."""
    if fastener_weights is None:
        w_bnd, w_int, w_ring, w_edge = 0.45, 0.25, 0.15, 0.15
    else:
        w_bnd, w_int, w_ring, w_edge = fastener_weights

    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
    bg_mean, bg_std = _estimate_bg_grad_stats(real_gray, parts)

    raw_results: List[PartResult] = []
    scorable_scores: List[float] = []

    for p in parts:
        if p.area == 0:
            raw_results.append(
                PartResult(p.name, p.pixel_value, 0, "NOT_VISIBLE", 0.0, {"occluded": 1.0})
            )
            continue

        if p.area < min_area_px:
            raw_results.append(
                PartResult(p.name, p.pixel_value, p.area, "UNCERTAIN", 0.0, {"too_small_sliver": 1.0})
            )
            continue

        y1, y2, x1, x2 = _safe_crop_bbox(p.mask, pad=20)
        r_crop_bgr = real_bgr[y1:y2, x1:x2]
        r_crop_g = real_gray[y1:y2, x1:x2]
        c_crop_g = cad_gray[y1:y2, x1:x2]
        m_crop = p.mask[y1:y2, x1:x2]

        ring_c = _ring_contrast_lab(r_crop_bgr, m_crop)
        int_g = _interior_grad_norm(r_crop_g, m_crop, bg_mean, bg_std)
        bnd_rec = _boundary_edge_recall(r_crop_g, m_crop)
        edge_sim = _gradient_similarity(r_crop_g, c_crop_g, m_crop)

        if p.area > 50_000:
            # Large structural parts: normalized-crop SSIM + boundary recall
            ssim_val = _ssim_in_mask(r_crop_g, c_crop_g, m_crop)
            score = 0.65 * ssim_val + 0.35 * bnd_rec
            geom_found, geom_fit = None, None
            metrics_dict = {
                "ssim": round(ssim_val, 4),
                "boundary_rec": round(bnd_rec, 4),
                "edge_sim": round(edge_sim, 4),
            }
        else:
            # Fasteners: boundary recall + interior gradient + ring contrast + edge sim
            score = w_bnd * bnd_rec + w_int * int_g + w_ring * ring_c + w_edge * edge_sim
            geom_found, geom_fit, _ = _geometric_bolt_check(real_gray, p.mask)
            metrics_dict = {
                "boundary_rec": round(bnd_rec, 4),
                "interior_grad": round(int_g, 4),
                "ring_contrast": round(ring_c, 4),
                "edge_sim": round(edge_sim, 4),
            }

        scorable_scores.append(score)
        raw_results.append(
            PartResult(
                name=p.name,
                pixel_value=p.pixel_value,
                area=p.area,
                status="PENDING",
                confidence=round(float(score), 4),
                metrics=metrics_dict,
                geometry_found=geom_found,
                geometry_fit=geom_fit,
            )
        )

    if thresh_absent is None or thresh_present is None:
        t_abs, t_pres = derive_thresholds(scorable_scores)
    else:
        t_abs, t_pres = thresh_absent, thresh_present

    for r in raw_results:
        if r.status == "PENDING":
            if r.confidence >= t_pres:
                r.status = "PRESENT"
            elif r.confidence <= t_abs:
                r.status = "ABSENT"
            else:
                r.status = "UNCERTAIN"

            # Strong disagreement with independent geometric check -> UNCERTAIN
            if r.geometry_found is not None and r.geometry_fit is not None:
                if r.status == "ABSENT" and r.geometry_found and r.geometry_fit > 0.88:
                    r.status = "UNCERTAIN"
                elif r.status == "PRESENT" and (not r.geometry_found) and r.geometry_fit < 0.20 and r.confidence < 0.42:
                    r.status = "UNCERTAIN"

    # Sliver context: note if a neighbouring part of the same family (M8/M10) is PRESENT
    present_names = [r.name for r in raw_results if r.status == "PRESENT"]
    for r in raw_results:
        if r.status == "UNCERTAIN" and "too_small_sliver" in r.metrics:
            if "M8" in r.name and any("M8" in pn for pn in present_names):
                r.context = "likely present (neighbour M8 fastener present)"
            elif "M10" in r.name and any("M10" in pn for pn in present_names):
                r.context = "likely present (neighbour M10 fastener present)"
            elif "washer" in r.name.lower() and any("Bolts_M10" in pn for pn in present_names):
                r.context = "likely present (neighbour bolt present)"

    return raw_results, (t_abs, t_pres)
