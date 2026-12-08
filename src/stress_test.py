"""Synthetic stress test: fake-absent, fake-present, and photometric perturbations."""

import json
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import PartInfo
from src.scoring import score_parts


def _compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute FPR, TPR, and ROC-AUC without external dependencies."""
    order = np.argsort(-y_scores)
    y_t = y_true[order]
    n_pos = max(int((y_t == 1).sum()), 1)
    n_neg = max(int((y_t == 0).sum()), 1)
    tps = np.cumsum(y_t == 1)
    fps = np.cumsum(y_t == 0)
    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def _apply_perturbation(img: np.ndarray, mode: int, rng: np.random.Generator) -> np.ndarray:
    """Apply one of 5 photometric/spatial perturbations."""
    out = img.copy()
    if mode == 0:  # Brightness / contrast
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-18, 18))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    elif mode == 1:  # Gamma
        gamma = float(rng.uniform(0.75, 1.30))
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)
    elif mode == 2:  # Gaussian blur
        out = cv2.GaussianBlur(out, (5, 5), sigmaX=1.2)
    elif mode == 3:  # Gaussian noise
        noise = rng.normal(0, 8.0, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif mode == 4:  # Small spatial shift (up to 10 px)
        dx = int(rng.integers(-8, 9))
        dy = int(rng.integers(-8, 9))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out = cv2.warpAffine(out, M, (out.shape[1], out.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return out


def generate_stress_variants(
    real_bgr: np.ndarray,
    parts: List[PartInfo],
    seed: int = 42,
) -> List[Tuple[np.ndarray, str, str]]:
    """Generate (perturbed_real_bgr, target_part_name, ground_truth_label) variants."""
    rng = np.random.default_rng(seed)
    part_map = {p.name: p for p in parts}
    variants: List[Tuple[np.ndarray, str, str]] = []

    present_bolts = ["Bolts_M8_3", "Bolts_M8_4", "Bolts_M10_1", "Bolts_M10_5"]
    absent_bolts = ["Bolts_M8_1", "Bolts_M8_2"]

    # 1. Fake absent: fill dilated mask with surrounding plate ring median + subtle noise
    for b_name in present_bolts:
        p = part_map[b_name]
        dil = cv2.dilate(p.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        ring = (cv2.dilate(dil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0) & ~(dil > 0)
        med_color = np.median(real_bgr[ring], axis=0)
        filled = real_bgr.copy()
        m_dil = dil > 0
        noise = rng.normal(0, 3.0, size=(int(m_dil.sum()), 3))
        filled[m_dil] = np.clip(med_color + noise, 0, 255).astype(np.uint8)
        for m in range(5):
            variants.append((_apply_perturbation(filled, m, rng), b_name, "ABSENT"))

    # 2. Fake present: paste Bolts_M8_3 into Bolts_M8_1 and Bolts_M8_2
    src_p = part_map["Bolts_M8_3"]
    ys_s, xs_s = np.where(src_p.mask > 0)
    sy1, sy2 = int(ys_s.min()), int(ys_s.max()) + 1
    sx1, sx2 = int(xs_s.min()), int(xs_s.max()) + 1
    src_crop = real_bgr[sy1:sy2, sx1:sx2]
    src_mask = (src_p.mask[sy1:sy2, sx1:sx2] > 0).astype(np.float32)[..., None]

    for b_name in absent_bolts:
        dst_p = part_map[b_name]
        ys_d, xs_d = np.where(dst_p.mask > 0)
        cy, cx = int(ys_d.mean()), int(xs_d.mean())
        ch, cw = src_crop.shape[:2]
        dy1, dx1 = cy - ch // 2, cx - cw // 2
        dy2, dx2 = dy1 + ch, dx1 + cw
        pasted = real_bgr.copy()
        roi = pasted[dy1:dy2, dx1:dx2].astype(np.float32)
        blended = src_crop.astype(np.float32) * src_mask + roi * (1.0 - src_mask)
        pasted[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)
        for m in range(5):
            variants.append((_apply_perturbation(pasted, m, rng), b_name, "PRESENT"))

    return variants


def run_stress_test(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    parts: List[PartInfo],
    thresh_absent: float,
    thresh_present: float,
    out_json: str,
    out_roc: str,
    fastener_weights=None,
) -> Dict[str, object]:
    """Run scoring on all synthetic variants and report Precision, Recall, F1, ROC-AUC."""
    variants = generate_stress_variants(real_bgr, parts)
    y_true = []
    y_scores = []
    y_pred = []
    failures = []

    for idx, (var_bgr, target_name, gt_label) in enumerate(variants):
        results, _ = score_parts(
            var_bgr,
            cad_bgr,
            parts,
            thresh_present=thresh_present,
            thresh_absent=thresh_absent,
            fastener_weights=fastener_weights,
        )
        r = next(x for x in results if x.name == target_name)
        gt_bin = 1 if gt_label == "PRESENT" else 0
        pred_bin = 1 if r.status == "PRESENT" else 0
        y_true.append(gt_bin)
        y_scores.append(r.confidence)
        y_pred.append(pred_bin)
        if r.status != gt_label:
            failures.append({"variant_idx": idx, "part": target_name, "gt": gt_label, "pred": r.status, "score": r.confidence})

    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    y_s = np.array(y_scores)

    tp = int(((y_t == 1) & (y_p == 1)).sum())
    fp = int(((y_t == 0) & (y_p == 1)).sum())
    fn = int(((y_t == 1) & (y_p == 0)).sum())
    tn = int(((y_t == 0) & (y_p == 0)).sum())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / max(len(y_t), 1)
    fpr, tpr, auc = _compute_roc_auc(y_t, y_s)

    # Save ROC curve
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1976d2", lw=2.2, label=f"ROC curve (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1.2)
    ax.set_xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    ax.set_title(f"Synthetic Stress Test ROC (n={len(variants)} variants)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_roc, dpi=150)
    plt.close(fig)

    summary = {
        "n_variants": len(variants),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "failures": failures,
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    return summary
