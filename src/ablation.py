"""Ablation and sensitivity analysis for fastener presence scoring."""

from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import PartInfo
from src.scoring import score_parts
from src.stress_test import _compute_roc_auc, generate_stress_variants


def run_ablation(
    real_bgr,
    cad_bgr,
    parts: List[PartInfo],
    thresh_absent: float,
    thresh_present: float,
    out_png: str,
) -> Dict[str, object]:
    """Drop each metric one at a time, perturb weights +/-20%, and vary min_area."""
    variants = generate_stress_variants(real_bgr, parts)

    configs = [
        ("Full Model", (0.45, 0.25, 0.15, 0.15)),
        ("Drop boundary_rec", (0.00, 0.45, 0.27, 0.28)),
        ("Drop interior_grad", (0.60, 0.00, 0.20, 0.20)),
        ("Drop ring_contrast", (0.53, 0.29, 0.00, 0.18)),
        ("Drop edge_sim", (0.53, 0.29, 0.18, 0.00)),
    ]

    rows = []
    for label, weights in configs:
        y_t, y_p, y_s = [], [], []
        for var_bgr, target_name, gt_label in variants:
            res, _ = score_parts(
                var_bgr,
                cad_bgr,
                parts,
                thresh_present=thresh_present,
                thresh_absent=thresh_absent,
                fastener_weights=weights,
            )
            r = next(x for x in res if x.name == target_name)
            y_t.append(1 if gt_label == "PRESENT" else 0)
            y_p.append(1 if r.status == "PRESENT" else 0)
            y_s.append(r.confidence)

        yt = np.array(y_t)
        yp = np.array(y_p)
        ys = np.array(y_s)
        acc = float((yt == yp).mean())
        _, _, auc = _compute_roc_auc(yt, ys)
        rows.append((label, round(auc, 4), round(acc, 4)))

    # Sensitivity on original image: +/-20% weight perturbation & min_area (1500, 3000, 6000)
    base_res, _ = score_parts(real_bgr, cad_bgr, parts, min_area_px=3000)
    base_status = {r.name: r.status for r in base_res}

    sens_rows = []
    for name_s, w_s in [("Weights +20% bnd", (0.54, 0.21, 0.125, 0.125)), ("Weights -20% bnd", (0.36, 0.29, 0.175, 0.175))]:
        r_s, _ = score_parts(real_bgr, cad_bgr, parts, min_area_px=3000, fastener_weights=w_s)
        changed = sum(1 for x in r_s if x.status != base_status[x.name])
        sens_rows.append((name_s, changed))

    for ma in (1500, 3000, 6000):
        r_m, _ = score_parts(real_bgr, cad_bgr, parts, min_area_px=ma)
        changed = sum(1 for x in r_m if x.status != base_status[x.name])
        sens_rows.append((f"min_area={ma} px", changed))

    # Render summary table image
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axis("off")
    table_data = [["Configuration", "Stress ROC-AUC", "Stress Accuracy"]]
    for lbl, auc_v, acc_v in rows:
        table_data.append([lbl, f"{auc_v:.4f}", f"{acc_v:.4f}"])
    table_data.append(["--- Sensitivity (Orig) ---", "Status Changes", ""])
    for lbl, chg in sens_rows:
        table_data.append([lbl, f"{chg} / {len(parts)}", ""])

    tbl = ax.table(cellText=table_data, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.1, 1.4)
    for j in range(3):
        tbl[(0, j)].set_facecolor("#1976d2")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    ax.set_title("Metric Ablation & Sensitivity Analysis", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    return {"ablation": rows, "sensitivity": sens_rows}
