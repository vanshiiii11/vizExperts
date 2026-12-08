"""CLI entry point for CAD-to-Real part presence verification."""

import argparse
import os
from pathlib import Path

from src.alignment import align_cad_to_real, save_alignment_preview
from src.data_loader import discover_samples, load_sample
from src.scoring import score_parts
from src.visualization import (
    save_absent_zooms,
    save_json_report,
    save_result_figure,
    save_scores_chart,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CAD part presence in real assembly photos.")
    parser.add_argument("--data", type=str, default="data", help="Directory containing sample files.")
    parser.add_argument("--out", type=str, default="outputs", help="Output directory for figures and reports.")
    parser.add_argument("--min-area", type=int, default=3000, help="Minimum pixel area to score a part.")
    parser.add_argument("--thresh-present", type=float, default=None, help="Optional PRESENT threshold (auto if omitted).")
    parser.add_argument("--thresh-absent", type=float, default=None, help="Optional ABSENT threshold (auto if omitted).")
    parser.add_argument("--validate", action="store_true", help="Run ground-truth validation after scoring.")
    parser.add_argument("--stress", action="store_true", help="Run synthetic stress test.")
    parser.add_argument("--ablate", action="store_true", help="Run metric ablation and sensitivity analysis.")
    parser.add_argument("--location", action="store_true", help="Run mini Problem 2 location offset check.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    samples = discover_samples(args.data)
    if not samples:
        raise RuntimeError(f"No valid samples found in {args.data}")

    for s_paths in samples:
        sample = load_sample(s_paths)
        aligned_cad, aligned_mask, align_info = align_cad_to_real(
            sample.real_bgr, sample.cad_bgr, sample.mask_raw
        )

        # Re-extract part masks from the warped mask
        for p in sample.parts:
            p.mask = ((aligned_mask == p.pixel_value).astype("uint8")) * 255
            p.area = int((p.mask > 0).sum())

        align_path = str(Path(args.out) / f"{sample.name}_alignment.png")
        save_alignment_preview(sample.real_bgr, sample.cad_bgr, aligned_cad, align_info, align_path)

        results, (t_abs, t_pres) = score_parts(
            sample.real_bgr,
            aligned_cad,
            sample.parts,
            min_area_px=args.min_area,
            thresh_present=args.thresh_present,
            thresh_absent=args.thresh_absent,
        )

        print(
            f"\n=== Sample: {sample.name} | Alignment: {align_info['method']} | "
            f"Edge-IoU: {align_info['before_edge_iou']:.4f} -> {align_info['after_edge_iou']:.4f} | "
            f"Mask-IoU: {align_info['before_mask_iou']:.4f} -> {align_info['after_mask_iou']:.4f} ==="
        )
        print(f"Derived thresholds (largest-gap): ABSENT <= {t_abs:.4f}, PRESENT >= {t_pres:.4f}")
        print(f"{'Part Name':<20} {'Val':>4} {'Area':>8} {'Status':<12} {'Score':>6}  Metrics")
        print("-" * 88)
        for r in results:
            if r.status == "NOT_VISIBLE":
                continue
            m_str = " ".join(f"{k}={v:.2f}" for k, v in r.metrics.items())
            print(f"{r.name:<20} {r.pixel_value:>4} {r.area:>8} {r.status:<12} {r.confidence:>6.3f}  {m_str}")

        res_img_path = str(Path(args.out) / f"{sample.name}_result.png")
        scores_path = str(Path(args.out) / f"{sample.name}_scores.png")
        zoom_path = str(Path(args.out) / f"{sample.name}_absent_zoom.png")
        res_json_path = str(Path(args.out) / f"{sample.name}_report.json")

        save_result_figure(sample.name, sample.real_bgr, aligned_cad, sample.parts, results, res_img_path)
        save_scores_chart(results, t_abs, t_pres, scores_path)
        save_absent_zooms(sample.real_bgr, aligned_cad, sample.parts, results, zoom_path)
        save_json_report(sample.name, align_info, (t_abs, t_pres), results, res_json_path)
        print(f"Saved: {res_img_path}, {align_path}, {scores_path}, {zoom_path}, {res_json_path}")

        if args.validate:
            from validate import validate_report
            validate_report(res_json_path)

        if args.stress:
            from src.stress_test import run_stress_test
            st = run_stress_test(
                sample.real_bgr,
                aligned_cad,
                sample.parts,
                t_abs,
                t_pres,
                str(Path(args.out) / "stress_results.json"),
                str(Path(args.out) / "stress_roc.png"),
            )
            print(f"\n=== Stress Test (n={st['n_variants']}) ===")
            print(f"Precision={st['precision']:.4f}, Recall={st['recall']:.4f}, F1={st['f1']:.4f}, ROC-AUC={st['roc_auc']:.4f}")
            print(f"Confusion Matrix: {st['confusion_matrix']}, Failures: {len(st['failures'])}")

        if args.ablate:
            from src.ablation import run_ablation
            ab = run_ablation(
                sample.real_bgr,
                aligned_cad,
                sample.parts,
                t_abs,
                t_pres,
                str(Path(args.out) / "ablation_table.png"),
            )
            print("\n=== Ablation & Sensitivity ===")
            for lbl, auc_v, acc_v in ab["ablation"]:
                print(f"  {lbl:<22} AUC={auc_v:.4f}  Acc={acc_v:.4f}")
            for lbl, chg in ab["sensitivity"]:
                print(f"  {lbl:<22} status_changes={chg}")

        if args.location:
            import json
            from src.location_check import run_location_check
            loc = run_location_check(
                sample.real_bgr,
                sample.parts,
                results,
                str(Path(args.out) / f"{sample.name}_location.png"),
            )
            with open(res_json_path, "r") as f:
                rep = json.load(f)
            rep["location_check"] = loc
            with open(res_json_path, "w") as f:
                json.dump(rep, f, indent=2)
            print(f"\n=== Location Check (assumed box={loc['assumed_box_width_mm']}mm, tol={loc['tolerance_mm']}mm) ===")
            for lf in loc["fasteners"]:
                print(f"  {lf['name']:<15} NOT MEASURED (no reliable detection)" if lf['offset_mm'] is None else f"  {lf['name']:<15} offset={lf['offset_mm']:.2f} mm ({lf['offset_px']:.1f} px) -> {lf['status']}")


if __name__ == "__main__":
    main()
