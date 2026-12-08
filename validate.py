"""Validate outputs/0000_report.json against known ground truth."""

import argparse
import json
import sys
from typing import Dict


KNOWN_GT: Dict[str, str] = {
    "Bolts_M8_1": "ABSENT",
    "Bolts_M8_2": "ABSENT",
    "Bolts_M8_3": "PRESENT",
    "Bolts_M8_4": "PRESENT",
    "Bolts_M10_1": "PRESENT",
    "Bolts_M10_5": "PRESENT",
    "Box": "PRESENT",
    "Side cover-1": "PRESENT",
}


def validate_report(report_path: str) -> bool:
    with open(report_path, "r") as f:
        data = json.load(f)

    parts = {p["name"]: p for p in data["parts"]}
    all_passed = True

    print("\n=== Ground-Truth Validation ===")
    print(f"{'Part Name':<20} {'Expected':<10} {'Predicted':<12} {'Score':>6}  Result")
    print("-" * 62)

    tp = fp = fn = tn = 0
    for name, expected in KNOWN_GT.items():
        pred = parts[name]["status"]
        score = parts[name]["confidence"]
        ok = pred == expected
        if not ok:
            all_passed = False
        print(f"{name:<20} {expected:<10} {pred:<12} {score:>6.3f}  {'PASS' if ok else 'FAIL'}")

        if expected == "PRESENT":
            if pred == "PRESENT":
                tp += 1
            else:
                fn += 1
        elif expected == "ABSENT":
            if pred == "ABSENT":
                tn += 1
            else:
                fp += 1

    # Check that no hidden/sliver part is falsely labelled ABSENT
    false_absent = [
        p["name"] for p in data["parts"] if p["name"] not in KNOWN_GT and p["status"] == "ABSENT"
    ]
    if false_absent:
        all_passed = False
        print(f"\nFAIL: Non-scorable parts falsely labelled ABSENT: {false_absent}")
    else:
        print("\nPASS: Zero false ABSENT labels on hidden or sliver parts.")

    prec_p = tp / max(tp + fp, 1)
    rec_p = tp / max(tp + fn, 1)
    prec_a = tn / max(tn + fn, 1)
    rec_a = tn / max(tn + fp, 1)
    print(f"PRESENT -> Precision: {prec_p:.2f}, Recall: {rec_p:.2f}")
    print(f"ABSENT  -> Precision: {prec_a:.2f}, Recall: {rec_a:.2f}")
    print(f"OVERALL: {'ALL PASSED' if all_passed else 'FAILED'}")
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=str, default="outputs/0000_report.json")
    args = parser.parse_args()
    ok = validate_report(args.report)
    sys.exit(0 if ok else 1)
