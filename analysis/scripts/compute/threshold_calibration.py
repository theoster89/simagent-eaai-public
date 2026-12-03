"""Locked semantic thresholds and calibration performance, regenerated from the candidate tables.

Each shipped ``<stage>_threshold_calibration.json`` lists one candidate threshold per distinct
SME-labelled pair cosine (plus -1), with the confusion counts obtained when a pair is
predicted "same concept" iff cosine >= threshold. Because candidates are the pair cosines
themselves, the labelled pairs are recoverable as (cosine, SME label) multiplicities from
successive differences of the true- and false-positive counts. This script:
  (1) reconstructs those pairs (no text is involved; pair texts are not distributed),
  (2) recomputes every candidate's confusion counts and precision / recall / F1 from them,
  (3) re-applies the selection rule (maximise same-concept F1, then precision, then
      threshold) and
  (4) checks the selected threshold, Table 2 (pairs, threshold and F1; precision, recall and
      accuracy at 3 dp follow from the same counts) and the Appendix E confusion matrices
      (Tables E1-E4).
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "threshold_calibration_regenerated.json"
CALIBRATIONS = {
    "juicer scenario": DATA / "juicer_repeatability_v1" / "scenario_threshold_calibration.json",
    "juicer requirement": DATA / "juicer_repeatability_v1" / "requirement_threshold_calibration.json",
    "gripper scenario": DATA / "gripper_repeatability_v3" / "scenario_threshold_calibration.json",
    "gripper requirement": DATA / "gripper_repeatability_v3" / "requirement_threshold_calibration.json",
}
# Table 2: pairs, threshold, F1 (with precision, recall, accuracy); Tables E1-E4: [[TP, FN], [FP, TN]].
PUBLISHED = {
    "juicer scenario": {"pairs": 66, "threshold": 0.877206135, "table_2": (0.870, 0.909, 0.833, 0.909), "matrix": [[20, 4], [2, 40]]},
    "juicer requirement": {"pairs": 60, "threshold": 0.874759345, "table_2": (0.894, 0.913, 0.875, 0.917), "matrix": [[21, 3], [2, 34]]},
    "gripper scenario": {"pairs": 116, "threshold": 0.850151780, "table_2": (0.877, 0.962, 0.806, 0.940), "matrix": [[25, 6], [1, 84]]},
    "gripper requirement": {"pairs": 120, "threshold": 0.878782190, "table_2": (0.939, 1.000, 0.885, 0.975), "matrix": [[23, 3], [0, 94]]},
}


def reconstruct_pairs(candidates: list[dict[str, Any]]) -> list[tuple[float, bool]]:
    ordered = sorted(candidates, key=lambda c: float(c["threshold"]))
    pairs: list[tuple[float, bool]] = []
    for i, cand in enumerate(ordered):
        nxt = ordered[i + 1] if i + 1 < len(ordered) else {"true_positive": 0, "false_positive": 0}
        same = int(cand["true_positive"]) - int(nxt["true_positive"])
        different = int(cand["false_positive"]) - int(nxt["false_positive"])
        if same < 0 or different < 0:
            raise ValueError("candidate counts are not monotone in the threshold")
        pairs.extend([(float(cand["threshold"]), True)] * same + [(float(cand["threshold"]), False)] * different)
    return pairs


def confusion(pairs: list[tuple[float, bool]], threshold: float) -> dict[str, Any]:
    tp = sum(1 for cos, same in pairs if same and cos >= threshold)
    fp = sum(1 for cos, same in pairs if not same and cos >= threshold)
    fn = sum(1 for cos, same in pairs if same and cos < threshold)
    tn = sum(1 for cos, same in pairs if not same and cos < threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "precision": precision, "recall": recall, "f1_same_concept": f1, "accuracy": (tp + tn) / len(pairs)}


def main() -> None:
    checks = 0
    failures: list[str] = []
    report: dict[str, Any] = {}
    for name, path in CALIBRATIONS.items():
        stored = json.loads(path.read_text(encoding="utf-8"))
        pairs = reconstruct_pairs(stored["all_candidates"])
        regenerated = [confusion(pairs, float(c["threshold"])) for c in stored["all_candidates"]]
        mismatched = 0
        for regen, cand in zip(regenerated, stored["all_candidates"]):
            for key in ("true_positive", "false_positive", "true_negative", "false_negative"):
                mismatched += int(regen[key] != int(cand[key]))
            for key in ("precision", "recall", "f1_same_concept"):
                mismatched += int(abs(regen[key] - float(cand[key])) > 1e-12)
        best = max(regenerated, key=lambda c: (c["f1_same_concept"], c["precision"], c["threshold"]))
        want = PUBLISHED[name]
        f1, precision, recall, accuracy = want["table_2"]
        matrix = [[best["true_positive"], best["false_negative"]], [best["false_positive"], best["true_negative"]]]
        results = {
            "pairs": (len(pairs), want["pairs"]),
            "candidate tables": (mismatched, 0),
            "selected threshold": (round(best["threshold"], 9), round(want["threshold"], 9)),
            "stored selected threshold": (round(best["threshold"], 9), round(float(stored["selected"]["threshold"]), 9)),
            "F1": (round(best["f1_same_concept"], 3), f1),
            "precision": (round(best["precision"], 3), precision),
            "recall": (round(best["recall"], 3), recall),
            "accuracy": (round(best["accuracy"], 3), accuracy),
            "confusion matrix": (matrix, want["matrix"]),
            "stored confusion matrix": (matrix, stored["confusion_matrix"]["matrix"]),
        }
        for label, (got, target) in results.items():
            checks += 1
            if got != target:
                failures.append(f"{name} {label}: regen={got} expected={target}")
        report[name] = {"pairs": len(pairs), "same_concept_pairs": sum(1 for _, s in pairs if s), "selected": best}
        print(f"  {name:20s} pairs {len(pairs):3d}  threshold {best['threshold']:.9f}  F1 {best['f1_same_concept']:.3f}  "
              f"P {best['precision']:.3f}  R {best['recall']:.3f}  Acc {best['accuracy']:.3f}  matrix {matrix}")
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nTable 2 and Tables E1-E4 reproduced: {checks - len(failures)}/{checks} [{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
