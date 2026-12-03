"""Fully satisfied requirement-criterion ratings (Table D3 and the Table 7 rating column).

For each juicer factorial cell and the combined-query C2 arm, the percentage of the 800
assessed requirements that the automated assessor (gpt-6-astra, reasoning effort max)
scored 2 ("fully meets") on each of the six retained requirement criteria, and the pooled
percentage over all six criteria (4,800 ratings per arm). Section 4.4 also quotes the
technical-validity counts out of 800, and the abstract quotes two technical-validity
percentages and the simulatability range to one decimal place. Records and duplicate handling come from
``assessor_accuracy.load_records`` (first record kept per record_id).
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from assessor_accuracy import ABLATION_JSONL, DATA, REQUIREMENT_CRITERIA, load_records

OUTPUT_JSON = DATA / "architecture_ablation_accuracy" / "requirement_full_scores_regenerated.json"
ARMS = ("loop_rag", "loop_norag", "single_rag", "single_norag", "c2")
PUBLISHED_TABLE_D3 = {
    "technical_validity": (89.13, 90.88, 89.13, 85.63, 88.50),
    "relevance_to_parent_scenario": (100.00, 99.75, 100.00, 100.00, 100.00),
    "category_correctness": (98.50, 99.25, 99.25, 99.25, 99.38),
    "failure_mode_plausibility": (97.38, 97.63, 97.00, 97.00, 95.50),
    "priority_sanity": (96.00, 97.63, 97.13, 98.13, 97.38),
    "simulatability": (58.00, 58.25, 58.13, 57.25, 58.00),
    "all_six": (89.83, 90.56, 90.10, 89.54, 89.79),
}
# Section 4.4: requirements with a full technical-validity rating, out of 800.
PUBLISHED_TECHNICAL_VALIDITY_COUNTS = {"loop_rag": 713, "loop_norag": 727, "single_rag": 713, "single_norag": 685}
# Abstract (1 dp): full technical validity without requirement-stage retrieval, per-scenario and
# joint; full simulatability range across all five configurations.
PUBLISHED_ABSTRACT = {"technical_validity_loop_norag": 90.9, "technical_validity_single_norag": 85.6,
                      "simulatability_range": (57.3, 58.3)}


def half_up(value: float, places: int = 2) -> float:
    """Round as the manuscript does (half away from zero), e.g. 89.125 -> 89.13."""
    return float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def main() -> None:
    checks = 0
    failures: list[str] = []
    report: dict[str, Any] = {}
    for column, arm in enumerate(ARMS):
        requirements = [req for rec in load_records(ABLATION_JSONL[arm]) for req in rec["requirements"]]
        row: dict[str, Any] = {"requirements": len(requirements)}
        full_total = 0
        for criterion in REQUIREMENT_CRITERIA:
            full = sum(1 for req in requirements if req["scores"][criterion] == 2)
            full_total += full
            row[criterion] = 100.0 * full / len(requirements)
            row[f"{criterion}_full_count"] = full
        row["all_six"] = 100.0 * full_total / (len(requirements) * len(REQUIREMENT_CRITERIA))
        report[arm] = row
        for criterion, published in PUBLISHED_TABLE_D3.items():
            checks += 1
            if half_up(row[criterion]) != published[column]:
                failures.append(f"{arm} {criterion}: regen={row[criterion]:.4f} published={published[column]:.2f}")
        if arm in PUBLISHED_TECHNICAL_VALIDITY_COUNTS:
            checks += 1
            if row["technical_validity_full_count"] != PUBLISHED_TECHNICAL_VALIDITY_COUNTS[arm]:
                failures.append(f"{arm} technical-validity count: regen={row['technical_validity_full_count']} "
                                f"published={PUBLISHED_TECHNICAL_VALIDITY_COUNTS[arm]}")
        print(f"  {arm:12s} n={len(requirements)} " + " ".join(f"{row[c]:6.2f}" for c in PUBLISHED_TABLE_D3)
              + f"  technical validity {row['technical_validity_full_count']}/800")
    simulatability = [report[arm]["simulatability"] for arm in ARMS]
    abstract = {"technical_validity_loop_norag": half_up(report["loop_norag"]["technical_validity"], 1),
                "technical_validity_single_norag": half_up(report["single_norag"]["technical_validity"], 1),
                "simulatability_range": (half_up(min(simulatability), 1), half_up(max(simulatability), 1))}
    report["abstract"] = abstract
    for key, want in PUBLISHED_ABSTRACT.items():
        checks += 1
        if abstract[key] != want:
            failures.append(f"Abstract {key}: regen={abstract[key]} published={want}")
    print(f"  Abstract technical validity {abstract['technical_validity_loop_norag']}% (L1R0) and "
          f"{abstract['technical_validity_single_norag']}% (L0R0); simulatability "
          f"{abstract['simulatability_range'][0]}-{abstract['simulatability_range'][1]}%")
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nTable D3, Table 7 rating column, Section 4.4 counts and abstract values reproduced: {checks - len(failures)}/{checks} "
          f"[{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
