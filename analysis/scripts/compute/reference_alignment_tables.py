"""Reference-alignment and coverage summaries regenerated from per-trial matching records.

Aggregates the shipped per-trial frozen-reference records (Appendix D, Eqs. D.3-D.5, D.12-D.13):
  * Table 6, Fig. 8 and Appendix A.2: per product, scope and confirmatory model, the aligned
    entity count S = sum_k S_k over 800 requirements, the off-reference percentage
    100 (1 - S/800), and the per-trial means of nearest-medoid occupancy O_k, threshold-graph
    reach H_k and one-to-one (maximum-cardinality) coverage M_k, from the constrained-mode
    rows of ``bipartite_coverage_trials.csv``;
  * Section 4.2: the isolated-minus-end-to-end coverage gains and the narrowing of the
    between-model coverage gap, derived from the Table 6 means;
  * Fig. 6: the same juicer end-to-end measures for the three workflow arms and the
    historical single-call arm, checked against ``coverage_metrics_summary.json`` and the
    published one-to-one percentages (mean M_k / 16);
  * Table 7 and Fig. 11a: entity alignment (sum of matched entities / 800) and one-to-one
    coverage (mean M_k / 16) of the four factorial cells, from ``per_trial_metrics_2x2.csv``;
  * Eq. D.8: the count bounds 0 <= O_k <= M_k <= H_k <= m and M_k <= S_k <= n_k hold in every
    trial row of both ``bipartite_coverage_trials.csv`` files.

The per-trial counts S_k, O_k, H_k and M_k are read from the shipped records here;
``reference_matching.py`` rebuilds every one of them from the stored entity-reference
similarities.
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "cross_product_analysis" / "reference_alignment_tables_regenerated.json"
BIPARTITE = {
    "juicer": DATA / "singlecall_assessment" / "reports" / "bipartite_coverage_trials.csv",
    "gripper": DATA / "gripper_repeatability_v3" / "reports" / "bipartite_coverage_trials.csv",
}
JUICER_SUMMARY = DATA / "singlecall_assessment" / "reports" / "coverage_metrics_summary.json"
FACTORIAL_CSV = DATA / "requirement_ablation" / "per_trial_metrics_2x2.csv"
MODELS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
SCOPES = ("requirements-end-to-end", "requirements-isolated")
REFERENCES = 16

# Table 6 and Appendix A.2: aligned entities, mean occupancy, mean graph reach, mean one-to-one,
# off-reference %. Occupancy and reach are quoted in Section 4.2 (isolated gripper GPT-4o).
PUBLISHED_TABLE_6 = {
    ("juicer", "requirements-end-to-end"): {"gpt-4o_t0": (341, 6.80, 6.80, 6.80, 57.38), "gpt-5.5_xhigh": (456, 9.12, 9.12, 9.12, 43.00), "gpt-5.6-sol_xhigh": (356, 7.06, 7.10, 7.06, 55.50)},
    ("juicer", "requirements-isolated"): {"gpt-4o_t0": (538, 10.70, 10.72, 10.70, 32.75), "gpt-5.5_xhigh": (556, 11.08, 11.08, 11.08, 30.50), "gpt-5.6-sol_xhigh": (593, 11.40, 11.40, 11.40, 25.88)},
    ("gripper", "requirements-end-to-end"): {"gpt-4o_t0": (71, 1.42, 1.42, 1.42, 91.13), "gpt-5.5_xhigh": (396, 7.84, 7.90, 7.84, 50.50), "gpt-5.6-sol_xhigh": (387, 7.62, 7.72, 7.62, 51.63)},
    ("gripper", "requirements-isolated"): {"gpt-4o_t0": (466, 8.96, 9.04, 9.04, 41.75), "gpt-5.5_xhigh": (577, 11.16, 11.16, 11.16, 27.88), "gpt-5.6-sol_xhigh": (556, 11.02, 11.02, 11.02, 30.50)},
}
# Section 4.2: range of isolated-minus-end-to-end one-to-one gains, range of isolated means,
# and per product the end-to-end and isolated between-model gaps and the relative narrowing (%).
PUBLISHED_SECTION_4_2 = {
    "gain_range": (1.96, 7.62),
    "isolated_range": (9.04, 11.40),
    "gap": {"juicer": (2.32, 0.70, 70), "gripper": (6.42, 2.12, 67)},
}
# Fig. 6: mean one-to-one coverage as a percentage of sixteen references (1 dp).
PUBLISHED_FIG_6 = {"gpt-4o_t0": 42.5, "gpt-5.5_xhigh": 57.0, "gpt-5.6-sol_xhigh": 44.1, "singlecall": 20.6}
# Table 7: entity alignment %, one-to-one coverage % (reviewed-family column is exempt).
PUBLISHED_TABLE_7 = {
    "loop_rag": (44.50, 44.13), "loop_norag": (48.38, 48.25),
    "single_rag": (48.13, 48.00), "single_norag": (49.00, 49.00),
}


def half_up(value: float, places: int = 2) -> float:
    """Round as the manuscript does (half away from zero), e.g. 44.125 -> 44.13."""
    return float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def summarise(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    acc: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["compatibility_mode"] != "constrained" or r["stage"] not in SCOPES:
                continue
            generated = int(r["generated_node_count"])
            aligned = generated - int(r["unsupported_generated_count"])
            if aligned != int(r["generated_node_support_count"]):
                raise ValueError(f"{r['arm']} {r['perturbation_id']}: support count disagrees with unsupported count")
            cell = acc[(r["stage"], r["arm"])]
            cell["generated"].append(generated)
            cell["aligned"].append(aligned)
            cell["occupancy"].append(int(r["nearest_reference_occupancy_count"]))
            cell["reach"].append(int(r["reference_node_coverage_count"]))
            cell["one_to_one"].append(float(r["threshold_maximum_cardinality_count"]))
    out = {}
    for key, cell in acc.items():
        n = len(cell["aligned"])
        out[key] = {
            "trials": n,
            "generated": int(sum(cell["generated"])),
            "aligned_entities": int(sum(cell["aligned"])),
            "entity_alignment": sum(cell["aligned"]) / sum(cell["generated"]),
            "mean_occupancy": sum(cell["occupancy"]) / n,
            "mean_graph_reach": sum(cell["reach"]) / n,
            "mean_one_to_one": sum(cell["one_to_one"]) / n,
        }
    return out


def bound_violations(path: Path) -> tuple[int, int]:
    """Rows breaking the Eq. D.8 count bounds, and the number of rows checked."""
    violations = rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            n, m = int(r["generated_node_count"]), int(r["reference_node_count"])
            s, h = int(r["generated_node_support_count"]), int(r["reference_node_coverage_count"])
            o, k = int(r["nearest_reference_occupancy_count"]), int(r["threshold_maximum_cardinality_count"])
            rows += 1
            violations += not (0 <= o <= k <= h <= m and k <= s <= n)
    return violations, rows


def main() -> None:
    checks = 0
    failures: list[str] = []
    report: dict[str, Any] = {"table_6": {}, "section_4_2": {}, "fig_6_juicer_end_to_end": {}, "table_7": {}, "eq_d8_bounds": {}}

    summaries = {product: summarise(path) for product, path in BIPARTITE.items()}
    for (product, scope), models in PUBLISHED_TABLE_6.items():
        for model, (aligned, occupancy, reach, one_to_one, off_reference) in models.items():
            got = summaries[product][(scope, model)]
            got["off_reference_pct"] = 100.0 * (1.0 - got["aligned_entities"] / got["generated"])
            report["table_6"][f"{product}/{scope}/{model}"] = got
            pairs = ((got["aligned_entities"], aligned, "aligned"), (half_up(got["mean_occupancy"]), occupancy, "occupancy"),
                     (half_up(got["mean_graph_reach"]), reach, "reach"), (half_up(got["mean_one_to_one"]), one_to_one, "one-to-one"),
                     (half_up(got["off_reference_pct"]), off_reference, "off-reference %"))
            for value, want, label in pairs:
                checks += 1
                if value != want:
                    failures.append(f"Table 6 {product} {scope} {model} {label}: regen={value} published={want}")
            print(f"  Table 6 {product:7s} {scope:24s} {model:18s} aligned {got['aligned_entities']:3d} "
                  f"off-ref {got['off_reference_pct']:6.3f}% occ {got['mean_occupancy']:.2f} "
                  f"reach {got['mean_graph_reach']:.2f} one-to-one {got['mean_one_to_one']:.2f}")

    gains, isolated_means = [], []
    for product, (e2e_gap, iso_gap, narrowing) in PUBLISHED_SECTION_4_2["gap"].items():
        e2e = [summaries[product][("requirements-end-to-end", m)]["mean_one_to_one"] for m in MODELS]
        iso = [summaries[product][("requirements-isolated", m)]["mean_one_to_one"] for m in MODELS]
        gains += [i - e for i, e in zip(iso, e2e)]
        isolated_means += iso
        got_e2e_gap, got_iso_gap = max(e2e) - min(e2e), max(iso) - min(iso)
        got_narrowing = 100.0 * (1.0 - got_iso_gap / got_e2e_gap)
        report["section_4_2"][product] = {"end_to_end_gap": got_e2e_gap, "isolated_gap": got_iso_gap, "narrowing_pct": got_narrowing}
        for value, want, label in ((half_up(got_e2e_gap), e2e_gap, "end-to-end gap"), (half_up(got_iso_gap), iso_gap, "isolated gap"),
                                   (half_up(got_narrowing, 0), narrowing, "gap narrowing %")):
            checks += 1
            if value != want:
                failures.append(f"Section 4.2 {product} {label}: regen={value} published={want}")
        print(f"  Sec 4.2 {product:7s} model gap {got_e2e_gap:.2f} -> {got_iso_gap:.2f} references ({got_narrowing:.1f}% narrower)")
    report["section_4_2"]["gain_range"] = [min(gains), max(gains)]
    report["section_4_2"]["isolated_range"] = [min(isolated_means), max(isolated_means)]
    for got_range, label in ((report["section_4_2"]["gain_range"], "gain_range"), (report["section_4_2"]["isolated_range"], "isolated_range")):
        checks += 1
        if tuple(half_up(v) for v in got_range) != PUBLISHED_SECTION_4_2[label]:
            failures.append(f"Section 4.2 {label}: regen={got_range} published={PUBLISHED_SECTION_4_2[label]}")
    print(f"  Sec 4.2 isolated-minus-end-to-end gains {min(gains):.2f}-{max(gains):.2f}; "
          f"isolated means {min(isolated_means):.2f}-{max(isolated_means):.2f}")

    stored = {row["arm"]: row for row in json.loads(JUICER_SUMMARY.read_text(encoding="utf-8"))["arm_summary"]}
    for arm in MODELS + ("singlecall",):
        got = summaries["juicer"][("requirements-end-to-end", arm)]
        want = stored[arm]
        report["fig_6_juicer_end_to_end"][arm] = got
        pairs = (
            (got["aligned_entities"], want["entity_threshold_matching"]["matched_count"], "aligned"),
            (got["mean_occupancy"], want["distinct_reference_occupancy_many_to_one"]["covered_of_16_per_trial"]["mean"], "occupancy"),
            (got["mean_graph_reach"], want["threshold_bipartite_graph"]["reference_reach_of_16_per_trial"]["mean"], "reach"),
            (got["mean_one_to_one"], want["threshold_maximum_cardinality_one_to_one"]["covered_of_16_per_trial"]["mean"], "one-to-one"),
        )
        for value, target, label in pairs:
            checks += 1
            if abs(float(value) - float(target)) > 1e-9:
                failures.append(f"Fig 6 juicer {arm} {label}: regen={value} stored={target}")
        coverage_pct = 100.0 * got["mean_one_to_one"] / REFERENCES
        checks += 1
        if half_up(coverage_pct, 1) != PUBLISHED_FIG_6[arm]:
            failures.append(f"Fig 6 juicer {arm} one-to-one %: regen={coverage_pct:.3f} published={PUBLISHED_FIG_6[arm]}")
        print(f"  Fig 6   juicer end-to-end {arm:18s} alignment {got['entity_alignment']:.4f} "
              f"occ {got['mean_occupancy']:.2f} reach {got['mean_graph_reach']:.2f} one-to-one {got['mean_one_to_one']:.2f} "
              f"({coverage_pct:.3f}%)")

    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with FACTORIAL_CSV.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            cells[r["arm"]]["matched"].append(float(r["entity_match_count"]))
            cells[r["arm"]]["requirements"].append(float(r["requirement_count"]))
            cells[r["arm"]]["one_to_one"].append(float(r["threshold_max_cardinality"]))
    for arm, (alignment_pct, coverage_pct) in PUBLISHED_TABLE_7.items():
        cell = cells[arm]
        alignment = 100.0 * sum(cell["matched"]) / sum(cell["requirements"])
        coverage = 100.0 * sum(cell["one_to_one"]) / (REFERENCES * len(cell["one_to_one"]))
        report["table_7"][arm] = {"entity_alignment_pct": alignment, "one_to_one_coverage_pct": coverage,
                                  "trials": len(cell["one_to_one"]), "requirements": int(sum(cell["requirements"]))}
        for value, want, label in ((alignment, alignment_pct, "alignment"), (coverage, coverage_pct, "one-to-one")):
            checks += 1
            if half_up(value) != want:
                failures.append(f"Table 7 {arm} {label}: regen={value:.4f} published={want:.2f}")
        print(f"  Table 7 {arm:12s} alignment {alignment:.2f}%  one-to-one {coverage:.2f}%")

    for product, path in BIPARTITE.items():
        violations, rows = bound_violations(path)
        report["eq_d8_bounds"][product] = {"rows": rows, "violations": violations}
        checks += 1
        if violations:
            failures.append(f"Eq. D.8 {product}: {violations} of {rows} trial rows break the count bounds")
        print(f"  Eq D.8  {product:7s} count bounds hold in {rows - violations}/{rows} trial rows")

    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nTable 6, Section 4.2, Fig. 6, Table 7 and Eq. D.8 reference values reproduced: {checks - len(failures)}/{checks} "
          f"[{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
