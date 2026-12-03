"""Off-reference (novelty) cross-model tests, regenerated from shipped trial outcomes.

Sanitized, self-contained port of the inferential off-reference tests in the study's
``experiments/juicer_repeatability/statistics.py`` (``cochran_q``, ``paired_mcnemar``,
``holm_adjust``), rewired to read the per-trial ``trial_outcomes`` already shipped inside
``analysis/data/repeatability/<product>/reports/<stage>_confirmatory_statistics.json``.

For each product x stage it recomputes, across the three confirmatory model arms:
  * Cochran's Q over the binary per-trial off-reference (``novel``) outcome, and
  * exact two-sided paired McNemar tests for each arm pair with Holm adjustment,
and checks them against the values stored in the same JSON file
(``paired_tests.cochran_q_novelty`` / ``paired_tests.mcnemar_novelty_holm``).
For the scenario stage it also recomputes the per-arm off-reference trial rate and the exact
four-reference coverage rate (Table A1, Section 4.1) and checks them, Cochran's Q
(Appendix A.1 text) and the Holm-adjusted p-values (Table A2) against the published values.

No model, API, embedding, network, SQLite, or corpus access; deterministic.

Security note (workspace Secure-Python rule 1): all input paths are repo-relative
constants resolved from ``__file__``; none are taken from user input / argv / env.
Stored model text is not read or evaluated here.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "off_reference_tests_regenerated.json"

CONFIRMATORY_ARMS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
STAGES = ("scenario", "requirements-end-to-end", "requirements-isolated")
PRODUCTS = {
    "juicer": DATA / "juicer_repeatability_v2" / "reports",
    "gripper": DATA / "gripper_repeatability_v3" / "reports",
}
FIELD = "novel"  # the binary off-reference outcome
EXACT_FIELD = "exact_coverage"  # four distinct nearest-reference assignments

# Table A1: off-reference trials (%), exact four-reference coverage (%), scenario stage.
PUBLISHED_TABLE_A1 = {
    "juicer": {"gpt-4o_t0": (98.00, 2.00), "gpt-5.5_xhigh": (8.00, 92.00), "gpt-5.6-sol_xhigh": (4.00, 96.00)},
    "gripper": {"gpt-4o_t0": (98.00, 2.00), "gpt-5.5_xhigh": (42.00, 58.00), "gpt-5.6-sol_xhigh": (84.00, 16.00)},
}
# Appendix A.1: Cochran's Q statistic (2 dp) and p-value (3 significant digits), df = 2.
PUBLISHED_COCHRAN_Q = {"juicer": (88.29, 6.73e-20), "gripper": (38.61, 4.14e-9)}
# Table A2: Holm-adjusted exact McNemar p-values (3 significant digits).
PUBLISHED_TABLE_A2 = {
    "juicer": {
        ("gpt-4o_t0", "gpt-5.5_xhigh"): 1.14e-13,
        ("gpt-4o_t0", "gpt-5.6-sol_xhigh"): 4.26e-14,
        ("gpt-5.5_xhigh", "gpt-5.6-sol_xhigh"): 6.25e-1,
    },
    "gripper": {
        ("gpt-4o_t0", "gpt-5.5_xhigh"): 1.73e-7,
        ("gpt-4o_t0", "gpt-5.6-sol_xhigh"): 3.91e-2,
        ("gpt-5.5_xhigh", "gpt-5.6-sol_xhigh"): 9.85e-5,
    },
}


def load_outcomes(stats_json: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(stats_json.read_text(encoding="utf-8"))
    outcomes = [
        {
            "config_id": str(row["config_id"]),
            "perturbation_id": str(row["perturbation_id"]),
            FIELD: int(bool(row[FIELD])),
            EXACT_FIELD: int(bool(row[EXACT_FIELD])),
        }
        for row in payload.get("trial_outcomes", [])
        if str(row["config_id"]) in CONFIRMATORY_ARMS
    ]
    return outcomes, payload.get("paired_tests", {})


def cochran_q(outcomes: list[dict[str, Any]], field: str) -> dict[str, Any]:
    config_ids = list(CONFIRMATORY_ARMS)
    by_pair = {(row["perturbation_id"], row["config_id"]): int(row[field]) for row in outcomes}
    perturbations = sorted(
        {
            row["perturbation_id"]
            for row in outcomes
            if all((row["perturbation_id"], config_id) in by_pair for config_id in config_ids)
        }
    )
    matrix = np.asarray(
        [[by_pair[(perturbation, config_id)] for config_id in config_ids] for perturbation in perturbations],
        dtype=float,
    )
    if matrix.size == 0:
        return {"paired_trials": 0, "statistic": None, "p_value": None}
    column_sums = np.sum(matrix, axis=0)
    row_sums = np.sum(matrix, axis=1)
    k = matrix.shape[1]
    denominator = k * np.sum(row_sums) - np.sum(row_sums**2)
    statistic = (
        (k - 1) * (k * np.sum(column_sums**2) - np.sum(column_sums) ** 2) / denominator
        if denominator > 0
        else 0.0
    )
    return {
        "paired_trials": len(perturbations),
        "config_ids": config_ids,
        "statistic": float(statistic),
        "degrees_of_freedom": k - 1,
        "p_value": float(scipy_stats.chi2.sf(statistic, k - 1)),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (total - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def paired_mcnemar(outcomes: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    by_config: dict[str, dict[str, int]] = defaultdict(dict)
    for row in outcomes:
        by_config[str(row["config_id"])][str(row["perturbation_id"])] = int(row[field])
    rows = []
    for left, right in itertools.combinations(sorted(by_config), 2):
        shared = sorted(set(by_config[left]) & set(by_config[right]))
        left_only = sum(by_config[left][key] == 1 and by_config[right][key] == 0 for key in shared)
        right_only = sum(by_config[left][key] == 0 and by_config[right][key] == 1 for key in shared)
        discordant = left_only + right_only
        p_value = (
            float(scipy_stats.binomtest(min(left_only, right_only), discordant, 0.5, alternative="two-sided").pvalue)
            if discordant
            else 1.0
        )
        rows.append({
            "left": left, "right": right, "paired_trials": len(shared),
            "left_only": left_only, "right_only": right_only, "p_value_raw": p_value,
        })
    adjusted = holm_adjust([row["p_value_raw"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_value_holm"] = value
        row["reject_at_0_05"] = value < 0.05
    return rows


def arm_rates(outcomes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rates = {}
    for arm in CONFIRMATORY_ARMS:
        rows = [row for row in outcomes if row["config_id"] == arm]
        rates[arm] = {
            "trials": len(rows),
            "off_reference_trials_pct": 100.0 * sum(row[FIELD] for row in rows) / len(rows),
            "exact_coverage_pct": 100.0 * sum(row[EXACT_FIELD] for row in rows) / len(rows),
        }
    return rates


def check_published(product: str, rates: dict[str, Any], cq: dict[str, Any], mc: list[dict[str, Any]]) -> tuple[int, list[str]]:
    failures: list[str] = []
    checks = 0
    for arm, (off_reference, exact) in PUBLISHED_TABLE_A1[product].items():
        for value, want, label in ((rates[arm]["off_reference_trials_pct"], off_reference, "off-reference trials %"),
                                   (rates[arm]["exact_coverage_pct"], exact, "exact coverage %")):
            checks += 1
            if round(value, 2) != want:
                failures.append(f"Table A1 {product} {arm} {label}: regen={value:.2f} published={want:.2f}")
    statistic, p_value = PUBLISHED_COCHRAN_Q[product]
    checks += 2
    if round(cq["statistic"], 2) != statistic:
        failures.append(f"Cochran Q {product}: regen={cq['statistic']:.4f} published={statistic}")
    if float(f"{cq['p_value']:.2e}") != p_value:
        failures.append(f"Cochran Q p {product}: regen={cq['p_value']:.3e} published={p_value:.2e}")
    for row in mc:
        checks += 1
        want = PUBLISHED_TABLE_A2[product][(row["left"], row["right"])]
        if float(f"{row['p_value_holm']:.2e}") != want:
            failures.append(f"Table A2 {product} {row['left']} vs {row['right']}: regen={row['p_value_holm']:.3e} published={want:.2e}")
    return checks, failures


def _close(a: Any, b: Any, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a == b
    return abs(float(a) - float(b)) <= tol


def main() -> None:
    report: dict[str, Any] = {"field": FIELD, "arms": list(CONFIRMATORY_ARMS), "products": {}}
    all_pass = True
    published_checks = 0
    published_failures: list[str] = []
    for product, reports_dir in PRODUCTS.items():
        product_out: dict[str, Any] = {}
        for stage in STAGES:
            stats_json = reports_dir / f"{stage}_confirmatory_statistics.json"
            if not stats_json.exists():
                print(f"  SKIP (missing): {product}/{stage}")
                continue
            outcomes, stored = load_outcomes(stats_json)
            cq = cochran_q(outcomes, FIELD)
            mc = paired_mcnemar(outcomes, FIELD)
            stored_cq = stored.get("cochran_q_novelty", {})
            stored_mc = {(r["left"], r["right"]): r for r in stored.get("mcnemar_novelty_holm", [])}
            cq_ok = (
                cq["paired_trials"] == stored_cq.get("paired_trials")
                and _close(cq["statistic"], stored_cq.get("statistic"))
                and _close(cq["p_value"], stored_cq.get("p_value"))
            )
            mc_ok = True
            for row in mc:
                s = stored_mc.get((row["left"], row["right"]))
                if not s or row["left_only"] != s["left_only"] or row["right_only"] != s["right_only"] \
                        or not _close(row["p_value_raw"], s["p_value_raw"]) or not _close(row["p_value_holm"], s["p_value_holm"]):
                    mc_ok = False
            all_pass = all_pass and cq_ok and mc_ok
            product_out[stage] = {"cochran_q": cq, "mcnemar_holm": mc,
                                  "matches_stored": {"cochran_q": cq_ok, "mcnemar": mc_ok}}
            print(f"  {product:7s} {stage:26s} Cochran Q={cq['statistic']:.4f} p={cq['p_value']:.4f} "
                  f"[{'PASS' if cq_ok else 'FAIL'}]  McNemar/Holm [{'PASS' if mc_ok else 'FAIL'}]")
            if stage == "scenario":
                rates = arm_rates(outcomes)
                product_out[stage]["arm_rates"] = rates
                checks, failures = check_published(product, rates, cq, mc)
                published_checks += checks
                published_failures.extend(failures)
                for arm, rate in rates.items():
                    print(f"      {arm:18s} off-reference trials {rate['off_reference_trials_pct']:6.2f}%  "
                          f"exact four-reference coverage {rate['exact_coverage_pct']:6.2f}%")
        report["products"][product] = product_out
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll comparisons vs stored values: {'PASS' if all_pass else 'FAIL'}")
    print(f"Table A1, Table A2 and Cochran's Q vs published: {published_checks - len(published_failures)}/{published_checks} "
          f"[{'PASS' if not published_failures else 'FAIL'}]")
    for failure in published_failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
