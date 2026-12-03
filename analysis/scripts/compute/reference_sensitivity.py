"""Reference-set sensitivity (frozen vs three held-out alternative reference sets), regenerated.

Sanitized, self-contained port of the aggregation/inference half of the study's
``experiments/juicer_repeatability/reference_sensitivity.py``. It regenerates the two
shipped tables behind the reference-set panel of Fig. 11 (Fig. 11c, Appendix A.2):

* ``factorial_by_reference_set.csv`` -- the paired 2x2 loop/RAG/interaction effects,
  sign-flip p-values and clustered bootstrap 95% intervals under each reference set,
  from the per-trial records ``per_trial_metrics_by_reference_set.csv``; it reuses the
  validated functions in ``factorial_effects.py`` (same seed 24092026, 100,000 sign-flip
  draws, 10,000 bootstrap resamples).
* ``coverage_by_reference_set.csv`` -- per-model coverage means/rates, occupancy rank and
  "ordering preserved vs frozen" on the primary (V010-V054) and common (V015-V049)
  holdouts, from the per-(model, variant) cell records stored under
  ``q1.<scope>.coverage.<reference_set>.cells`` in ``reference_sensitivity_results.json``.

Scope note: the per-trial / per-cell coverage counts are the output of nearest-reference
matching on embeddings (and, for the alternative sets, of re-deriving medoids from the
held-out blocks). Those counts are shipped as records; the embedding step is not
re-executed here (see REPRODUCIBILITY.md).

Security note (workspace Secure-Python rule 1): input paths are repo-relative constants
resolved from ``__file__``; nothing is taken from user input / argv / env.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from factorial_effects import (
    EFFECT_NAMES,
    clustered_bootstrap_effects,
    factorial_effects,
    paired_sign_flip_p_value,
)

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability" / "reference_sensitivity"
PER_TRIAL_CSV = DATA / "per_trial_metrics_by_reference_set.csv"
RESULTS_JSON = DATA / "reference_sensitivity_results.json"
STORED_FACTORIAL_CSV = DATA / "factorial_by_reference_set.csv"
STORED_COVERAGE_CSV = DATA / "coverage_by_reference_set.csv"
OUT_FACTORIAL_CSV = DATA / "factorial_by_reference_set_regenerated.csv"
OUT_COVERAGE_CSV = DATA / "coverage_by_reference_set_regenerated.csv"

REFERENCE_SETS = ("frozen", "alt_v005_v009", "alt_v010_v014", "alt_v050_v054")
CONFIG_IDS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
COVERAGE_METRICS = ("entity_match_count", "distinct_reference_occupancy", "threshold_max_cardinality")
HISTORICAL_METRIC = "historical_max_similarity_hungarian"
FACTORIAL_METRICS = COVERAGE_METRICS + (HISTORICAL_METRIC,)
REFERENCE_COUNT = 16
SCOPES = {
    "primary_holdout": ("V010-V054 (45)", 45),
    "common_holdout": ("V015-V049 (35)", 35),
}


def load_per_trial(path: Path) -> dict[str, list[dict[str, Any]]]:
    by_set: dict[str, list[dict[str, Any]]] = {label: [] for label in REFERENCE_SETS}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            label = raw["reference_set"].strip()
            if label not in by_set:
                raise ValueError(f"unexpected reference set label: {label}")
            row: dict[str, Any] = {"arm": raw["arm"].strip(), "perturbation_id": raw["perturbation_id"].strip()}
            for metric in FACTORIAL_METRICS:
                row[metric] = float(raw[metric])
            by_set[label].append(row)
    return by_set


def factorial_rows(by_set: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for label in REFERENCE_SETS:
        for metric in FACTORIAL_METRICS:
            effects = factorial_effects(by_set[label], metric)
            intervals = clustered_bootstrap_effects(effects["trial_rows"])
            for name in EFFECT_NAMES:
                series = [float(row[name]) for row in effects["trial_rows"]]
                low, high = intervals[name]
                out.append({
                    "reference_set": label,
                    "metric": metric,
                    "metric_is_historical": metric == HISTORICAL_METRIC,
                    "denominator": REFERENCE_COUNT,
                    "effect": name,
                    "estimate": effects[name]["estimate"],
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_value_sign_flip": paired_sign_flip_p_value(series),
                    "paired_trials": effects[name]["paired_trials"],
                    "nonzero_trials": sum(1 for value in series if value != 0.0),
                    "ci_spans_zero": not (low > 0.0 or high < 0.0),
                })
    return out


def _per_config_means(cells: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    means: dict[str, dict[str, float]] = {}
    for config_id in CONFIG_IDS:
        subset = [cell for cell in cells if cell["config_id"] == config_id]
        if not subset:
            raise ValueError(f"{config_id}: no evaluation cells")
        means[config_id] = {
            metric: sum(float(cell[metric]) for cell in subset) / len(subset) for metric in FACTORIAL_METRICS
        }
        means[config_id]["cells"] = len(subset)
    return means


def _ordering(means: dict[str, dict[str, float]], metric: str) -> list[str]:
    return sorted(CONFIG_IDS, key=lambda key: (-means[key][metric], key))


def coverage_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for scope_name, (variants_summary, expected_cells) in SCOPES.items():
        scope = results["q1"][scope_name]
        labels = [label for label in REFERENCE_SETS if label in scope["coverage"]]
        means = {label: _per_config_means(scope["coverage"][label]["cells"]) for label in labels}
        frozen_order = _ordering(means["frozen"], "distinct_reference_occupancy")
        for label in labels:
            order = _ordering(means[label], "distinct_reference_occupancy")
            for config_id in CONFIG_IDS:
                m = means[label][config_id]
                if m["cells"] != expected_cells:
                    raise ValueError(f"{scope_name}/{label}/{config_id}: {m['cells']} cells, expected {expected_cells}")
                out.append({
                    "scope": scope_name,
                    "evaluation_variants": variants_summary,
                    "evaluation_cells_per_config": expected_cells,
                    "reference_set": label,
                    "config_id": config_id,
                    "denominator": REFERENCE_COUNT,
                    "entity_match_mean_out_of_16": m["entity_match_count"],
                    "entity_match_rate_pct": 100.0 * m["entity_match_count"] / REFERENCE_COUNT,
                    "distinct_reference_occupancy_mean_out_of_16": m["distinct_reference_occupancy"],
                    "distinct_reference_occupancy_rate_pct": 100.0 * m["distinct_reference_occupancy"] / REFERENCE_COUNT,
                    "threshold_max_cardinality_mean_out_of_16": m["threshold_max_cardinality"],
                    "threshold_max_cardinality_rate_pct": 100.0 * m["threshold_max_cardinality"] / REFERENCE_COUNT,
                    "historical_hungarian_mean_out_of_16": m[HISTORICAL_METRIC],
                    "occupancy_rank_best_is_1": order.index(config_id) + 1,
                    "ordering_preserved_vs_frozen": order == frozen_order,
                })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(regen: list[dict[str, Any]], stored_path: Path, key: tuple[str, ...], tol: float = 1e-9) -> tuple[int, int]:
    with stored_path.open("r", encoding="utf-8", newline="") as handle:
        stored = {tuple(row[k] for k in key): row for row in csv.DictReader(handle)}
    mismatches = 0
    for row in regen:
        ref = stored.get(tuple(str(row[k]) for k in key))
        if ref is None:
            mismatches += 1
            print(f"    missing in stored: {[row[k] for k in key]}")
            continue
        for field, value in row.items():
            if isinstance(value, bool):
                ok = str(value) == ref[field]
            elif isinstance(value, (int, float)):
                ok = abs(float(value) - float(ref[field])) <= tol
            else:
                ok = str(value) == ref[field]
            if not ok:
                mismatches += 1
                print(f"    mismatch {[row[k] for k in key]} {field}: regen={value} stored={ref[field]}")
    if len(stored) != len(regen):
        mismatches += 1
        print(f"    row count differs: regen={len(regen)} stored={len(stored)}")
    return len(regen), mismatches


def main() -> None:
    fac = factorial_rows(load_per_trial(PER_TRIAL_CSV))
    write_csv(OUT_FACTORIAL_CSV, fac)
    n_fac, bad_fac = compare(fac, STORED_FACTORIAL_CSV, ("reference_set", "metric", "effect"))
    print(f"factorial_by_reference_set: {n_fac} rows, {bad_fac} mismatches [{'PASS' if not bad_fac else 'FAIL'}]")

    cov = coverage_rows(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    write_csv(OUT_COVERAGE_CSV, cov)
    n_cov, bad_cov = compare(cov, STORED_COVERAGE_CSV, ("scope", "reference_set", "config_id"))
    print(f"coverage_by_reference_set:  {n_cov} rows, {bad_cov} mismatches [{'PASS' if not bad_cov else 'FAIL'}]")

    for row in fac:
        if row["metric"] == "threshold_max_cardinality":
            print(f"  {row['reference_set']:14s} {row['effect']:22s} est={row['estimate']:+.2f} "
                  f"ci=[{row['ci95_low']:+.2f},{row['ci95_high']:+.2f}] p={row['p_value_sign_flip']:.4f}")
    print(f"wrote {OUT_FACTORIAL_CSV}\nwrote {OUT_COVERAGE_CSV}")


if __name__ == "__main__":
    main()
