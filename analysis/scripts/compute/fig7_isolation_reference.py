"""Fig. 7 end-to-end vs isolated frozen-reference outcomes, regenerated from per-trial records.

Reproduces the statistics behind Fig. 7 and the Appendix A.2 text: per product and confirmatory
model, for end-to-end and isolated requirement generation,
  * the mean off-reference fraction per trial (requirements with no compatible reference at
    or above the threshold: ``unsupported_generated_count / generated_node_count``),
  * the mean maximum-cardinality (one-to-one) coverage per trial, out of 16 references,
  * the isolated-minus-end-to-end difference in both,
each with a pointwise 95% percentile-bootstrap interval.

Bootstrap (Appendix D.6): 10,000 resamples of the 50 trial-index blocks with replacement,
using COMMON indices within each product, so one index matrix is applied to all six
model x scope series; ``numpy.random.default_rng(20261003)`` is created afresh per product.
Trials are aligned by their sorted perturbation identifiers within each (scope, model) series.

Input: the shipped constrained-mode per-trial bipartite records
``singlecall_assessment/reports/bipartite_coverage_trials.csv`` (juicer) and
``gripper_repeatability_v3/reports/bipartite_coverage_trials.csv`` (gripper).
Validation: the twelve published isolated one-to-one interval endpoints and the six
isolated-minus-end-to-end mean gains (Appendix A.2 text), compared at the published 2 dp.

Security note (workspace Secure-Python rule 1): input paths are repo-relative constants.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "cross_product_analysis" / "fig7_isolation_reference_regenerated.json"
INPUTS = {
    "juicer": DATA / "singlecall_assessment" / "reports" / "bipartite_coverage_trials.csv",
    "gripper": DATA / "gripper_repeatability_v3" / "reports" / "bipartite_coverage_trials.csv",
}
ARMS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
SCOPES = ("requirements-end-to-end", "requirements-isolated")
SEED = 20261003
N_RESAMPLES = 10_000
N_TRIALS = 50

PUBLISHED_ISOLATED_ONE_TO_ONE_CI = {
    "juicer": {"gpt-4o_t0": (10.42, 10.98), "gpt-5.5_xhigh": (10.86, 11.30), "gpt-5.6-sol_xhigh": (11.08, 11.70)},
    "gripper": {"gpt-4o_t0": (8.74, 9.34), "gpt-5.5_xhigh": (10.96, 11.36), "gpt-5.6-sol_xhigh": (10.76, 11.28)},
}
PUBLISHED_ONE_TO_ONE_GAIN = {
    "juicer": {"gpt-4o_t0": 3.90, "gpt-5.5_xhigh": 1.96, "gpt-5.6-sol_xhigh": 4.34},
    "gripper": {"gpt-4o_t0": 7.62, "gpt-5.5_xhigh": 3.32, "gpt-5.6-sol_xhigh": 3.40},
}


def load_series(path: Path) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    rows: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["compatibility_mode"] != "constrained" or r["arm"] not in ARMS or r["stage"] not in SCOPES:
                continue
            generated = float(r["generated_node_count"])
            rows[(r["stage"], r["arm"])].append((
                r["perturbation_id"],
                float(r["unsupported_generated_count"]) / generated,
                float(r["threshold_maximum_cardinality_count"]),
            ))
    series = {}
    for key, values in rows.items():
        values.sort()
        if len(values) != N_TRIALS:
            raise ValueError(f"{key}: expected {N_TRIALS} trials, found {len(values)}")
        series[key] = {
            "off_reference_fraction": np.asarray([v[1] for v in values]),
            "one_to_one_count": np.asarray([v[2] for v in values]),
        }
    return series


def interval(values: np.ndarray, idx: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95_low": float(low), "ci95_high": float(high)}


def build_product(product: str) -> dict[str, Any]:
    series = load_series(INPUTS[product])
    idx = np.random.default_rng(SEED).integers(0, N_TRIALS, size=(N_RESAMPLES, N_TRIALS))
    out: dict[str, Any] = {}
    for arm in ARMS:
        out[arm] = {}
        for metric in ("off_reference_fraction", "one_to_one_count"):
            e2e = series[("requirements-end-to-end", arm)][metric]
            iso = series[("requirements-isolated", arm)][metric]
            out[arm][metric] = {
                "end_to_end": interval(e2e, idx),
                "isolated": interval(iso, idx),
                "isolated_minus_end_to_end": interval(iso - e2e, idx),
            }
    return out


def main() -> None:
    report: dict[str, Any] = {
        "bootstrap": {"seed": SEED, "n_resamples": N_RESAMPLES, "scheme": "common trial indices across the six model x scope series, per product"},
        "products": {},
    }
    checks = 0
    failures = []
    for product in INPUTS:
        result = build_product(product)
        report["products"][product] = result
        for arm in ARMS:
            iso = result[arm]["one_to_one_count"]["isolated"]
            gain = result[arm]["one_to_one_count"]["isolated_minus_end_to_end"]["mean"]
            want_low, want_high = PUBLISHED_ISOLATED_ONE_TO_ONE_CI[product][arm]
            for got, want, label in ((iso["ci95_low"], want_low, "iso CI low"), (iso["ci95_high"], want_high, "iso CI high"),
                                     (gain, PUBLISHED_ONE_TO_ONE_GAIN[product][arm], "iso-e2e gain")):
                checks += 1
                if round(got, 2) != round(want, 2):
                    failures.append(f"{product} {arm} {label}: regen={got:.4f} published={want:.2f}")
            off = result[arm]["off_reference_fraction"]
            print(f"  {product:7s} {arm:18s} one-to-one iso {iso['mean']:.2f} [{iso['ci95_low']:.2f},{iso['ci95_high']:.2f}] "
                  f"gain {gain:+.2f} | off-ref e2e {off['end_to_end']['mean']:.3f} -> iso {off['isolated']['mean']:.3f}")
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nPublished Fig. 7 values reproduced: {checks - len(failures)}/{checks} "
          f"[{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
