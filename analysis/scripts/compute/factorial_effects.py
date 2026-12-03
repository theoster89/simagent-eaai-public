"""Regenerate the 2x2 requirement-ablation factorial effects from shipped per-trial records.

This is a sanitized, self-contained port of the study's analysis code
(``experiments/requirement_ablation/analysis.py``), rewired to read the shipped
per-trial record CSV (``analysis/data/repeatability/requirement_ablation/
per_trial_metrics_2x2.csv``) instead of the frozen study tree / SQLite caches.

It makes **no** model, API, embedding, network, or corpus access and is fully
deterministic. It reproduces, for the requirement stage on the frozen reference
set, the paired loop / RAG / interaction effects behind Fig. 11b and Appendix A.2
(Table 7 reports the configuration means):

* main/interaction effect estimates (paired trial-level contrasts),
* two-sided paired sign-flip p-values (seed 24092026), and
* clustered bootstrap 95% intervals (10,000 resamples, seed 24092026).

Security note (workspace Secure-Python rule 1): the input path is a repo-relative
constant resolved from ``__file__`` and is never taken from user input / argv /
env. Stored model text is not read or evaluated here.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import random
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability" / "requirement_ablation"
INPUT_CSV = DATA / "per_trial_metrics_2x2.csv"
OUTPUT_JSON = DATA / "factorial_results_regenerated.json"
STORED_JSON = ROOT / "data" / "repeatability" / "factorial" / "factorial_results.json"
TOLERANCE = 1e-9

# Locked design: a complete paired 2x2 over 50 perturbations.
ARM_ORDER = ("loop_rag", "loop_norag", "single_rag", "single_norag")
PERTURBATION_IDS = tuple(f"P{index:03d}" for index in range(5, 55))  # P005..P054

# Requirement-stage metrics whose factorial effects the paper reports.
METRICS = (
    "threshold_max_cardinality",     # one-to-one reference coverage (Fig. 11; Table 7)
    "distinct_reference_occupancy",  # reference occupancy
    "entity_match_count",            # nearest-reference alignment
    "novel_entity_count",            # off-reference / novelty
)
SIGN_FLIP_SEED = 24092026
SIGN_FLIP_ITERS = 100_000
BOOTSTRAP_SEED = 24092026
BOOTSTRAP_ITERS = 10_000
EFFECT_NAMES = ("iteration_main_effect", "rag_main_effect", "interaction")
# Fig. 11b and Appendix A.2: one-to-one effect estimate, 95% interval (2 dp) and sign-flip p (3 dp).
PUBLISHED_FIG_11B = {
    "iteration_main_effect": (-0.37, -0.89, 0.17, 0.193),
    "rag_main_effect": (-0.41, -0.78, -0.05, 0.038),
    "interaction": (-0.50, -1.38, 0.40, 0.300),
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {
                "arm": str(raw["arm"]).strip(),
                "perturbation_id": str(raw["perturbation_id"]).strip(),
            }
            for metric in METRICS:
                row[metric] = float(raw[metric])
            rows.append(row)
    return rows


def _complete_trial_values(rows: list[dict[str, Any]], metric: str) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        arm = str(row["arm"])
        perturbation_id = str(row["perturbation_id"])
        if arm not in ARM_ORDER or perturbation_id not in PERTURBATION_IDS:
            raise ValueError(f"invalid arm or perturbation label: {arm} / {perturbation_id}")
        values[perturbation_id][arm] = float(row[metric])
    complete = {pid: arm_values for pid, arm_values in values.items() if set(arm_values) == set(ARM_ORDER)}
    if len(complete) != 50:
        raise ValueError(f"paired factorial analysis requires 50 complete four-arm trials; found {len(complete)}")
    return complete


def factorial_effects(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """Paired trial-level main effects and interaction (entities are never independent)."""
    complete = _complete_trial_values(rows, metric)
    trial_rows: list[dict[str, Any]] = []
    for perturbation_id in PERTURBATION_IDS:
        value = complete[perturbation_id]
        iteration = 0.5 * (value["loop_rag"] + value["loop_norag"] - value["single_rag"] - value["single_norag"])
        rag = 0.5 * (value["loop_rag"] + value["single_rag"] - value["loop_norag"] - value["single_norag"])
        interaction = value["loop_rag"] - value["loop_norag"] - value["single_rag"] + value["single_norag"]
        trial_rows.append({
            "perturbation_id": perturbation_id,
            "iteration_main_effect": iteration,
            "rag_main_effect": rag,
            "interaction": interaction,
        })

    def summarize(name: str) -> dict[str, Any]:
        series = [float(row[name]) for row in trial_rows]
        return {"estimate": sum(series) / len(series), "paired_trials": len(series)}

    result: dict[str, Any] = {"metric": metric, "trial_rows": trial_rows}
    for name in EFFECT_NAMES:
        result[name] = summarize(name)
    return result


def paired_sign_flip_p_value(values: list[float], *, iterations: int = SIGN_FLIP_ITERS, seed: int = SIGN_FLIP_SEED) -> float:
    """Two-sided paired randomization test; exact enumeration for small n, else Monte Carlo."""
    if not values:
        raise ValueError("paired values cannot be empty")
    observed = abs(sum(values) / len(values))
    nonzero = [value for value in values if value != 0]
    if not nonzero:
        return 1.0
    if len(nonzero) <= 20:
        extreme = 0
        total = 0
        for signs in itertools.product((-1.0, 1.0), repeat=len(nonzero)):
            estimate = abs(sum(sign * value for sign, value in zip(signs, nonzero)) / len(values))
            extreme += estimate >= observed - 1e-15
            total += 1
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        estimate = abs(sum(value if rng.random() < 0.5 else -value for value in nonzero) / len(values))
        extreme += estimate >= observed - 1e-15
    return (extreme + 1) / (iterations + 1)


def clustered_bootstrap_effects(trial_rows: list[dict[str, Any]], *, iterations: int = BOOTSTRAP_ITERS, seed: int = BOOTSTRAP_SEED) -> dict[str, tuple[float, float]]:
    """Resample perturbation blocks, retaining every arm within each draw (common index)."""
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in EFFECT_NAMES}
    count = len(trial_rows)
    for _ in range(iterations):
        sampled = [trial_rows[rng.randrange(count)] for _ in range(count)]
        for name in EFFECT_NAMES:
            draws[name].append(sum(float(row[name]) for row in sampled) / count)
    result: dict[str, tuple[float, float]] = {}
    for name, series in draws.items():
        series.sort()
        result[name] = (
            series[math.floor(0.025 * (len(series) - 1))],
            series[math.ceil(0.975 * (len(series) - 1))],
        )
    return result


def main() -> None:
    rows = load_rows(INPUT_CSV)
    report: dict[str, Any] = {
        "source": "per_trial_metrics_2x2.csv (requirement stage, frozen reference set)",
        "design": "paired 2x2 (iteration: Loop/Single) x (retrieval: RAG/NoRAG), 50 perturbations P005-P054",
        "arms": list(ARM_ORDER),
        "paired_trials": 50,
        "sign_flip": {"test": "two-sided paired randomization", "seed": SIGN_FLIP_SEED, "iterations": SIGN_FLIP_ITERS},
        "bootstrap": {"interval": "percentile 2.5/97.5, common-index block resample", "seed": BOOTSTRAP_SEED, "iterations": BOOTSTRAP_ITERS},
        "metrics": {},
    }
    for metric in METRICS:
        effects = factorial_effects(rows, metric)
        intervals = clustered_bootstrap_effects(effects["trial_rows"])
        metric_out: dict[str, Any] = {}
        print(f"[{metric}]")
        for name in EFFECT_NAMES:
            series = [float(row[name]) for row in effects["trial_rows"]]
            entry = {
                "estimate": effects[name]["estimate"],
                "p_value_sign_flip": paired_sign_flip_p_value(series),
                "ci95_bootstrap": list(intervals[name]),
            }
            metric_out[name] = entry
            print(
                f"  {name:22s} est={entry['estimate']:+.4f}  "
                f"p_sign_flip={entry['p_value_sign_flip']:.4f}  "
                f"ci95=[{entry['ci95_bootstrap'][0]:+.3f}, {entry['ci95_bootstrap'][1]:+.3f}]"
            )
        report["metrics"][metric] = metric_out
        arm_means = {
            arm: sum(float(row[metric]) for row in rows if row["arm"] == arm) / len(PERTURBATION_IDS)
            for arm in ARM_ORDER
        }
        metric_out["arm_means"] = arm_means
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUTPUT_JSON}")
    compare_with_stored(report)
    compare_with_published(report)


def half_up(value: float, places: int) -> float:
    """Round as the manuscript does (half away from zero), e.g. 0.1925 -> 0.193."""
    return float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def compare_with_published(report: dict[str, Any]) -> None:
    metric = report["metrics"]["threshold_max_cardinality"]
    failures: list[str] = []
    for name, (estimate, low, high, p_value) in PUBLISHED_FIG_11B.items():
        got = metric[name]
        pairs = (
            (half_up(got["estimate"], 2), estimate, "estimate"),
            (half_up(got["ci95_bootstrap"][0], 2), low, "ci95 low"),
            (half_up(got["ci95_bootstrap"][1], 2), high, "ci95 high"),
            (half_up(got["p_value_sign_flip"], 3), p_value, "sign-flip p"),
        )
        failures.extend(f"{name} {label}: regen={value} published={want}" for value, want, label in pairs if value != want)
    checks = 4 * len(PUBLISHED_FIG_11B)
    print(f"Fig. 11b / Appendix A.2 one-to-one effects vs published: {checks - len(failures)}/{checks} "
          f"[{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")


def compare_with_stored(report: dict[str, Any]) -> None:
    stored = json.loads(STORED_JSON.read_text(encoding="utf-8"))
    compared = 0
    mismatches: list[str] = []

    def check(label: str, got: float, want: float) -> None:
        nonlocal compared
        compared += 1
        if abs(float(got) - float(want)) > TOLERANCE:
            mismatches.append(f"{label}: regenerated={got} stored={want}")

    for metric in METRICS:
        got_metric = report["metrics"][metric]
        want_metric = stored["factorial"][metric]
        for name in EFFECT_NAMES:
            got, want = got_metric[name], want_metric[name]
            check(f"{metric}/{name}/estimate", got["estimate"], want["estimate"])
            check(f"{metric}/{name}/p_sign_flip", got["p_value_sign_flip"], want["p_value_sign_flip"])
            for bound in (0, 1):
                check(f"{metric}/{name}/ci95[{bound}]", got["ci95_bootstrap"][bound], want["ci95"][bound])
        for arm in ARM_ORDER:
            check(f"{metric}/arm_mean/{arm}", got_metric["arm_means"][arm], stored["arm_means"][metric][arm])
    for line in mismatches:
        print("  MISMATCH", line)
    status = "PASS" if not mismatches else "FAIL"
    print(f"Factorial effects, p-values, CIs and arm means vs stored: {compared - len(mismatches)}/{compared} [{status}]")


if __name__ == "__main__":
    main()
