"""Assessor-based accuracy statistics, regenerated from the stored per-entity assessor scores.

Sanitized, self-contained port of the two study scripts that turn the stored GPT-6-Astra
(effort=max) assessor responses into the reported accuracy statistics:

* single-call vs agentic end-to-end (Table 8, Figs. 12-13; ``assessor_accuracy_comparison.json``):
  per-criterion 0-2 means with bootstrap CIs and Wilson rates, trial-level accuracy with
  bootstrap CIs, paired per-trial differences with bootstrap CIs and Wilcoxon signed-rank
  p-values, entity-level per-criterion differences, and the fabricated-standard diagnostic.
  Bootstrap streams: ``numpy.random.default_rng([20261004, k])`` with k incremented in a
  fixed order (46 streams); 10,000 resamples; Wilson z = 1.959963984540054.
* 2x2 architecture ablation + C2 (``ablation_accuracy_results.json``): per-arm accuracy and
  per-criterion means (same seed scheme, restarted at k = 0), the loop/RAG/interaction
  factorial and simple effects on per-trial accuracy, and C2-minus-cell contrasts (block
  bootstrap + paired sign-flip, seed 24092026, reusing ``factorial_effects.py``).

Inputs (score-only records; no rationales, no corpus text):
    singlecall_assessment/reports/judge_assess_singlecall.jsonl
    singlecall_assessment/reports/judge_assess_wf_wf_gpt_5_6_sol_xhigh.jsonl   (= ablation cell loop_rag)
    singlecall_assessment/reports/accuracy.json                               (frozen per-trial, self-check)
    architecture_ablation_accuracy/reports/judge_assess_{loop_norag,single_rag,single_norag,c2}.jsonl
Each JSONL row: ``record_id`` (arm:trial::generated scenario title), ``lifecycle_stage``,
``scenario_scores`` (4 criteria, 0-2) and ``requirements[]`` (``req_id``, 8 criterion
scores 0-2, ``fabricated_standard``). Resume-duplicated ``record_id`` lines are dropped,
keeping the first occurrence, exactly as in the study code.

No model/API/network access. Security note (workspace Secure-Python rule 1): input paths are
repo-relative constants resolved from ``__file__``; nothing is taken from user input/argv/env.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from factorial_effects import (
    ARM_ORDER,
    EFFECT_NAMES,
    PERTURBATION_IDS,
    clustered_bootstrap_effects,
    factorial_effects,
    paired_sign_flip_p_value,
)

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
SC_REPORTS = DATA / "singlecall_assessment" / "reports"
AB_REPORTS = DATA / "architecture_ablation_accuracy" / "reports"
SINGLECALL_JSONL = SC_REPORTS / "judge_assess_singlecall.jsonl"
AGENTIC_JSONL = SC_REPORTS / "judge_assess_wf_wf_gpt_5_6_sol_xhigh.jsonl"
FINAL_ACCURACY_JSON = SC_REPORTS / "accuracy.json"
STORED_COMPARISON_JSON = SC_REPORTS / "accuracy_comparison" / "assessor_accuracy_comparison.json"
STORED_ABLATION_JSON = AB_REPORTS / "ablation_accuracy_results.json"
OUT_COMPARISON_JSON = SC_REPORTS / "accuracy_comparison" / "assessor_accuracy_comparison_regenerated.json"
OUT_ABLATION_JSON = AB_REPORTS / "ablation_accuracy_results_regenerated.json"

ABLATION_JSONL = {
    "loop_rag": AGENTIC_JSONL,
    "loop_norag": AB_REPORTS / "judge_assess_loop_norag.jsonl",
    "single_rag": AB_REPORTS / "judge_assess_single_rag.jsonl",
    "single_norag": AB_REPORTS / "judge_assess_single_norag.jsonl",
    "c2": AB_REPORTS / "judge_assess_c2.jsonl",
}
ABLATION_ARMS = ("loop_rag", "loop_norag", "single_rag", "single_norag", "c2")
CELL_ARMS = ARM_ORDER

N_RESAMPLES = 10_000
ACCURACY_SEED = 20261004
Z_95 = 1.959963984540054
SCENARIO_CRITERIA = ("plausibility", "product_specificity", "non_hallucination", "lifecycle_clarity")
ALL_REQUIREMENT_CRITERIA = (
    "technical_validity",
    "relevance_to_parent_scenario",
    "category_correctness",
    "failure_mode_plausibility",
    "applicable_standards_appropriateness",
    "grounding_consistency",
    "priority_sanity",
    "simulatability",
)
EXCLUDED_RAG_CRITERIA = ("grounding_consistency", "applicable_standards_appropriateness")
REQUIREMENT_CRITERIA = tuple(c for c in ALL_REQUIREMENT_CRITERIA if c not in EXCLUDED_RAG_CRITERIA)
TRIAL_RE = re.compile(r"P\d{3}")
METRICS = ("overall", "scenario", "requirement")
# Table 8: single-call and agentic trial means with 95% intervals and the paired single-call minus
# agentic difference, as fractions rounded to 3 dp (the table shows them as percentages), and the
# Wilcoxon p-value.
PUBLISHED_TABLE_8 = {
    "overall": ((0.918, 0.915, 0.922), (0.937, 0.934, 0.939), (-0.018, -0.022, -0.015), "<0.001"),
    "scenario": ((0.880, 0.877, 0.883), (0.887, 0.881, 0.893), (-0.007, -0.012, -0.002), 0.021),
    "requirement": ((0.928, 0.924, 0.932), (0.949, 0.946, 0.952), (-0.021, -0.026, -0.016), "<0.001"),
}
# Fig. 13 and Section 4.4: criterion means on the 0-2 scale (single-call, agentic).
PUBLISHED_FIG_13 = {"technical_validity": (1.627, 1.891), "non_hallucination": (1.040, 1.100)}


# --------------------------------------------------------------------------- CI primitives
def _child_rng(counter: list[int]) -> np.random.Generator:
    rng = np.random.default_rng([ACCURACY_SEED, counter[0]])
    counter[0] += 1
    return rng


def bootstrap_mean_ci(values: list[float], counter: list[int]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"low": None, "high": None, "boot_mean": None, "boot_sd": None}
    idx = _child_rng(counter).integers(0, arr.size, size=(N_RESAMPLES, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "boot_mean": float(means.mean()), "boot_sd": float(means.std(ddof=1))}


def bootstrap_two_sample_diff_ci(a: list[float], b: list[float], counter: list[int]) -> dict[str, Any]:
    arr_a, arr_b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if arr_a.size == 0 or arr_b.size == 0:
        return {"diff": None, "low": None, "high": None}
    rng = _child_rng(counter)
    ia = rng.integers(0, arr_a.size, size=(N_RESAMPLES, arr_a.size))
    ib = rng.integers(0, arr_b.size, size=(N_RESAMPLES, arr_b.size))
    diffs = arr_a[ia].mean(axis=1) - arr_b[ib].mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(arr_a.mean() - arr_b.mean()), "low": float(low), "high": float(high)}


def bootstrap_paired_diff_ci(diffs: list[float], counter: list[int]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return {"mean_diff": None, "low": None, "high": None}
    idx = _child_rng(counter).integers(0, arr.size, size=(N_RESAMPLES, arr.size))
    low, high = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return {"mean_diff": float(arr.mean()), "low": float(low), "high": float(high)}


def wilson_interval(successes: int, trials: int) -> dict[str, float | None]:
    if trials <= 0:
        return {"low": None, "high": None}
    p_hat = successes / trials
    denom = 1.0 + Z_95 * Z_95 / trials
    center = (p_hat + Z_95 * Z_95 / (2 * trials)) / denom
    half = (Z_95 * math.sqrt(p_hat * (1 - p_hat) / trials + Z_95 * Z_95 / (4 * trials * trials))) / denom
    return {"low": float(max(0.0, center - half)), "high": float(min(1.0, center + half))}


def clustered_bootstrap_paired_mean(values: list[float], *, iterations: int = 10_000, seed: int = 24092026) -> tuple[float, float]:
    import random

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled = [values[rng.randrange(len(values))] for _ in values]
        draws.append(sum(sampled) / len(sampled))
    draws.sort()
    return draws[math.floor(0.025 * (len(draws) - 1))], draws[math.ceil(0.975 * (len(draws) - 1))]


# --------------------------------------------------------------------------- records
def _trial_of(record_id: str) -> str:
    match = TRIAL_RE.search(record_id)
    if not match:
        raise ValueError(f"no trial id (P###) in record_id {record_id!r}")
    return match.group(0)


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["record_id"] in seen:
                continue
            seen.add(rec["record_id"])
            records.append({
                "trial": _trial_of(rec["record_id"]),
                "scenario_scores": {c: int(rec["scenario_scores"][c]) for c in SCENARIO_CRITERIA},
                "requirements": [
                    {
                        "scores": {c: int(r["scores"][c]) for c in ALL_REQUIREMENT_CRITERIA},
                        "fabricated": 1 if r.get("fabricated_standard") else 0,
                    }
                    for r in rec["requirements"]
                ],
            })
    return records


def entity_criterion_values(records: list[dict[str, Any]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {c: [] for c in SCENARIO_CRITERIA + ALL_REQUIREMENT_CRITERIA}
    for rec in records:
        for c in SCENARIO_CRITERIA:
            out[c].append(rec["scenario_scores"][c])
        for req in rec["requirements"]:
            for c in ALL_REQUIREMENT_CRITERIA:
                out[c].append(req["scores"][c])
    return out


def fabricated_values(records: list[dict[str, Any]]) -> list[int]:
    return [req["fabricated"] for rec in records for req in rec["requirements"]]


def trial_level(records: list[dict[str, Any]], req_criteria: tuple[str, ...]) -> dict[str, dict[str, float]]:
    by_trial: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        bucket = by_trial.setdefault(rec["trial"], {"scenario": [], "requirement": []})
        bucket["scenario"].append(sum(rec["scenario_scores"][c] for c in SCENARIO_CRITERIA) / (2 * len(SCENARIO_CRITERIA)))
        for req in rec["requirements"]:
            bucket["requirement"].append(sum(req["scores"][c] for c in req_criteria) / (2 * len(req_criteria)))
    return {
        t: {
            "scenario": float(np.mean(b["scenario"])),
            "requirement": float(np.mean(b["requirement"])),
            "overall": float(np.mean(b["scenario"] + b["requirement"])),
        }
        for t, b in by_trial.items()
    }


def frozen_per_trial(arm_id: str) -> dict[str, dict[str, float]]:
    payload = json.loads(FINAL_ACCURACY_JSON.read_text(encoding="utf-8"))
    for arm in payload["arms"]:
        if arm["arm"] == arm_id:
            return {
                _trial_of(row["trial_id"]): {
                    "overall": float(row["overall_accuracy"]),
                    "scenario": float(row["scenario_accuracy"]),
                    "requirement": float(row["requirement_accuracy"]),
                }
                for row in arm["aggregate"]["per_trial"]
            }
    raise KeyError(arm_id)


def max_trial_diff(records: list[dict[str, Any]], frozen: dict[str, dict[str, float]]) -> float:
    recomputed = trial_level(records, ALL_REQUIREMENT_CRITERIA)
    return max(abs(vals[m] - frozen[t][m]) for t, vals in recomputed.items() for m in METRICS)


# --------------------------------------------------------------------------- single-call vs agentic
def comparison_criterion_block(values: list[int], counter: list[int]) -> dict[str, Any]:
    n = len(values)
    boot = bootstrap_mean_ci([float(v) for v in values], counter)
    valid = sum(1 for v in values if v == 2)
    acceptable = sum(1 for v in values if v >= 1)
    levels = {str(c): sum(1 for v in values if v == c) for c in (0, 1, 2)}
    return {
        "n": n,
        "mean_0_2": float(sum(values) / n),
        "mean_ci95": {"low": boot["low"], "high": boot["high"]},
        "level_counts": levels,
        "level_rates": {k: v / n for k, v in levels.items()},
        "valid_rate": {"count": valid, "rate": valid / n, "wilson_ci95": wilson_interval(valid, n)},
        "acceptable_rate": {"count": acceptable, "rate": acceptable / n, "wilson_ci95": wilson_interval(acceptable, n)},
    }


def comparison_arm_section(records: list[dict[str, Any]], counter: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    ecv = entity_criterion_values(records)
    per_criterion = {}
    for crit in SCENARIO_CRITERIA + ALL_REQUIREMENT_CRITERIA:
        per_criterion[crit] = comparison_criterion_block(ecv[crit], counter)
    tl = trial_level(records, REQUIREMENT_CRITERIA)
    trials = sorted(tl)
    trial_out: dict[str, Any] = {"n_trials": len(trials)}
    for metric in METRICS:
        vals = [tl[t][metric] for t in trials]
        boot = bootstrap_mean_ci(vals, counter)
        trial_out[metric] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "ci95": {"low": boot["low"], "high": boot["high"]},
        }
    fab = fabricated_values(records)
    section = {
        "n_scenarios": len(records),
        "n_requirements": sum(len(r["requirements"]) for r in records),
        "per_criterion": per_criterion,
        "trial_level_accuracy": trial_out,
        "fabricated_standard_rate": {
            "count": int(sum(fab)), "n": len(fab), "rate": sum(fab) / len(fab),
            "wilson_ci95": wilson_interval(int(sum(fab)), len(fab)),
        },
    }
    return section, tl


def build_comparison() -> dict[str, Any]:
    counter = [0]
    records = {"singlecall": load_records(SINGLECALL_JSONL), "wf:gpt-5.6-sol_xhigh": load_records(AGENTIC_JSONL)}
    max_abs = max(max_trial_diff(recs, frozen_per_trial(arm)) for arm, recs in records.items())
    arms, tvals = {}, {}
    for name, recs in records.items():
        arms[name], tvals[name] = comparison_arm_section(recs, counter)

    a, b = "singlecall", "wf:gpt-5.6-sol_xhigh"
    common = sorted(set(tvals[a]) & set(tvals[b]))
    trial_contrasts: dict[str, Any] = {"n_paired_trials": len(common)}
    for metric in METRICS:
        va = [tvals[a][t][metric] for t in common]
        vb = [tvals[b][t][metric] for t in common]
        paired = bootstrap_paired_diff_ci([x - y for x, y in zip(va, vb)], counter)
        w = stats.wilcoxon(va, vb)
        trial_contrasts[metric] = {
            "singlecall_mean": float(np.mean(va)),
            "agentic_mean": float(np.mean(vb)),
            "mean_paired_diff": paired["mean_diff"],
            "paired_diff_ci95": {"low": paired["low"], "high": paired["high"]},
            "wilcoxon_signed_rank": {"statistic": float(w.statistic), "p_value": float(w.pvalue)},
        }

    ecv_a, ecv_b = entity_criterion_values(records[a]), entity_criterion_values(records[b])
    per_criterion = {}
    for crit in SCENARIO_CRITERIA + ALL_REQUIREMENT_CRITERIA:
        va, vb = [float(v) for v in ecv_a[crit]], [float(v) for v in ecv_b[crit]]
        diff = bootstrap_two_sample_diff_ci(va, vb, counter)
        per_criterion[crit] = {
            "singlecall_mean_0_2": float(np.mean(va)),
            "agentic_mean_0_2": float(np.mean(vb)),
            "mean_diff": diff["diff"],
            "diff_ci95": {"low": diff["low"], "high": diff["high"]},
            "ci_excludes_zero": diff["low"] > 0 or diff["high"] < 0,
        }

    fa, fb = fabricated_values(records[a]), fabricated_values(records[b])
    fab_diff = bootstrap_two_sample_diff_ci([float(x) for x in fa], [float(x) for x in fb], counter)
    return {
        "determinism": {"rng_streams_used": counter[0]},
        "self_check": {"full8_reproduces_accuracy_json": max_abs < 1e-9, "max_abs_trial_diff": max_abs},
        "arms": arms,
        "contrasts": {
            "trial_level": trial_contrasts,
            "per_criterion": per_criterion,
            "fabricated_standard": {
                "singlecall_rate": sum(fa) / len(fa),
                "agentic_rate": sum(fb) / len(fb),
                "singlecall_wilson_ci95": wilson_interval(int(sum(fa)), len(fa)),
                "agentic_wilson_ci95": wilson_interval(int(sum(fb)), len(fb)),
                "mean_diff": fab_diff["diff"],
                "diff_ci95": {"low": fab_diff["low"], "high": fab_diff["high"]},
            },
        },
    }


# --------------------------------------------------------------------------- 2x2 ablation + C2
def ablation_arm_section(records: list[dict[str, Any]], counter: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    ecv = entity_criterion_values(records)
    per_criterion = {}
    for crit in SCENARIO_CRITERIA + ALL_REQUIREMENT_CRITERIA:
        values = ecv[crit]
        n = len(values)
        boot = bootstrap_mean_ci([float(v) for v in values], counter)
        levels = {str(c): sum(1 for v in values if v == c) for c in (0, 1, 2)}
        per_criterion[crit] = {
            "n": n,
            "mean_0_2": float(sum(values) / n),
            "mean_ci95": {"low": boot["low"], "high": boot["high"]},
            "level_rates": {k: v / n for k, v in levels.items()},
        }
    tl = trial_level(records, REQUIREMENT_CRITERIA)
    trials = sorted(tl)
    trial_out: dict[str, Any] = {"n_trials": len(trials)}
    for metric in METRICS:
        vals = [tl[t][metric] for t in trials]
        boot = bootstrap_mean_ci(vals, counter)
        trial_out[metric] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "ci95": {"low": boot["low"], "high": boot["high"]},
        }
    fab = fabricated_values(records)
    section = {
        "n_scenarios": len(records),
        "n_requirements": sum(len(r["requirements"]) for r in records),
        "per_criterion": per_criterion,
        "trial_level_accuracy": trial_out,
        "fabricated_standard_rate": {
            "count": int(sum(fab)), "n": len(fab), "rate": sum(fab) / len(fab),
            "wilson_ci95": wilson_interval(int(sum(fab)), len(fab)),
        },
    }
    return section, tl


def simple_effects(trial_values: dict[str, dict[str, dict[str, float]]], metric: str) -> dict[str, Any]:
    definitions = {
        "rag_within_loop": ("loop_rag", "loop_norag"),
        "rag_within_single": ("single_rag", "single_norag"),
        "loop_within_rag": ("loop_rag", "single_rag"),
        "loop_within_norag": ("loop_norag", "single_norag"),
    }
    out = {}
    for name, (left, right) in definitions.items():
        series = [trial_values[left][p][metric] - trial_values[right][p][metric] for p in PERTURBATION_IDS]
        low, high = clustered_bootstrap_paired_mean(series)
        out[name] = {
            "estimate": sum(series) / len(series),
            "ci95": [low, high],
            "p_value_sign_flip": paired_sign_flip_p_value(series),
            "ci_excludes_zero": low > 0.0 or high < 0.0,
        }
    return out


def build_ablation() -> dict[str, Any]:
    counter = [0]
    records = {arm: load_records(ABLATION_JSONL[arm]) for arm in ABLATION_ARMS}
    max_abs = max_trial_diff(records["loop_rag"], frozen_per_trial("wf:gpt-5.6-sol_xhigh"))
    arms, tvals = {}, {}
    for arm in ABLATION_ARMS:
        arms[arm], tvals[arm] = ablation_arm_section(records[arm], counter)

    factorial: dict[str, Any] = {}
    for stat_metric, key in (("requirement_accuracy", "requirement"), ("overall_accuracy", "overall")):
        rows = [
            {"arm": arm, "perturbation_id": p, stat_metric: tvals[arm][p][key]}
            for arm in CELL_ARMS for p in sorted(tvals["loop_rag"])
        ]
        effects = factorial_effects(rows, stat_metric)
        intervals = clustered_bootstrap_effects(effects["trial_rows"])
        summary: dict[str, Any] = {}
        for name in EFFECT_NAMES:
            series = [float(row[name]) for row in effects["trial_rows"]]
            low, high = intervals[name]
            summary[name] = {
                "estimate": effects[name]["estimate"],
                "ci95": [low, high],
                "p_value_sign_flip": paired_sign_flip_p_value(series),
                "paired_trials": effects[name]["paired_trials"],
                "ci_excludes_zero": low > 0.0 or high < 0.0,
            }
        summary["simple_effects"] = simple_effects(tvals, key)
        factorial[stat_metric] = summary

    c2: dict[str, Any] = {}
    trials = sorted(tvals["c2"])
    for key in ("requirement", "overall"):
        c2[key] = {}
        for comparator in CELL_ARMS:
            diffs = [tvals["c2"][t][key] - tvals[comparator][t][key] for t in trials]
            low, high = clustered_bootstrap_paired_mean(diffs)
            c2[key][comparator] = {
                "c2_mean": float(np.mean([tvals["c2"][t][key] for t in trials])),
                "comparator_mean": float(np.mean([tvals[comparator][t][key] for t in trials])),
                "mean_diff": float(np.mean(diffs)),
                "ci95": [low, high],
                "p_value_sign_flip": paired_sign_flip_p_value(diffs),
                "ci_excludes_zero": low > 0.0 or high < 0.0,
            }
    return {
        "self_check": {"cellA_full8_reproduces_FINAL_agentic": max_abs < 1e-9, "max_abs_trial_diff": max_abs},
        "arms": arms,
        "factorial": factorial,
        "c2_contrasts": c2,
    }


# --------------------------------------------------------------------------- validation
def compare(regen: Any, stored: Any, path: str = "", tol: float = 1e-9) -> list[str]:
    """Every leaf of ``regen`` must exist in ``stored`` and match (numbers within ``tol``)."""
    problems: list[str] = []
    if isinstance(regen, dict):
        if not isinstance(stored, dict):
            return [f"{path}: stored is not an object"]
        for key, value in regen.items():
            if key not in stored:
                problems.append(f"{path}.{key}: missing in stored")
            else:
                problems += compare(value, stored[key], f"{path}.{key}", tol)
    elif isinstance(regen, list):
        if not isinstance(stored, list) or len(stored) != len(regen):
            return [f"{path}: list length differs"]
        for index, (left, right) in enumerate(zip(regen, stored)):
            problems += compare(left, right, f"{path}[{index}]", tol)
    elif isinstance(regen, bool) or regen is None or isinstance(regen, str):
        if regen != stored:
            problems.append(f"{path}: regen={regen!r} stored={stored!r}")
    elif isinstance(regen, (int, float)):
        if stored is None or abs(float(regen) - float(stored)) > tol:
            problems.append(f"{path}: regen={regen} stored={stored}")
    return problems


def leaf_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(leaf_count(v) for v in value.values())
    if isinstance(value, list):
        return sum(leaf_count(v) for v in value)
    return 1


def check_published(regen: dict[str, Any]) -> tuple[int, list[str]]:
    """Compare with Table 8 and Fig. 13 at their printed precision (Python 3-dp formatting)."""
    def shown(value: float) -> float:
        return float(f"{value:.3f}")

    arms = (regen["arms"]["singlecall"], regen["arms"]["wf:gpt-5.6-sol_xhigh"])
    checks = 0
    failures: list[str] = []
    for metric, (single, agentic, diff, p_value) in PUBLISHED_TABLE_8.items():
        contrast = regen["contrasts"]["trial_level"][metric]
        got = [
            (arm["trial_level_accuracy"][metric]["mean"], arm["trial_level_accuracy"][metric]["ci95"]["low"],
             arm["trial_level_accuracy"][metric]["ci95"]["high"]) for arm in arms
        ]
        got.append((contrast["mean_paired_diff"], contrast["paired_diff_ci95"]["low"], contrast["paired_diff_ci95"]["high"]))
        for label, values, wants in zip(("single-call", "agentic", "difference"), got, (single, agentic, diff)):
            for value, want in zip(values, wants):
                checks += 1
                if shown(value) != want:
                    failures.append(f"Table 8 {metric} {label}: regen={value:.5f} published={want:.3f}")
        observed_p = contrast["wilcoxon_signed_rank"]["p_value"]
        checks += 1
        if (observed_p >= 0.001) if p_value == "<0.001" else (shown(observed_p) != p_value):
            failures.append(f"Table 8 {metric} Wilcoxon p: regen={observed_p:.3e} published={p_value}")
    for criterion, wants in PUBLISHED_FIG_13.items():
        for arm, want in zip(arms, wants):
            checks += 1
            value = arm["per_criterion"][criterion]["mean_0_2"]
            if shown(value) != want:
                failures.append(f"Fig. 13 {criterion}: regen={value:.4f} published={want:.3f}")
    return checks, failures


def main() -> None:
    for label, builder, stored_path, out_path in (
        ("single-call vs agentic (Table 8)", build_comparison, STORED_COMPARISON_JSON, OUT_COMPARISON_JSON),
        ("2x2 ablation + C2 accuracy", build_ablation, STORED_ABLATION_JSON, OUT_ABLATION_JSON),
    ):
        regen = builder()
        out_path.write_text(json.dumps(regen, indent=2) + "\n", encoding="utf-8")
        problems = compare(regen, json.loads(stored_path.read_text(encoding="utf-8")))
        print(f"{label}: {leaf_count(regen)} values compared, {len(problems)} mismatches "
              f"[{'PASS' if not problems else 'FAIL'}]")
        for problem in problems[:15]:
            print(f"    {problem}")
        if label.startswith("single"):
            for metric in METRICS:
                row = regen["contrasts"]["trial_level"][metric]
                print(f"    {metric:11s} SC={row['singlecall_mean']:.3f} WF={row['agentic_mean']:.3f} "
                      f"diff={row['mean_paired_diff']:+.3f} [{row['paired_diff_ci95']['low']:+.3f},"
                      f"{row['paired_diff_ci95']['high']:+.3f}] Wilcoxon p={row['wilcoxon_signed_rank']['p_value']:.2e}")
            checks, failures = check_published(regen)
            print(f"Table 8 and Fig. 13 vs published: {checks - len(failures)}/{checks} "
                  f"[{'PASS' if not failures else 'FAIL'}]")
            for failure in failures:
                print(f"    {failure}")
        print(f"    wrote {out_path}")


if __name__ == "__main__":
    main()
