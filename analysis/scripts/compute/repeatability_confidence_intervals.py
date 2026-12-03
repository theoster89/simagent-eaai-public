"""Repeatability confidence intervals (cluster counts, coverage, proportions), regenerated.

Sanitized, self-contained port of the study's ``paper/cluster_tables/build_confidence_intervals.py``
(shipped for inspection as ``analysis/scripts/cluster_tables/build_confidence_intervals.py``).
The original re-clusters from the frozen SQLite embedding caches; this port reads instead the
shipped within-block cosine-distance matrices, which are all that average-linkage HAC needs:

    analysis/data/repeatability/<experiment>/clusters/hac_distance_blocks.npz
      one block per (stage, arm[, scenario family]); keys ``<stage>__<arm>__<family>__{condensed,trials,entity_ids}``
      (scipy condensed distances, 1 - cosine, exactly symmetric in the source; family "ALL" for scenarios)

plus the shipped per-trial coverage CSVs and per-trial outcomes. It reproduces, for each
product x confirmatory arm x stage, in the original fixed metric order and with the original
seed scheme ``default_rng([20260925, k])`` (10,000 resamples):
  * within-trial emergent cluster count (valid bootstrap CI),
  * pooled emergent cluster richness with its trial-resampling stability range,
  * entity-match rate, distinct-reference occupancy, Hungarian one-to-one coverage and
    graph reach (from ``bipartite_coverage_trials.csv``),
  * novelty / exact-coverage / duplicate rates (Wilson + bootstrap),
  * the cross-arm Cochran's Q degeneracy audit,
and writes ``confidence_intervals/repeatability_confidence_intervals_regenerated.json``.

SUPPLEMENTARY: these per-arm descriptive intervals are not quoted in the manuscript, and the
study kept no complete stored output of this script version to compare against (only a
100-resample juicer smoke run of an earlier version, not shipped). The published Fig. 7
intervals come from ``fig7_isolation_reference.py`` (common-index scheme); the published HAC
counts, Chao1 and Good-Turing values are validated by ``hac_clustering.py`` and
``cluster_richness.py``. This script's built-in checks are that each HAC block re-cut at the
frozen threshold reproduces the shipped threshold labels and that every pooled cluster count
equals the published ``observed_clusters``. Runtime is ~20 min (HAC is re-run per resample).

Not re-executed: computing the embeddings (text-embedding-3-large) from generated text.
Security note (workspace Secure-Python rules 1/11): input paths are repo-relative constants;
the .npz is loaded with ``allow_pickle=False``; nothing is taken from user input/argv/env.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "confidence_intervals" / "repeatability_confidence_intervals_regenerated.json"

BOOTSTRAP_SEED = 20260925
N_RESAMPLES = 10_000
Z_95 = 1.959963984540054
CONFIRMATORY_ARMS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
STAGES = ("scenario", "requirements-end-to-end", "requirements-isolated")
REFERENCE_COUNT = {"scenario": 4, "requirements-end-to-end": 16, "requirements-isolated": 16}
PRODUCTS: dict[str, dict[str, Any]] = {
    "juicer": {
        "experiment_id": "juicer_repeatability_v2",
        "scenario_threshold": 0.877206135,
        "requirement_threshold": 0.874759345,
        "threshold_labels": {"scenario": "0_877", "requirements-end-to-end": "0_875", "requirements-isolated": "0_875"},
        "bipartite_trials": DATA / "singlecall_assessment" / "reports" / "bipartite_coverage_trials.csv",
    },
    "gripper": {
        "experiment_id": "gripper_repeatability_v3",
        "scenario_threshold": 0.85015178,
        "requirement_threshold": 0.87878219,
        "threshold_labels": {"scenario": "0_850", "requirements-end-to-end": "0_879", "requirements-isolated": "0_879"},
        "bipartite_trials": DATA / "gripper_repeatability_v3" / "reports" / "bipartite_coverage_trials.csv",
    },
}


def statistics_json_path(experiment_id: str, stage: str) -> Path:
    return DATA / experiment_id / "reports" / f"{stage}_confirmatory_statistics.json"


# --------------------------------------------------------------------------- statistic helpers
def describe(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": float(values.mean()) if n else float("nan"),
        "median": float(np.median(values)) if n else float("nan"),
        "sd": sd,
        "se": float(sd / math.sqrt(n)) if n > 0 else float("nan"),
    }


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_resamples: int) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"low": None, "high": None, "boot_mean": None, "boot_sd": None}
    means = values[rng.integers(0, values.size, size=(n_resamples, values.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "boot_mean": float(means.mean()), "boot_sd": float(means.std(ddof=1))}


def wilson_interval(successes: int, trials: int) -> dict[str, float | None]:
    if trials <= 0:
        return {"low": None, "high": None}
    p_hat = successes / trials
    denom = 1.0 + Z_95 * Z_95 / trials
    center = (p_hat + Z_95 * Z_95 / (2 * trials)) / denom
    half = (Z_95 * math.sqrt(p_hat * (1 - p_hat) / trials + Z_95 * Z_95 / (4 * trials * trials))) / denom
    return {"low": float(max(0.0, center - half)), "high": float(min(1.0, center + half))}


def offsets(point: float, low: float | None, high: float | None) -> dict[str, float | None]:
    if low is None or high is None:
        return {"err_low": None, "err_high": None}
    return {"err_low": float(max(0.0, point - low)), "err_high": float(max(0.0, high - point))}


# --------------------------------------------------------------------------- HAC blocks
def _cluster_count(distance: np.ndarray, cut_height: float) -> int:
    n = distance.shape[0]
    if n <= 1:
        return int(n)
    labels = fcluster(linkage(squareform(distance, checks=False), method="average"), t=cut_height, criterion="distance")
    return int(len(set(labels.tolist())))


class ClusterBlock:
    def __init__(self, condensed: np.ndarray, trials: np.ndarray, entity_ids: np.ndarray) -> None:
        self.distance = squareform(np.asarray(condensed, dtype=np.float64), checks=False)
        self.trials = np.asarray(trials)
        self.entity_ids = np.asarray(entity_ids)
        self.trial_to_positions = {trial: np.where(self.trials == trial)[0] for trial in set(self.trials.tolist())}

    def count_full(self, cut_height: float) -> int:
        return _cluster_count(self.distance, cut_height)

    def labels(self, cut_height: float) -> np.ndarray:
        return fcluster(linkage(squareform(self.distance, checks=False), method="average"), t=cut_height, criterion="distance")

    def count_resample(self, sampled_trials: np.ndarray, cut_height: float) -> int:
        gathered = [self.trial_to_positions[t] for t in sampled_trials if t in self.trial_to_positions]
        if not gathered:
            return 0
        positions = np.concatenate(gathered)
        return _cluster_count(self.distance[np.ix_(positions, positions)], cut_height)

    def count_within_trial(self, trial: str, cut_height: float) -> int:
        positions = self.trial_to_positions.get(trial)
        if positions is None or positions.size == 0:
            return 0
        return _cluster_count(self.distance[np.ix_(positions, positions)], cut_height)


def load_blocks(experiment_id: str) -> dict[tuple[str, str], list[tuple[str, ClusterBlock]]]:
    path = DATA / experiment_id / "clusters" / "hac_distance_blocks.npz"
    with np.load(path, allow_pickle=False) as archive:
        keys = sorted({name.rsplit("__", 1)[0] for name in archive.files})
        blocks: dict[tuple[str, str], list[tuple[str, ClusterBlock]]] = defaultdict(list)
        for key in keys:
            stage, arm, family = key.split("__")
            blocks[(stage, arm)].append((family, ClusterBlock(
                archive[f"{key}__condensed"], archive[f"{key}__trials"], archive[f"{key}__entity_ids"])))
    for value in blocks.values():
        value.sort(key=lambda item: item[0])
    return blocks


def within_trial_counts(blocks: list[ClusterBlock], trials: list[str], cut_height: float) -> np.ndarray:
    return np.asarray([sum(b.count_within_trial(t, cut_height) for b in blocks) for t in trials], dtype=np.float64)


def pooled_richness_metric(blocks: list[ClusterBlock], trials: list[str], cut_height: float,
                           published: int | None, rng: np.random.Generator, n_resamples: int) -> dict[str, Any]:
    recomputed = sum(block.count_full(cut_height) for block in blocks)
    trial_array = np.asarray(trials)
    counts = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sampled = trial_array[rng.integers(0, trial_array.size, size=trial_array.size)]
        counts[index] = sum(block.count_resample(sampled, cut_height) for block in blocks)
    low, high = np.percentile(counts, [2.5, 97.5])
    point = int(published) if published is not None else int(recomputed)
    boot_mean = float(counts.mean())
    return {
        "kind": "pooled_count_descriptive",
        "n": int(trial_array.size),
        "point_estimate": point,
        "recomputed_scipy": int(recomputed),
        "recompute_matches_published": None if published is None else bool(recomputed == published),
        "mean": boot_mean,
        "median": float(np.median(counts)),
        "sd": float(counts.std(ddof=1)),
        "se": float(counts.std(ddof=1)),
        "ci_low": float(low),
        "ci_high": float(high),
        "resample_downward_bias": float(point - boot_mean),
        "valid_symmetric_ci": False,
        "degenerate": True,
    }


# --------------------------------------------------------------------------- series inputs
def load_coverage_series(path: Path) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["compatibility_mode"] != "constrained" or row["arm"] not in CONFIRMATORY_ARMS:
                continue
            store = grouped[(row["stage"], row["arm"])]
            store["generated_node_count"].append(float(row["generated_node_count"]))
            store["support_count"].append(float(row["generated_node_support_count"]))
            store["support_fraction"].append(float(row["generated_node_support_fraction"]))
            store["graph_reach_count"].append(float(row["reference_node_coverage_count"]))
            store["occupancy_count"].append(float(row["nearest_reference_occupancy_count"]))
            store["strict_one_to_one_count"].append(float(row["threshold_maximum_cardinality_count"]))
            store["historical_hungarian_count"].append(float(row["maximum_similarity_hungarian_count"]))
    return {key: {name: np.asarray(v) for name, v in store.items()} for key, store in grouped.items()}


def load_payloads(experiment_id: str) -> dict[str, dict[str, Any]]:
    return {stage: json.loads(statistics_json_path(experiment_id, stage).read_text(encoding="utf-8")) for stage in STAGES}


def load_trial_outcomes(payloads: dict[str, dict[str, Any]]) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    result: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for stage in STAGES:
        for row in payloads[stage].get("trial_outcomes", []):
            arm = str(row["config_id"])
            if arm in CONFIRMATORY_ARMS:
                for field in ("novel", "duplicate", "omission", "exact_coverage"):
                    result[(stage, arm)][field].append(int(bool(row[field])))
    return {key: {n: np.asarray(v, dtype=np.float64) for n, v in store.items()} for key, store in result.items()}


# --------------------------------------------------------------------------- metric builders
def count_mean_metric(values: np.ndarray, reference_count: int, rng: np.random.Generator, n_resamples: int) -> dict[str, Any]:
    stats = describe(values)
    boot = bootstrap_mean_ci(values, rng, n_resamples)
    fraction_values = values / reference_count
    fraction_stats = describe(fraction_values)
    fraction_boot = bootstrap_mean_ci(fraction_values, rng, n_resamples)
    return {
        "kind": "count_mean",
        "reference_count": reference_count,
        **stats,
        "ci_low": boot["low"],
        "ci_high": boot["high"],
        **offsets(stats["mean"], boot["low"], boot["high"]),
        "bootstrap_sd": boot["boot_sd"],
        "fraction": {
            "mean": fraction_stats["mean"], "median": fraction_stats["median"],
            "sd": fraction_stats["sd"], "se": fraction_stats["se"],
            "ci_low": fraction_boot["low"], "ci_high": fraction_boot["high"],
            **offsets(fraction_stats["mean"], fraction_boot["low"], fraction_boot["high"]),
        },
        "degenerate": bool(np.isclose(values.min(), values.max())) if values.size else True,
    }


def proportion_metric(binary_values: np.ndarray, rng: np.random.Generator, n_resamples: int,
                      successes: int | None = None, trials_total: int | None = None) -> dict[str, Any]:
    stats = describe(binary_values)
    n_trials = binary_values.size
    successes = int(binary_values.sum()) if successes is None else successes
    trials_total = n_trials if trials_total is None else trials_total
    point = successes / trials_total if trials_total else float("nan")
    wilson = wilson_interval(successes, trials_total)
    boot = bootstrap_mean_ci(binary_values, rng, n_resamples)
    return {
        "kind": "proportion",
        "n": n_trials,
        "successes": successes,
        "trials_total": trials_total,
        "point_estimate": point,
        "mean": stats["mean"], "median": stats["median"], "sd": stats["sd"], "se": stats["se"],
        "ci_low": wilson["low"], "ci_high": wilson["high"],
        **offsets(point, wilson["low"], wilson["high"]),
        "wilson_low": wilson["low"], "wilson_high": wilson["high"],
        "bootstrap_low": boot["low"], "bootstrap_high": boot["high"],
        "degenerate": bool(np.isclose(binary_values.min(), binary_values.max())) if n_trials else True,
    }


def cochran_q(matrix: np.ndarray) -> dict[str, Any]:
    trials, arms = matrix.shape
    column_sums, row_sums = matrix.sum(axis=0), matrix.sum(axis=1)
    denominator = arms * row_sums.sum() - float((row_sums**2).sum())
    if denominator <= 0:
        return {"paired_trials": int(trials), "arms": int(arms), "statistic": 0.0,
                "degrees_of_freedom": int(arms - 1), "p_value": 1.0, "saturated": True}
    statistic = (arms - 1) * (arms * float((column_sums**2).sum()) - float(column_sums.sum() ** 2)) / denominator
    return {"paired_trials": int(trials), "arms": int(arms), "statistic": float(statistic),
            "degrees_of_freedom": int(arms - 1), "p_value": float(chi2.sf(statistic, arms - 1)),
            "saturated": bool(np.isclose(statistic, 0.0))}


def child_rng(counter: list[int]) -> np.random.Generator:
    generator = np.random.default_rng([BOOTSTRAP_SEED, counter[0]])
    counter[0] += 1
    return generator


# --------------------------------------------------------------------------- assembly
def build_product(product: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = PRODUCTS[product]
    experiment_id = config["experiment_id"]
    payloads = load_payloads(experiment_id)
    coverage = load_coverage_series(config["bipartite_trials"])
    outcomes = load_trial_outcomes(payloads)
    blocks_by_key = load_blocks(experiment_id)
    published_richness = {
        stage: {str(r["config_id"]): int(r["observed_clusters"]) for r in payloads[stage].get("richness", [])}
        for stage in STAGES
    }
    counter = [0]
    arm_records: dict[str, dict[str, Any]] = {arm: {} for arm in CONFIRMATORY_ARMS}
    partition_checks: dict[str, Any] = {}
    for arm in CONFIRMATORY_ARMS:
        for stage in STAGES:
            reference_count = REFERENCE_COUNT[stage]
            cut_height = 1.0 - (config["scenario_threshold"] if stage == "scenario" else config["requirement_threshold"])
            stage_key = "scenario" if stage == "scenario" else stage.split("-")[-1]
            prefix = "scenario" if stage == "scenario" else stage_key
            family_blocks = blocks_by_key[(stage, arm)]
            blocks = [block for _, block in family_blocks]
            trials = sorted({t for block in blocks for t in block.trials.tolist()})
            partition_checks[f"{arm}:{stage}"] = partition_check(config, stage, arm, family_blocks, cut_height)

            per_trial_name = "scenario_cluster_count" if stage == "scenario" else f"requirement_cluster_count_{stage_key}"
            arm_records[arm][per_trial_name] = count_mean_metric(
                within_trial_counts(blocks, trials, cut_height), reference_count, child_rng(counter), N_RESAMPLES)

            pooled_name = "scenario_cluster_richness_pooled" if stage == "scenario" else f"requirement_cluster_richness_pooled_{stage_key}"
            arm_records[arm][pooled_name] = pooled_richness_metric(
                blocks, trials, cut_height, published_richness[stage].get(arm), child_rng(counter), N_RESAMPLES)

            series = coverage.get((stage, arm), {})
            if series:
                support, generated = series["support_count"], series["generated_node_count"]
                match = proportion_metric(series["support_fraction"], child_rng(counter), N_RESAMPLES,
                                          successes=int(support.sum()), trials_total=int(generated.sum()))
                match["n_trials"] = int(support.size)
                arm_records[arm][f"entity_match_rate_{prefix}"] = match
                arm_records[arm][f"distinct_reference_occupancy_{prefix}"] = count_mean_metric(
                    series["occupancy_count"], reference_count, child_rng(counter), N_RESAMPLES)
                strict = count_mean_metric(series["strict_one_to_one_count"], reference_count, child_rng(counter), N_RESAMPLES)
                strict["historical_max_similarity_hungarian_mean"] = float(series["historical_hungarian_count"].mean())
                arm_records[arm][f"hungarian_one_to_one_coverage_{prefix}"] = strict
                arm_records[arm][f"graph_reference_reach_{prefix}"] = count_mean_metric(
                    series["graph_reach_count"], reference_count, child_rng(counter), N_RESAMPLES)

            outcome_series = outcomes.get((stage, arm), {})
            if outcome_series:
                for field, name in (("novel", "novelty_rate"), ("exact_coverage", "exact_coverage_rate"), ("duplicate", "duplicate_rate")):
                    arm_records[arm][f"{name}_{prefix}"] = proportion_metric(outcome_series[field], child_rng(counter), N_RESAMPLES)
            print(f"  [{product}] {arm:18s} {stage:24s} done (rng streams used: {counter[0]})", flush=True)

    cochran: dict[str, Any] = {}
    for stage in STAGES:
        lookup = {
            (str(r["perturbation_id"]), str(r["config_id"])): r
            for r in payloads[stage].get("trial_outcomes", []) if str(r["config_id"]) in CONFIRMATORY_ARMS
        }
        perturbations = sorted({p for p, _ in lookup})
        for field in ("novel", "duplicate", "omission", "exact_coverage"):
            rows = [[int(bool(lookup[(p, arm)][field])) for arm in CONFIRMATORY_ARMS]
                    for p in perturbations if all((p, arm) in lookup for arm in CONFIRMATORY_ARMS)]
            matrix = np.asarray(rows, dtype=np.float64)
            if matrix.size:
                cochran[f"{stage}:{field}"] = cochran_q(matrix)
    return {"arms": arm_records, "cochran_q": cochran, "published_richness": published_richness}, partition_checks


def partition_check(config: dict[str, Any], stage: str, arm: str,
                    family_blocks: list[tuple[str, ClusterBlock]], cut_height: float) -> dict[str, Any]:
    """Compare HAC at the frozen threshold with the shipped threshold cluster labels."""
    path = (DATA / config["experiment_id"] / "clusters"
            / f"{stage}_confirmatory_threshold_{config['threshold_labels'][stage]}_assignments.jsonl")
    stored: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if str(row["config_id"]) == arm:
                    stored[str(row["entity_id"])] = str(row["cluster_id"])
    identical, blocks_total, regen_clusters, stored_clusters = 0, 0, 0, 0
    for family, block in family_blocks:
        labels = block.labels(cut_height)
        ids = block.entity_ids.tolist()
        regen = defaultdict(set)
        ref = defaultdict(set)
        for entity_id, label in zip(ids, labels.tolist()):
            regen[label].add(entity_id)
            ref[stored.get(entity_id, f"__missing__{entity_id}")].add(entity_id)
        blocks_total += 1
        regen_clusters += len(regen)
        stored_clusters += len(ref)
        identical += int(sorted(map(sorted, regen.values())) == sorted(map(sorted, ref.values())))
    return {"blocks": blocks_total, "blocks_identical_partition": identical,
            "regenerated_clusters": regen_clusters, "stored_label_clusters": stored_clusters}


def main() -> None:
    report: dict[str, Any] = {"bootstrap_seed": BOOTSTRAP_SEED, "n_resamples": N_RESAMPLES, "products": {}, "hac_partition_checks": {}}
    all_ok = True
    for product in PRODUCTS:
        print(f"[{product}] computing (10,000 resamples; pooled richness re-runs HAC per resample) ...", flush=True)
        payload, checks = build_product(product)
        report["products"][product] = payload
        report["hac_partition_checks"][product] = checks
        same = sum(c["blocks_identical_partition"] for c in checks.values())
        total = sum(c["blocks"] for c in checks.values())
        pooled = [record for metrics in payload["arms"].values() for name, record in metrics.items() if "richness_pooled" in name]
        pooled_ok = sum(bool(r["recompute_matches_published"]) for r in pooled)
        all_ok = all_ok and same == total and pooled_ok == len(pooled)
        print(f"[{product}] HAC partitions identical to shipped labels: {same}/{total} blocks; "
              f"pooled cluster counts = published observed_clusters: {pooled_ok}/{len(pooled)}")
    OUTPUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nBuilt-in checks: {'PASS' if all_ok else 'FAIL'}\nwrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
