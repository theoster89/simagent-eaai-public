"""Confidence intervals for the repeatability variability / coverage metrics.

Part B of the semantic-repeatability paper artifacts. For each product
(juicer, gripper) and each confirmatory model arm this script assembles the
per-trial metric series and reports, for every metric:

    n, mean, median, SD, SE and a 95% confidence interval.

CI method by metric kind:
  * counts / means  -> bootstrap percentile CI (10,000 resamples, FIXED seed),
    with asymmetric error-bar offsets;
  * proportions     -> Wilson score interval AND a trial-level bootstrap CI.

Emergent cluster counts (scenario / requirement richness) are recomputed per
arm from the frozen embeddings and bracketed by a *trial-level* nonparametric
bootstrap: the 50 trials are resampled with replacement, that arm's entities
are re-pooled (requirements within each frozen scenario family), average-
linkage HAC is re-run at the frozen threshold, and the clusters are counted.

Degenerate statistics (zero variance, boundary proportions, saturated
cross-arm Cochran's Q with Q=0 / p=1.0) are identified explicitly and excluded
from bootstrap CIs (Wilson is still reported for boundary proportions).

Read-only against all study inputs. Static paths only; no eval/exec, no dynamic
imports, no network. Outputs are new files under
data/repeatability/confidence_intervals/ and
paper/CONFIDENCE_INTERVALS_METHODS.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "juicer_repeatability"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from common import EMBEDDING_MODEL, experiment_paths, read_jsonl  # noqa: E402

# --- Fixed study configuration -----------------------------------------------
BOOTSTRAP_SEED = 20260925
N_RESAMPLES_DEFAULT = 10_000
Z_95 = 1.959963984540054  # standard normal 97.5th percentile

CONFIRMATORY_ARMS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
STAGES = ("scenario", "requirements-end-to-end", "requirements-isolated")
REFERENCE_COUNT = {"scenario": 4, "requirements-end-to-end": 16, "requirements-isolated": 16}
ENTITY_TYPE = {
    "scenario": "scenario",
    "requirements-end-to-end": "requirements-end-to-end",
    "requirements-isolated": "requirements-isolated",
}

PRODUCTS: dict[str, dict[str, Any]] = {
    "juicer": {
        "experiment_id": "juicer_repeatability_v2",
        "scenario_threshold": 0.877206135,
        "requirement_threshold": 0.874759345,
        "bipartite_trials": REPO_ROOT
        / "data/repeatability/singlecall_assessment/reports/bipartite_coverage_trials.csv",
    },
    "gripper": {
        "experiment_id": "gripper_repeatability_v3",
        "scenario_threshold": 0.85015178,
        "requirement_threshold": 0.87878219,
        "bipartite_trials": REPO_ROOT
        / "data/repeatability/gripper_repeatability_v3/reports/bipartite_coverage_trials.csv",
    },
}

OUTPUT_DIR = REPO_ROOT / "Output Files" / "Repeatability" / "confidence_intervals"
JSON_PATH = OUTPUT_DIR / "repeatability_confidence_intervals.json"
CSV_PATH = OUTPUT_DIR / "repeatability_confidence_intervals.csv"
METHODS_MD = REPO_ROOT / "paper" / "CONFIDENCE_INTERVALS_METHODS.md"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def open_readonly(database: Path) -> sqlite3.Connection:
    return sqlite3.connect(
        f"file:{database.as_posix()}?mode=ro&immutable=1", uri=True
    )


def statistics_json_path(paths: Any, stage: str) -> Path:
    return paths.reports / f"{stage}_confirmatory_statistics.json"


# --- Statistic helpers --------------------------------------------------------
def describe(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    mean = float(values.mean()) if n else float("nan")
    median = float(np.median(values)) if n else float("nan")
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    se = float(sd / math.sqrt(n)) if n > 0 else float("nan")
    return {"n": n, "mean": mean, "median": median, "sd": sd, "se": se}


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, n_resamples: int
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    m = values.size
    if m == 0:
        return {"low": None, "high": None, "boot_mean": None, "boot_sd": None}
    indices = rng.integers(0, m, size=(n_resamples, m))
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "low": float(low),
        "high": float(high),
        "boot_mean": float(means.mean()),
        "boot_sd": float(means.std(ddof=1)),
    }


def wilson_interval(successes: int, trials: int) -> dict[str, float | None]:
    if trials <= 0:
        return {"low": None, "high": None}
    p_hat = successes / trials
    denom = 1.0 + Z_95 * Z_95 / trials
    center = (p_hat + Z_95 * Z_95 / (2 * trials)) / denom
    half = (
        Z_95
        * math.sqrt(p_hat * (1 - p_hat) / trials + Z_95 * Z_95 / (4 * trials * trials))
    ) / denom
    return {"low": float(max(0.0, center - half)), "high": float(min(1.0, center + half))}


def offsets(point: float, low: float | None, high: float | None) -> dict[str, float | None]:
    if low is None or high is None:
        return {"err_low": None, "err_high": None}
    return {
        "err_low": float(max(0.0, point - low)),
        "err_high": float(max(0.0, high - point)),
    }


# --- Cluster-count model (per-arm pooled richness, trial-level bootstrap) -----
def _cluster_count(distance: np.ndarray, cut_height: float) -> int:
    n = distance.shape[0]
    if n <= 1:
        return int(n)
    condensed = squareform(distance, checks=False)
    linkage_matrix = linkage(condensed, method="average")
    labels = fcluster(linkage_matrix, t=cut_height, criterion="distance")
    return int(len(set(labels.tolist())))


class ClusterBlock:
    """One hierarchy-preserving block (all scenarios, or one requirement family)."""

    def __init__(self, vectors: np.ndarray, trials: list[str]) -> None:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        unit = vectors / norms
        similarity = np.clip(unit @ unit.T, -1.0, 1.0)
        distance = np.clip(1.0 - similarity, 0.0, 2.0)
        np.fill_diagonal(distance, 0.0)
        self.distance = distance
        self.trials = np.asarray(trials)
        self.trial_to_positions = {
            trial: np.where(self.trials == trial)[0]
            for trial in set(trials)
        }

    def count_full(self, cut_height: float) -> int:
        return _cluster_count(self.distance, cut_height)

    def count_resample(self, sampled_trials: np.ndarray, cut_height: float) -> int:
        gathered = [
            self.trial_to_positions[trial]
            for trial in sampled_trials
            if trial in self.trial_to_positions
        ]
        if not gathered:
            return 0
        positions = np.concatenate(gathered)
        submatrix = self.distance[np.ix_(positions, positions)]
        return _cluster_count(submatrix, cut_height)

    def count_within_trial(self, trial: str, cut_height: float) -> int:
        positions = self.trial_to_positions.get(trial)
        if positions is None or positions.size == 0:
            return 0
        submatrix = self.distance[np.ix_(positions, positions)]
        return _cluster_count(submatrix, cut_height)


def within_trial_counts(
    blocks: list[ClusterBlock], trials: list[str], cut_height: float
) -> np.ndarray:
    """Per-trial emergent cluster count (summed over requirement families)."""
    values = []
    for trial in trials:
        values.append(
            sum(block.count_within_trial(trial, cut_height) for block in blocks)
        )
    return np.asarray(values, dtype=np.float64)


def load_cluster_blocks(
    connection: sqlite3.Connection,
    paths: Any,
    stage: str,
    arm: str,
) -> tuple[list[ClusterBlock], list[str]]:
    """Build the per-arm cluster block(s) and the arm's trial id list."""
    if stage == "scenario":
        assignments = read_jsonl(
            paths.clusters / "scenario_assignments_confirmatory.jsonl"
        )
        rows = [
            {
                "entity_id": str(row["scenario_entity_id"]),
                "trial": str(row["perturbation_id"]),
                "family": None,
            }
            for row in assignments
            if str(row["config_id"]) == arm
        ]
    else:
        assignments = read_jsonl(
            paths.clusters
            / f"requirement_assignments_{stage}_confirmatory.jsonl"
        )
        rows = [
            {
                "entity_id": str(row["requirement_entity_id"]),
                "trial": str(row["perturbation_id"]),
                "family": str(row["scenario_medoid_id"]),
            }
            for row in assignments
            if str(row["config_id"]) == arm
        ]
    entity_ids = [row["entity_id"] for row in rows]
    vectors = _fetch_vectors(connection, ENTITY_TYPE[stage], entity_ids)
    trials = sorted({row["trial"] for row in rows})

    if stage == "scenario":
        matrix = np.asarray([vectors[row["entity_id"]] for row in rows])
        block_trials = [row["trial"] for row in rows]
        return [ClusterBlock(matrix, block_trials)], trials

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    blocks = []
    for family in sorted(by_family):
        family_rows = by_family[family]
        matrix = np.asarray([vectors[row["entity_id"]] for row in family_rows])
        blocks.append(ClusterBlock(matrix, [row["trial"] for row in family_rows]))
    return blocks, trials


def _fetch_vectors(
    connection: sqlite3.Connection, entity_type: str, entity_ids: list[str]
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    unique_ids = sorted(set(entity_ids))
    for offset in range(0, len(unique_ids), 400):
        chunk = unique_ids[offset : offset + 400]
        placeholders = ",".join("?" for _ in chunk)
        for entity_id, model, vector_json in connection.execute(
            f"""
            SELECT entity_id, model, vector_json FROM embeddings
            WHERE entity_type = ? AND entity_id IN ({placeholders})
            """,
            (entity_type, *chunk),
        ):
            if model != EMBEDDING_MODEL:
                raise ValueError(f"{entity_id}: unexpected model {model!r}")
            result[str(entity_id)] = np.asarray(
                json.loads(vector_json), dtype=np.float64
            )
    missing = [item for item in unique_ids if item not in result]
    if missing:
        raise ValueError(f"{entity_type}: missing {len(missing)} vectors")
    return result


def pooled_richness_metric(
    blocks: list[ClusterBlock],
    trials: list[str],
    cut_height: float,
    published: int | None,
    rng: np.random.Generator,
    n_resamples: int,
) -> dict[str, Any]:
    """Pooled per-arm emergent richness (headline count in fig01A / fig02).

    A trial-level resample bootstrap of a *richness* statistic is downward
    biased (resampling 50 trials with replacement retains only ~63% distinct
    trials, dropping trial-specific singleton concepts), so the reported
    percentile interval is a trial-composition *stability range*, NOT a
    symmetric 95% CI, and this metric is listed among the stats without a valid
    symmetric CI.
    """
    recomputed = sum(block.count_full(cut_height) for block in blocks)
    trial_array = np.asarray(trials)
    number_of_trials = trial_array.size
    counts = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sampled = trial_array[rng.integers(0, number_of_trials, size=number_of_trials)]
        counts[index] = sum(block.count_resample(sampled, cut_height) for block in blocks)
    low, high = np.percentile(counts, [2.5, 97.5])
    point = int(published) if published is not None else int(recomputed)
    boot_mean = float(counts.mean())
    record = {
        "kind": "pooled_count_descriptive",
        "statistic": "pooled emergent cluster richness (per arm; all trials)",
        "resample_unit": "trial",
        "n": int(number_of_trials),
        "point_estimate": point,
        "recomputed_scipy": int(recomputed),
        "recompute_matches_published": (
            None if published is None else bool(recomputed == published)
        ),
        "mean": boot_mean,
        "median": float(np.median(counts)),
        "sd": float(counts.std(ddof=1)),
        "se": float(counts.std(ddof=1)),
        "ci_method": "trial_resampling_stability_range (NOT a symmetric 95% CI)",
        "ci_low": float(low),
        "ci_high": float(high),
        "err_low": None,
        "err_high": None,
        "wilson_low": None,
        "wilson_high": None,
        "resample_downward_bias": float(point - boot_mean),
        "valid_symmetric_ci": False,
        "degenerate": True,
        "degenerate_reason": (
            "richness resample bootstrap is downward-biased; the percentile "
            "interval is a trial-composition stability range, not a symmetric "
            "95% CI (use the per-trial cluster-count metric for a valid CI)"
        ),
        "notes": (
            "Point estimate is the study's published observed cluster count "
            "(headline count plotted in fig01A / fig02). recomputed_scipy "
            "validates the point against an independent scipy re-clustering."
        ),
    }
    return record


# --- Per-trial coverage series (read from frozen bipartite trial CSVs) --------
def load_coverage_series(product: str) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    path = PRODUCTS[product]["bipartite_trials"]
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["compatibility_mode"] != "constrained":
                continue
            arm = row["arm"]
            if arm not in CONFIRMATORY_ARMS:
                continue
            key = (row["stage"], arm)
            store = grouped[key]
            store["generated_node_count"].append(float(row["generated_node_count"]))
            store["support_count"].append(float(row["generated_node_support_count"]))
            store["support_fraction"].append(
                float(row["generated_node_support_fraction"])
            )
            store["graph_reach_count"].append(
                float(row["reference_node_coverage_count"])
            )
            store["occupancy_count"].append(
                float(row["nearest_reference_occupancy_count"])
            )
            store["strict_one_to_one_count"].append(
                float(row["threshold_maximum_cardinality_count"])
            )
            store["historical_hungarian_count"].append(
                float(row["maximum_similarity_hungarian_count"])
            )
    return {
        key: {name: np.asarray(values) for name, values in store.items()}
        for key, store in grouped.items()
    }


def load_trial_outcomes(paths: Any) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    result: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for stage in STAGES:
        path = statistics_json_path(paths, stage)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("trial_outcomes", []):
            arm = str(row["config_id"])
            if arm not in CONFIRMATORY_ARMS:
                continue
            store = result[(stage, arm)]
            for field in ("novel", "duplicate", "omission", "exact_coverage"):
                store[field].append(int(bool(row[field])))
    return {
        key: {name: np.asarray(values, dtype=np.float64) for name, values in store.items()}
        for key, store in result.items()
    }


# --- Metric builders ----------------------------------------------------------
def count_mean_metric(
    values: np.ndarray,
    reference_count: int,
    rng: np.random.Generator,
    n_resamples: int,
    statistic_label: str,
) -> dict[str, Any]:
    stats = describe(values)
    boot = bootstrap_mean_ci(values, rng, n_resamples)
    degenerate = bool(np.isclose(values.min(), values.max())) if values.size else True
    fraction_values = values / reference_count
    fraction_stats = describe(fraction_values)
    fraction_boot = bootstrap_mean_ci(fraction_values, rng, n_resamples)
    record = {
        "kind": "count_mean",
        "statistic": statistic_label,
        "resample_unit": "trial",
        "reference_count": reference_count,
        **stats,
        "ci_method": "bootstrap_percentile",
        "ci_low": boot["low"],
        "ci_high": boot["high"],
        **offsets(stats["mean"], boot["low"], boot["high"]),
        "bootstrap_sd": boot["boot_sd"],
        "wilson_low": None,
        "wilson_high": None,
        "fraction": {
            "mean": fraction_stats["mean"],
            "median": fraction_stats["median"],
            "sd": fraction_stats["sd"],
            "se": fraction_stats["se"],
            "ci_low": fraction_boot["low"],
            "ci_high": fraction_boot["high"],
            **offsets(
                fraction_stats["mean"], fraction_boot["low"], fraction_boot["high"]
            ),
        },
        "degenerate": degenerate,
        "degenerate_reason": (
            "constant across trials (zero variance); bootstrap CI is a point"
            if degenerate
            else None
        ),
        "notes": (
            f"Per-trial count out of {reference_count}; fraction = count/"
            f"{reference_count}."
        ),
    }
    return record


def proportion_metric(
    binary_values: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int,
    statistic_label: str,
    successes: int | None = None,
    trials_total: int | None = None,
) -> dict[str, Any]:
    stats = describe(binary_values)
    n_trials = binary_values.size
    successes = int(binary_values.sum()) if successes is None else successes
    trials_total = n_trials if trials_total is None else trials_total
    point = successes / trials_total if trials_total else float("nan")
    wilson = wilson_interval(successes, trials_total)
    boot = bootstrap_mean_ci(binary_values, rng, n_resamples)
    boot_degenerate = bool(np.isclose(binary_values.min(), binary_values.max())) if n_trials else True
    at_boundary = point in (0.0, 1.0)
    record = {
        "kind": "proportion",
        "statistic": statistic_label,
        "resample_unit": "trial",
        "n": n_trials,
        "successes": successes,
        "trials_total": trials_total,
        "point_estimate": point,
        "mean": stats["mean"],
        "median": stats["median"],
        "sd": stats["sd"],
        "se": stats["se"],
        "ci_method": "wilson_primary_plus_bootstrap",
        "ci_low": wilson["low"],
        "ci_high": wilson["high"],
        **offsets(point, wilson["low"], wilson["high"]),
        "wilson_low": wilson["low"],
        "wilson_high": wilson["high"],
        "bootstrap_low": boot["low"],
        "bootstrap_high": boot["high"],
        "degenerate": bool(boot_degenerate),
        "degenerate_reason": (
            (
                f"boundary proportion p={point:.3f}; bootstrap CI degenerate at "
                f"[{point:.3f},{point:.3f}] (Wilson interval is still informative)"
            )
            if boot_degenerate
            else None
        ),
        "notes": (
            "Proportion CI: Wilson score interval is primary; trial-level "
            "bootstrap is provided for comparison and collapses at boundaries."
        ),
    }
    return record


# --- Cross-arm Cochran's Q (degeneracy audit) --------------------------------
def cochran_q(matrix: np.ndarray) -> dict[str, Any]:
    """Cochran's Q across arms (columns) over paired trials (rows)."""
    trials, arms = matrix.shape
    column_sums = matrix.sum(axis=0)
    row_sums = matrix.sum(axis=1)
    denominator = arms * row_sums.sum() - float((row_sums**2).sum())
    if denominator <= 0:
        return {
            "paired_trials": int(trials),
            "arms": int(arms),
            "statistic": 0.0,
            "degrees_of_freedom": int(arms - 1),
            "p_value": 1.0,
            "saturated": True,
            "reason": "all trials identical across arms (floor/ceiling); Q undefined -> 0, p=1.0",
        }
    statistic = (
        (arms - 1)
        * (arms * float((column_sums**2).sum()) - float(column_sums.sum() ** 2))
        / denominator
    )
    from scipy.stats import chi2

    p_value = float(chi2.sf(statistic, arms - 1))
    saturated = bool(np.isclose(statistic, 0.0))
    return {
        "paired_trials": int(trials),
        "arms": int(arms),
        "statistic": float(statistic),
        "degrees_of_freedom": int(arms - 1),
        "p_value": p_value,
        "saturated": saturated,
        "reason": (
            "Q=0, p=1.0 (identical outcome pattern across arms; no separable variation)"
            if saturated
            else None
        ),
    }


# --- Orchestration ------------------------------------------------------------
def child_rng(counter: list[int]) -> np.random.Generator:
    """Deterministic independent RNG per metric (fixed master seed)."""
    generator = np.random.default_rng([BOOTSTRAP_SEED, counter[0]])
    counter[0] += 1
    return generator


def _flag_category(record: dict[str, Any]) -> str | None:
    if not record.get("degenerate"):
        return None
    kind = record.get("kind")
    if kind == "pooled_count_descriptive":
        return "downward_biased_stability_range_no_symmetric_ci"
    if kind == "proportion":
        return "boundary_proportion_bootstrap_degenerate_wilson_reported"
    return "zero_variance_no_informative_ci"


def build_product(product: str, n_resamples: int) -> dict[str, Any]:
    config = PRODUCTS[product]
    paths = experiment_paths(str(config["experiment_id"]))
    coverage = load_coverage_series(product)
    outcomes = load_trial_outcomes(paths)

    published_richness: dict[str, dict[str, int]] = {}
    for stage in STAGES:
        payload = json.loads(
            statistics_json_path(paths, stage).read_text(encoding="utf-8")
        )
        published_richness[stage] = {
            str(row["config_id"]): int(row["observed_clusters"])
            for row in payload.get("richness", [])
        }

    counter = [0]
    connection = open_readonly(paths.database)
    arm_records: dict[str, dict[str, Any]] = {arm: {} for arm in CONFIRMATORY_ARMS}
    flags: list[dict[str, str]] = []

    def register(arm: str, key: str, record: dict[str, Any]) -> None:
        arm_records[arm][key] = record
        category = _flag_category(record)
        if category is not None:
            flags.append(
                {
                    "metric": f"{product}:{arm}:{key}",
                    "category": category,
                    "reason": record.get("degenerate_reason") or "",
                }
            )

    try:
        for arm in CONFIRMATORY_ARMS:
            for stage in STAGES:
                reference_count = REFERENCE_COUNT[stage]
                cut_height = 1.0 - (
                    config["scenario_threshold"]
                    if stage == "scenario"
                    else config["requirement_threshold"]
                )
                stage_key = "scenario" if stage == "scenario" else stage.split("-")[-1]
                prefix = "scenario" if stage == "scenario" else stage_key

                blocks, trials = load_cluster_blocks(connection, paths, stage, arm)

                # (a) per-trial within-trial cluster count -> VALID bootstrap CI
                per_trial_values = within_trial_counts(blocks, trials, cut_height)
                per_trial_name = (
                    "scenario_cluster_count"
                    if stage == "scenario"
                    else f"requirement_cluster_count_{stage_key}"
                )
                per_trial_record = count_mean_metric(
                    per_trial_values,
                    reference_count,
                    child_rng(counter),
                    n_resamples,
                    f"within-trial emergent cluster count ({stage})",
                )
                per_trial_record["stage"] = stage
                register(arm, per_trial_name, per_trial_record)

                # (b) pooled per-arm richness -> descriptive stability range only
                pooled_name = (
                    "scenario_cluster_richness_pooled"
                    if stage == "scenario"
                    else f"requirement_cluster_richness_pooled_{stage_key}"
                )
                pooled_record = pooled_richness_metric(
                    blocks,
                    trials,
                    cut_height,
                    published_richness[stage].get(arm),
                    child_rng(counter),
                    n_resamples,
                )
                pooled_record["stage"] = stage
                register(arm, pooled_name, pooled_record)

                # --- coverage series metrics ---
                series = coverage.get((stage, arm), {})
                if series:
                    support = series["support_count"]
                    generated = series["generated_node_count"]
                    match_record = proportion_metric(
                        series["support_fraction"],
                        child_rng(counter),
                        n_resamples,
                        f"entity match rate ({stage}); matched entities / total",
                        successes=int(support.sum()),
                        trials_total=int(generated.sum()),
                    )
                    match_record["stage"] = stage
                    match_record["n_trials"] = int(support.size)
                    register(arm, f"entity_match_rate_{prefix}", match_record)

                    occupancy_record = count_mean_metric(
                        series["occupancy_count"],
                        reference_count,
                        child_rng(counter),
                        n_resamples,
                        f"distinct-reference occupancy count ({stage})",
                    )
                    occupancy_record["stage"] = stage
                    register(
                        arm, f"distinct_reference_occupancy_{prefix}", occupancy_record
                    )

                    strict_record = count_mean_metric(
                        series["strict_one_to_one_count"],
                        reference_count,
                        child_rng(counter),
                        n_resamples,
                        f"Hungarian one-to-one coverage (threshold maximum-"
                        f"cardinality) count ({stage})",
                    )
                    strict_record["stage"] = stage
                    strict_record["historical_max_similarity_hungarian_mean"] = float(
                        series["historical_hungarian_count"].mean()
                    )
                    register(
                        arm, f"hungarian_one_to_one_coverage_{prefix}", strict_record
                    )

                    reach_record = count_mean_metric(
                        series["graph_reach_count"],
                        reference_count,
                        child_rng(counter),
                        n_resamples,
                        f"threshold-graph reference reach count ({stage})",
                    )
                    reach_record["stage"] = stage
                    register(arm, f"graph_reference_reach_{prefix}", reach_record)

                # --- trial-level proportions (novelty / exact coverage / dup) ---
                outcome_series = outcomes.get((stage, arm), {})
                if outcome_series:
                    for field, name in (
                        ("novel", "novelty_rate"),
                        ("exact_coverage", "exact_coverage_rate"),
                        ("duplicate", "duplicate_rate"),
                    ):
                        record = proportion_metric(
                            outcome_series[field],
                            child_rng(counter),
                            n_resamples,
                            f"{name.replace('_', ' ')} ({stage}); trials with the "
                            f"outcome / trials",
                        )
                        record["stage"] = stage
                        register(arm, f"{name}_{prefix}", record)

        # --- cross-arm Cochran's Q degeneracy audit ---
        cochran: dict[str, Any] = {}
        for stage in STAGES:
            perturbations = sorted(
                {
                    p
                    for arm in CONFIRMATORY_ARMS
                    for p in _perturbations(paths, stage, arm)
                }
            )
            for field in ("novel", "duplicate", "omission", "exact_coverage"):
                matrix = _outcome_matrix(paths, stage, field, perturbations)
                if matrix.size == 0:
                    continue
                result = cochran_q(matrix)
                cochran[f"{stage}:{field}"] = result
                if result["saturated"]:
                    flags.append(
                        {
                            "metric": f"{product}:cochran_q:{stage}:{field}",
                            "category": "saturated_cochran_q_no_ci",
                            "reason": result["reason"] or "",
                        }
                    )
    finally:
        connection.close()

    return {
        "arms": arm_records,
        "cochran_q": cochran,
        "stats_without_valid_symmetric_ci": flags,
        "published_richness": published_richness,
    }


def _perturbations(paths: Any, stage: str, arm: str) -> set[str]:
    payload = json.loads(statistics_json_path(paths, stage).read_text(encoding="utf-8"))
    return {
        str(row["perturbation_id"])
        for row in payload.get("trial_outcomes", [])
        if str(row["config_id"]) == arm
    }


def _outcome_matrix(
    paths: Any, stage: str, field: str, perturbations: list[str]
) -> np.ndarray:
    payload = json.loads(statistics_json_path(paths, stage).read_text(encoding="utf-8"))
    lookup: dict[tuple[str, str], int] = {}
    for row in payload.get("trial_outcomes", []):
        arm = str(row["config_id"])
        if arm in CONFIRMATORY_ARMS:
            lookup[(str(row["perturbation_id"]), arm)] = int(bool(row[field]))
    rows = []
    for perturbation in perturbations:
        if all((perturbation, arm) in lookup for arm in CONFIRMATORY_ARMS):
            rows.append([lookup[(perturbation, arm)] for arm in CONFIRMATORY_ARMS])
    return np.asarray(rows, dtype=np.float64)


# --- Serialisation ------------------------------------------------------------
CSV_FIELDS = [
    "product",
    "arm",
    "stage",
    "metric",
    "kind",
    "n",
    "point_estimate",
    "mean",
    "median",
    "sd",
    "se",
    "ci_method",
    "ci_low",
    "ci_high",
    "err_low",
    "err_high",
    "wilson_low",
    "wilson_high",
    "degenerate",
    "degenerate_reason",
]


def flatten_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for product, product_payload in payload["products"].items():
        for arm, metrics in product_payload["arms"].items():
            for metric_name, record in metrics.items():
                point = record.get("point_estimate", record.get("mean"))
                rows.append(
                    {
                        "product": product,
                        "arm": arm,
                        "stage": record.get("stage", ""),
                        "metric": metric_name,
                        "kind": record.get("kind", ""),
                        "n": record.get("n", ""),
                        "point_estimate": point,
                        "mean": record.get("mean"),
                        "median": record.get("median"),
                        "sd": record.get("sd"),
                        "se": record.get("se"),
                        "ci_method": record.get("ci_method"),
                        "ci_low": record.get("ci_low"),
                        "ci_high": record.get("ci_high"),
                        "err_low": record.get("err_low"),
                        "err_high": record.get("err_high"),
                        "wilson_low": record.get("wilson_low"),
                        "wilson_high": record.get("wilson_high"),
                        "degenerate": record.get("degenerate"),
                        "degenerate_reason": record.get("degenerate_reason") or "",
                    }
                )
    return rows


def write_outputs(payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rows = flatten_rows(payload)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# --- Methods / results / error-bar spec markdown ------------------------------
ARM_LABEL = {
    "gpt-4o_t0": "GPT-4o",
    "gpt-5.5_xhigh": "GPT-5.5",
    "gpt-5.6-sol_xhigh": "GPT-5.6 Sol",
}


def _record(payload: dict[str, Any], product: str, arm: str, metric: str) -> dict[str, Any]:
    return payload["products"][product]["arms"][arm].get(metric, {})


def _pct_ci(record: dict[str, Any]) -> str:
    point = record.get("point_estimate")
    low = record.get("wilson_low")
    high = record.get("wilson_high")
    if point is None or low is None:
        return "n/a"
    return f"{100 * point:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def _count_ci(record: dict[str, Any]) -> str:
    mean = record.get("mean")
    low = record.get("ci_low")
    high = record.get("ci_high")
    if mean is None or low is None:
        return "n/a"
    return f"{mean:.2f} [{low:.2f}, {high:.2f}]"


def _pooled(record: dict[str, Any]) -> str:
    point = record.get("point_estimate")
    low = record.get("ci_low")
    high = record.get("ci_high")
    if point is None:
        return "n/a"
    return f"{point} (range [{low:.0f}, {high:.0f}])"


def write_methods_md(payload: dict[str, Any]) -> None:
    products = list(payload["products"])
    seed = payload["bootstrap_seed"]
    n_resamples = payload["n_resamples"]
    lines: list[str] = []
    lines.append("# Confidence intervals for repeatability variability & coverage metrics")
    lines.append("")
    lines.append(
        "Companion statistics for the semantic-repeatability figures. All values "
        "are recomputed read-only from the frozen study artifacts using the "
        f"locked `{payload['embedding_model']}` embeddings and each product's "
        "calibrated thresholds."
    )
    lines.append("")
    lines.append(
        f"- **Bootstrap seed:** `{seed}` (fixed). **Resamples:** {n_resamples:,}. "
        f"**Confidence level:** 95%."
    )
    lines.append(
        f"- **Seed scheme:** {payload['seed_scheme']}."
    )
    lines.append(
        "- **Machine-readable outputs:** "
        "`data/repeatability/confidence_intervals/"
        "repeatability_confidence_intervals.json` and `...csv`."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(
        "For every product x arm the per-trial metric series (n = 50 trials/arm "
        "for both juicer and gripper) is assembled and, per metric, we report "
        "**n, mean, median, SD, SE and a 95% CI**:"
    )
    lines.append("")
    lines.append(
        "- **Counts / means** (within-trial cluster count; distinct-reference "
        "occupancy; Hungarian one-to-one coverage; threshold-graph reach): "
        f"nonparametric **bootstrap percentile CI** ({n_resamples:,} resamples of "
        "the 50 per-trial values, fixed seed), reported with **asymmetric "
        "error-bar offsets** `err_low = mean - ci_low`, `err_high = ci_high - "
        "mean`. Fraction (`/reference`) versions are bootstrapped identically "
        "(`fraction.ci_low/high`)."
    )
    lines.append(
        "- **Proportions** (entity match rate; trial novelty rate; exact-coverage "
        "rate): **Wilson score interval** (primary; reported as `wilson_low/high` "
        "and used for the asymmetric `err_low/err_high`) **and** a trial-level "
        "bootstrap interval (`bootstrap_low/high`) for comparison."
    )
    lines.append(
        "- **Emergent cluster richness (pooled per arm)** is the headline count "
        "plotted in the scenario-/requirement-variability figures (e.g. juicer "
        "5/5/6 scenarios, 84/73/80 e2e requirements). A trial-resample bootstrap "
        "of a *richness* statistic is **downward biased** (resampling 50 trials "
        "with replacement keeps only ~63% distinct trials and drops singleton "
        "concepts), so its percentile interval is reported as a "
        "**trial-composition stability range, NOT a symmetric 95% CI**, and it is "
        "listed among the stats without a valid symmetric CI. The **per-trial "
        "cluster count** metric is the valid-CI companion."
    )
    lines.append(
        "- **Degenerate / no-CI stats are identified explicitly** (next-to-last "
        "section): zero-variance counts (bootstrap collapses to a point), "
        "boundary proportions p=0 or p=1 (bootstrap degenerate; Wilson still "
        "informative), the pooled-richness stability range, and saturated "
        "cross-arm **Cochran's Q = 0, p = 1.0** ceiling/floor effects (e.g. the "
        "duplicate-outcome field, where no arm ever emits a duplicate)."
    )
    lines.append("")
    lines.append("## Headline results (95% CI)")
    lines.append("")
    lines.append(
        "Pooled cluster counts show the point (headline) with the bracketed "
        "trial-composition stability range. Entity match uses Wilson; occupancy "
        "and Hungarian one-to-one use bootstrap percentile (per-trial mean out of "
        "16 references, end-to-end stage)."
    )
    lines.append("")
    header = (
        "| Product | Arm | Scenario clusters (pooled) | Req clusters e2e (pooled) "
        "| Entity match e2e | Distinct occupancy e2e /16 | Hungarian 1-1 e2e /16 |"
    )
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|")
    for product in products:
        for arm in CONFIRMATORY_ARMS:
            lines.append(
                "| {product} | {arm} | {scen} | {req} | {match} | {occ} | {hun} |".format(
                    product=product,
                    arm=ARM_LABEL[arm],
                    scen=_pooled(_record(payload, product, arm, "scenario_cluster_richness_pooled")),
                    req=_pooled(_record(payload, product, arm, "requirement_cluster_richness_pooled_end")),
                    match=_pct_ci(_record(payload, product, arm, "entity_match_rate_end")),
                    occ=_count_ci(_record(payload, product, arm, "distinct_reference_occupancy_end")),
                    hun=_count_ci(_record(payload, product, arm, "hungarian_one_to_one_coverage_end")),
                )
            )
    lines.append("")
    lines.append(
        "The full per-metric table (all stages, scenario/isolated, fractions, SD, "
        "SE, medians, error-bar offsets) is in the JSON/CSV."
    )
    lines.append("")
    lines.append("## Error-bar rendering specification")
    lines.append("")
    lines.append(
        "For each figure below, add error bars by reading the listed JSON keys "
        "under `products.<product>.arms.<arm>.<metric>`. `err_low`/`err_high` are "
        "the asymmetric offsets to pass to matplotlib `yerr=[[err_low],[err_high]]`."
    )
    lines.append("")
    for product, figure_family in (
        ("juicer", "paper/figures/fixed_juicer"),
        ("gripper", "paper/figures/gripper_v3"),
    ):
        if product not in payload["products"]:
            continue
        prefix = "" if product == "juicer" else "gripper_"
        lines.append(f"### {product} (`{figure_family}/`)")
        lines.append("")
        lines.append("| Figure | Bar(s) | Metric JSON key | CI type | Asymmetric? |")
        lines.append("|---|---|---|---|---|")
        lines.append(
            f"| {prefix}fig01 A | scenario cluster richness | "
            "`scenario_cluster_richness_pooled` (`ci_low`/`ci_high`) | "
            "trial-composition **stability range** (not a 95% CI; downward-biased) "
            "-- or overlay `scenario_cluster_count` for a valid mean+/-CI | yes |"
        )
        lines.append(
            f"| {prefix}fig01 B | exact four-scenario coverage % | "
            "`exact_coverage_rate_scenario` (`wilson_low`/`wilson_high`) | Wilson | yes |"
        )
        lines.append(
            f"| {prefix}fig01 B | >=1 off-reference scenario % | "
            "`novelty_rate_scenario` (`wilson_low`/`wilson_high`) | Wilson | yes |"
        )
        lines.append(
            f"| {prefix}fig02 | e2e requirement cluster richness | "
            "`requirement_cluster_richness_pooled_end` (`ci_low`/`ci_high`) | "
            "stability range (not a 95% CI) -- valid companion "
            "`requirement_cluster_count_end` | yes |"
        )
        lines.append(
            f"| {prefix}fig02 | isolated requirement cluster richness | "
            "`requirement_cluster_richness_pooled_isolated` (`ci_low`/`ci_high`) | "
            "stability range (not a 95% CI) -- valid companion "
            "`requirement_cluster_count_isolated` | yes |"
        )
        lines.append(
            f"| {prefix}fig04 | entity threshold support | "
            "`entity_match_rate_end` (`wilson_low`/`wilson_high`) | Wilson | yes |"
        )
        lines.append(
            f"| {prefix}fig04 | threshold-graph reference reach /16 | "
            "`graph_reference_reach_end.fraction` (`ci_low`/`ci_high`) | "
            "bootstrap percentile | yes |"
        )
        lines.append(
            f"| {prefix}fig04 | nearest-medoid distinct occupancy /16 | "
            "`distinct_reference_occupancy_end.fraction` (`ci_low`/`ci_high`) | "
            "bootstrap percentile | yes |"
        )
        lines.append(
            f"| {prefix}fig04 | threshold max-cardinality one-to-one /16 | "
            "`hungarian_one_to_one_coverage_end.fraction` (`ci_low`/`ci_high`) | "
            "bootstrap percentile | yes |"
        )
        if product == "gripper":
            lines.append(
                "| gripper_fig04 (isolated panel) | support / occupancy / one-to-one | "
                "same keys with `_isolated` suffix (`entity_match_rate_isolated`, "
                "`distinct_reference_occupancy_isolated.fraction`, "
                "`hungarian_one_to_one_coverage_isolated.fraction`) | Wilson / "
                "bootstrap | yes |"
            )
            lines.append(
                "| gripper_fig03 | entity novelty per stage | "
                "`1 - entity_match_rate_{end,isolated}` (complement of Wilson "
                "bounds) | Wilson (on match) | yes |"
            )
        lines.append("")
    lines.append("## Stats without a valid symmetric 95% CI (explicitly excluded)")
    lines.append("")
    lines.append(
        "These are reported for transparency but must NOT be drawn as symmetric "
        "95% CIs:"
    )
    lines.append("")
    lines.append("| Category | Count | Examples |")
    lines.append("|---|---|---|")
    by_category: dict[str, list[str]] = defaultdict(list)
    for product in products:
        for flag in payload["products"][product]["stats_without_valid_symmetric_ci"]:
            by_category[flag["category"]].append(flag["metric"])
    for category in sorted(by_category):
        members = by_category[category]
        example = "; ".join(members[:3]) + (" ..." if len(members) > 3 else "")
        lines.append(f"| `{category}` | {len(members)} | {example} |")
    lines.append("")
    lines.append(
        "The canonical **Cochran's Q = 0, p = 1.0** ceiling/floor example is the "
        "cross-arm duplicate-outcome field: no arm ever produces a within-trial "
        "duplicate reference, so Q is undefined (reported 0) with p = 1.0 and no "
        "CI. Full Cochran's Q results are in the JSON under `cochran_q`."
    )
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append("- Per-trial coverage series: each product's `bipartite_coverage_trials.csv` (constrained mode).")
    lines.append("- Trial-level novelty/exact/duplicate: `*_confirmatory_statistics.json` `trial_outcomes`.")
    lines.append("- Emergent cluster recompute: frozen `experiment.sqlite3` embeddings + calibrated thresholds.")
    lines.append(f"- Generated at {payload['generated_at']}.")
    lines.append("")
    METHODS_MD.parent.mkdir(parents=True, exist_ok=True)
    METHODS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", choices=[*PRODUCTS, "both"], default="both")
    parser.add_argument("--n-resamples", type=int, default=N_RESAMPLES_DEFAULT)
    args = parser.parse_args()

    targets = list(PRODUCTS) if args.product == "both" else [args.product]
    payload: dict[str, Any] = {
        "study": "semantic repeatability confidence intervals",
        "generated_at": now_iso(),
        "embedding_model": EMBEDDING_MODEL,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_resamples": args.n_resamples,
        "seed_scheme": (
            "numpy default_rng([bootstrap_seed, k]) with k a deterministic "
            "per-metric counter incremented in a fixed (arm, stage, metric) order"
        ),
        "confidence_level": 0.95,
        "arms": list(CONFIRMATORY_ARMS),
        "thresholds": {
            product: {
                "scenario": PRODUCTS[product]["scenario_threshold"],
                "requirement": PRODUCTS[product]["requirement_threshold"],
            }
            for product in targets
        },
        "products": {},
    }
    for product in targets:
        print(f"[{product}] computing confidence intervals (n_resamples={args.n_resamples}) ...")
        payload["products"][product] = build_product(product, args.n_resamples)
        print(f"[{product}] done.")
    write_outputs(payload)
    write_methods_md(payload)
    print(f"Wrote {JSON_PATH}")
    print(f"Wrote {CSV_PATH}")
    print(f"Wrote {METHODS_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
