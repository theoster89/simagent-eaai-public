"""Cluster richness (Chao1, Good-Turing) and rarefaction, regenerated from shipped cluster labels.

Sanitized, self-contained port of ``richness``, ``expected_rarefaction`` and
``load_cluster_richness`` from the study's ``experiments/juicer_repeatability/statistics.py``.

Inputs (shipped experimental records, label/hash only -- no requirement text, no corpus,
no embeddings):
    analysis/data/repeatability/<experiment>/clusters/<stage>_confirmatory_threshold_<t>_assignments.jsonl
Each row: ``cluster_id``, ``config_id`` (model arm), ``entity_id`` (opaque SHA-256 of the
generated entity), ``scenario_medoid_id`` (reference scenario medoid label; empty for the
scenario stage).

Validation targets: the ``richness`` and ``rarefaction`` lists stored in
``<experiment>/reports/<stage>_confirmatory_statistics.json``.

Scope note: these labels are the *output* of embedding-based HAC at the frozen thresholds.
Richness/rarefaction are regenerated from the labels; the clustering step itself needs the
embedding model and is not re-executed here (see REPRODUCIBILITY.md).

Security note (workspace Secure-Python rule 1): input paths are repo-relative constants
resolved from ``__file__``; nothing is taken from user input / argv / env.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "cluster_richness_regenerated.json"

# experiment -> {stage: frozen threshold label used in the assignment file name}
EXPERIMENTS = {
    "juicer_repeatability_v2": {
        "scenario": "0_877",
        "requirements-end-to-end": "0_875",
        "requirements-isolated": "0_875",
    },
    "gripper_repeatability_v3": {
        "scenario": "0_850",
        "requirements-end-to-end": "0_879",
        "requirements-isolated": "0_879",
    },
}


def richness(cluster_ids: list[str]) -> dict[str, Any]:
    counts = Counter(cluster_ids)
    observed = len(counts)
    singleton_count = sum(value == 1 for value in counts.values())
    doubleton_count = sum(value == 2 for value in counts.values())
    chao1 = observed + (singleton_count * (singleton_count - 1)) / (2 * (doubleton_count + 1))
    sample_size = sum(counts.values())
    return {
        "observed_clusters": observed,
        "sample_size": sample_size,
        "singletons": singleton_count,
        "doubletons": doubleton_count,
        "chao1_bias_corrected": chao1,
        "good_turing_unseen_probability": singleton_count / sample_size if sample_size else None,
    }


def expected_rarefaction(cluster_ids: list[str], sample_size: int) -> float:
    counts = Counter(cluster_ids)
    total = sum(counts.values())
    if sample_size <= 0:
        return 0.0
    if sample_size >= total:
        return float(len(counts))

    def log_choose(n: int, k: int) -> float:
        if k < 0 or k > n:
            return -math.inf
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    denominator = log_choose(total, sample_size)
    expectation = 0.0
    for frequency in counts.values():
        if total - frequency < sample_size:
            absent_probability = 0.0
        else:
            absent_probability = math.exp(log_choose(total - frequency, sample_size) - denominator)
        expectation += 1.0 - absent_probability
    return expectation


def load_assignments(path: Path) -> dict[str, list[str]]:
    by_config: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                by_config[str(row["config_id"])].append(str(row["cluster_id"]))
    return by_config


def summarise(by_config: dict[str, list[str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries, curves = [], []
    for config_id, cluster_ids in sorted(by_config.items()):
        summaries.append({"config_id": config_id, **richness(cluster_ids)})
        total = len(cluster_ids)
        for sample_size in sorted({1, *range(10, total + 1, 10), total}):
            curves.append({
                "config_id": config_id,
                "sample_size": sample_size,
                "expected_clusters": expected_rarefaction(cluster_ids, sample_size),
            })
    return summaries, curves


def _same(regen: list[dict[str, Any]], stored: list[dict[str, Any]], key: tuple[str, ...], tol: float = 1e-9) -> bool:
    def index(rows: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
        return {tuple(row[k] for k in key): row for row in rows}

    a, b = index(regen), index(stored)
    if set(a) != set(b):
        return False
    for k, row in a.items():
        for field, value in row.items():
            other = b[k].get(field)
            if isinstance(value, float) or isinstance(other, float):
                if other is None or value is None or abs(float(value) - float(other)) > tol:
                    return False
            elif value != other:
                return False
    return True


def main() -> None:
    report: dict[str, Any] = {}
    all_pass = True
    for experiment, stages in EXPERIMENTS.items():
        report[experiment] = {}
        for stage, threshold in stages.items():
            path = DATA / experiment / "clusters" / f"{stage}_confirmatory_threshold_{threshold}_assignments.jsonl"
            stats_json = DATA / experiment / "reports" / f"{stage}_confirmatory_statistics.json"
            if not path.exists() or not stats_json.exists():
                print(f"  SKIP (missing input): {experiment}/{stage}")
                continue
            summaries, curves = summarise(load_assignments(path))
            stored = json.loads(stats_json.read_text(encoding="utf-8"))
            r_ok = _same(summaries, stored.get("richness", []), ("config_id",))
            c_ok = _same(curves, stored.get("rarefaction", []), ("config_id", "sample_size"))
            all_pass = all_pass and r_ok and c_ok
            report[experiment][stage] = {
                "richness": summaries, "rarefaction": curves,
                "matches_stored": {"richness": r_ok, "rarefaction": c_ok},
            }
            chao = ", ".join(f"{s['config_id']}={s['observed_clusters']}/{s['chao1_bias_corrected']:.1f}" for s in summaries)
            print(f"  {experiment:25s} {stage:24s} obs/Chao1 {chao}  "
                  f"richness[{'PASS' if r_ok else 'FAIL'}] rarefaction[{'PASS' if c_ok else 'FAIL'}]")
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll comparisons vs stored values: {'PASS' if all_pass else 'FAIL'}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
