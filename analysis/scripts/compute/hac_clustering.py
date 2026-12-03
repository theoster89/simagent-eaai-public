"""Automatic HAC partitions regenerated from the shipped within-block cosine distances.

Re-runs average-linkage hierarchical clustering on each shipped distance block and cuts it at
the frozen product/entity threshold (cut height = 1 - threshold), exactly as the study did:
  scenario stage      -> one block per model arm
  requirement stages  -> one block per model arm x frozen scenario family (M01-M04)

Inputs:  analysis/data/repeatability/<experiment>/clusters/hac_distance_blocks.npz
         (keys ``<stage>__<arm>__<family>__{condensed,trials,entity_ids}``; scipy condensed
          1 - cosine distances; loaded with allow_pickle=False)
Checks:  (1) every regenerated partition is identical to the shipped threshold cluster labels
             ``<stage>_confirmatory_threshold_<t>_assignments.jsonl`` (matched by entity id);
         (2) the regenerated cluster count per arm equals ``observed_clusters`` stored in
             ``<experiment>/reports/<stage>_confirmatory_statistics.json`` (Table 5 HAC counts),
             whose Chao1 / Good-Turing / rarefaction values ``cluster_richness.py`` regenerates
             from the same labels.

Not re-executed: embedding the generated text with text-embedding-3-large (the distances are
shipped instead). Security note (workspace Secure-Python rules 1/11): repo-relative constant
paths; ``np.load(..., allow_pickle=False)``.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "hac_clustering_regenerated.json"
EXPERIMENTS = {
    "juicer_repeatability_v2": {
        "thresholds": {"scenario": 0.877206135, "requirement": 0.874759345},
        "labels": {"scenario": "0_877", "requirements-end-to-end": "0_875", "requirements-isolated": "0_875"},
    },
    "gripper_repeatability_v3": {
        "thresholds": {"scenario": 0.85015178, "requirement": 0.87878219},
        "labels": {"scenario": "0_850", "requirements-end-to-end": "0_879", "requirements-isolated": "0_879"},
    },
}
STAGES = ("scenario", "requirements-end-to-end", "requirements-isolated")


def stored_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                labels[str(row["entity_id"])] = str(row["cluster_id"])
    return labels


def partition(ids: list[str], labels: list[Any]) -> list[list[str]]:
    groups: dict[Any, list[str]] = defaultdict(list)
    for entity_id, label in zip(ids, labels):
        groups[label].append(entity_id)
    return sorted(sorted(group) for group in groups.values())


def main() -> None:
    report: dict[str, Any] = {}
    blocks_total = blocks_same = counts_total = counts_same = 0
    for experiment, config in EXPERIMENTS.items():
        report[experiment] = {}
        with np.load(DATA / experiment / "clusters" / "hac_distance_blocks.npz", allow_pickle=False) as archive:
            keys = sorted({name.rsplit("__", 1)[0] for name in archive.files})
            for stage in STAGES:
                cut = 1.0 - config["thresholds"]["scenario" if stage == "scenario" else "requirement"]
                shipped = stored_labels(DATA / experiment / "clusters"
                                        / f"{stage}_confirmatory_threshold_{config['labels'][stage]}_assignments.jsonl")
                stats = json.loads((DATA / experiment / "reports" / f"{stage}_confirmatory_statistics.json").read_text(encoding="utf-8"))
                observed = {str(r["config_id"]): int(r["observed_clusters"]) for r in stats.get("richness", [])}
                per_arm: dict[str, dict[str, Any]] = defaultdict(lambda: {"clusters": 0, "blocks": 0, "identical_blocks": 0})
                for key in (k for k in keys if k.startswith(f"{stage}__")):
                    _, arm, _family = key.split("__")
                    ids = archive[f"{key}__entity_ids"].tolist()
                    condensed = archive[f"{key}__condensed"]
                    labels = fcluster(linkage(condensed, method="average"), t=cut, criterion="distance").tolist() if len(ids) > 1 else [1] * len(ids)
                    regen = partition(ids, labels)
                    ref = partition(ids, [shipped.get(i, f"__missing__{i}") for i in ids])
                    entry = per_arm[arm]
                    entry["clusters"] += len(regen)
                    entry["blocks"] += 1
                    entry["identical_blocks"] += int(regen == ref)
                for arm, entry in sorted(per_arm.items()):
                    entry["stored_observed_clusters"] = observed.get(arm)
                    entry["count_matches_stored"] = entry["clusters"] == observed.get(arm)
                    blocks_total += entry["blocks"]
                    blocks_same += entry["identical_blocks"]
                    counts_total += 1
                    counts_same += int(entry["count_matches_stored"])
                    print(f"  {experiment:25s} {stage:24s} {arm:18s} clusters={entry['clusters']:4d} "
                          f"(stored {entry['stored_observed_clusters']}) identical partitions {entry['identical_blocks']}/{entry['blocks']}")
                report[experiment][stage] = dict(per_arm)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    ok = blocks_same == blocks_total and counts_same == counts_total
    print(f"\nIdentical partitions: {blocks_same}/{blocks_total} blocks; cluster counts = stored: {counts_same}/{counts_total} "
          f"[{'PASS' if ok else 'FAIL'}]\nwrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
