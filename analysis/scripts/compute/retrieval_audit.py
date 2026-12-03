"""Retrieval-audit counts and similarity summaries, regenerated from the frozen RAG chunk records.

Reads the per-occurrence audit of the frozen retrieval-evidence snapshots shipped in
``analysis/data/rag_audit/`` (one row per retrieved chunk occurrence, with its similarity,
retrieval variable and tier) and reproduces:
  * Table B1: chunks in each of the four reported snapshots (scenario-stage
    ``ssi_rag_snapshot.json`` and requirement-stage ``ri_rag_bundles.json``, per product);
  * Section 4.3: chunks per product, median and maximum retrieved similarity, and the
    scenario-stage candidate counts (threshold-matched of raw results), the latter parsed
    from the retrieval log stored with each frozen snapshot in ``frozen_rag_artifacts.csv``.
    The juicer median is reported but not checked;
  * the similarity range of each retrieval tier in the frozen snapshots.

No model, API, embedding, network or corpus access; deterministic.
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "rag_audit"
OCCURRENCES_CSV = DATA / "rag_chunk_occurrences.csv"
ARTIFACTS_CSV = DATA / "frozen_rag_artifacts.csv"
OUTPUT_JSON = DATA / "retrieval_audit_regenerated.json"

EXPERIMENTS = {"juicer": "juicer_repeatability_v2", "gripper": "gripper_repeatability_v3"}
SNAPSHOTS = {"scenario": "ssi_rag_snapshot.json", "requirement": "ri_rag_bundles.json"}
LOG_RE = re.compile(r"(\d+) raw results, (\d+) threshold-matched results")

# Table B1: chunks per frozen snapshot.
PUBLISHED_TABLE_B1 = {("juicer", "scenario"): 37, ("juicer", "requirement"): 180,
                      ("gripper", "scenario"): 31, ("gripper", "requirement"): 181}
# Section 4.3: chunks, median and maximum similarity (3 dp), scenario-stage (matched, raw) candidates.
# None: not checked.
PUBLISHED_SECTION_4_3 = {"juicer": (217, None, 0.696, (37, 50)), "gripper": (212, 0.487, 0.620, (31, 50))}


def load_occurrences() -> dict[tuple[str, str], list[dict[str, Any]]]:
    wanted = {(experiment, artifact): (product, stage)
              for product, experiment in EXPERIMENTS.items() for stage, artifact in SNAPSHOTS.items()}
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with OCCURRENCES_CSV.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = wanted.get((row["experiment_id"], row["artifact"]))
            if key is not None:
                out[key].append({"similarity": float(row["similarity"]), "tier": row["tier"],
                                 "variable": row["retrieval_variable"]})
    return out


def scenario_log_counts() -> dict[str, tuple[int, int]]:
    counts = {}
    with ARTIFACTS_CSV.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for product, experiment in EXPERIMENTS.items():
                if row["experiment_id"] == experiment and row["artifact"] == SNAPSHOTS["scenario"]:
                    match = LOG_RE.search(row["retrieval_message"])
                    if match is None:
                        raise ValueError(f"{experiment}: no candidate counts in the stored retrieval log")
                    counts[product] = (int(match.group(2)), int(match.group(1)))
    return counts


def main() -> None:
    occurrences = load_occurrences()
    log_counts = scenario_log_counts()
    checks = 0
    failures: list[str] = []
    report: dict[str, Any] = {"table_b1": {}, "section_4_3": {}, "tier_similarity_ranges": {}}

    for (product, stage), want in PUBLISHED_TABLE_B1.items():
        got = len(occurrences[(product, stage)])
        report["table_b1"][f"{product}/{stage}"] = got
        checks += 1
        if got != want:
            failures.append(f"Table B1 {product} {stage}: regen={got} published={want}")
        print(f"  Table B1 {product:7s} {stage:11s} chunks {got}")

    for product, (chunks, median, maximum, candidates) in PUBLISHED_SECTION_4_3.items():
        similarities = [row["similarity"] for stage in SNAPSHOTS for row in occurrences[(product, stage)]]
        got = {"chunks": len(similarities), "median_similarity": statistics.median(similarities),
               "max_similarity": max(similarities), "scenario_candidates_matched_of_raw": list(log_counts[product])}
        report["section_4_3"][product] = got
        for value, target, label in ((got["chunks"], chunks, "chunks"), (round(got["median_similarity"], 3), median, "median"),
                                     (round(got["max_similarity"], 3), maximum, "maximum"),
                                     (tuple(got["scenario_candidates_matched_of_raw"]), candidates, "scenario candidates")):
            if target is None:
                continue
            checks += 1
            if value != target:
                failures.append(f"Section 4.3 {product} {label}: regen={value} published={target}")
        print(f"  Sec 4.3  {product:7s} chunks {got['chunks']} median {got['median_similarity']:.4f} "
              f"max {got['max_similarity']:.3f} scenario candidates {log_counts[product][0]}/{log_counts[product][1]}")

    tiers: dict[str, list[float]] = defaultdict(list)
    for rows in occurrences.values():
        for row in rows:
            tiers[row["tier"]].append(row["similarity"])
    for tier, values in sorted(tiers.items()):
        report["tier_similarity_ranges"][tier] = {"occurrences": len(values), "min": min(values), "max": max(values)}
        print(f"  tier {tier:6s} occurrences {len(values):3d} similarity {min(values):.3f}-{max(values):.3f}")

    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nTable B1 and Section 4.3 retrieval-audit values reproduced: {checks - len(failures)}/{checks} "
          f"[{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
