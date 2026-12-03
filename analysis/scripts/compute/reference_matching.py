"""Per-trial reference matching rebuilt from the stored entity-reference similarities.

Each product's ``bipartite_coverage.json`` stores, for every trial, the cosine similarities
between the generated entities and the frozen reference medoids they may be compared with:
one block per frozen scenario family for requirements (four references each), one block of
four lifecycle references for scenarios, with the lifecycle-compatibility mask. From these
matrices, after checking their SHA-256 against the isolated-reference archive manifest, this
script re-derives every row of ``bipartite_coverage_trials.csv`` (Appendix D, Eqs. D.2-D.7):
  * admissible pairs: compatible pairs with similarity at or above the locked threshold, the
    thresholds being checked against the selected thresholds of the calibration records;
  * S_k (generated entities with an admissible pair), H_k (references with one), O_k (distinct
    nearest compatible references at or above the threshold), and the edge and allowed-pair
    counts;
  * M_k, the maximum number of admissible one-to-one pairs, found with Hopcroft-Karp
    (``scipy.sparse.csgraph.maximum_bipartite_matching``) rather than the study's lexicographic
    assignment, which also maximised total similarity among maximum matchings; the counts agree;
  * the historical maximum-total-similarity assignment count, thresholded after assignment.
Every rebuilt row is compared with the stored row. The Table 6 per-trial means (aligned
entities, O_k, H_k, M_k) and the Fig. 6 one-to-one percentages are then recomputed from the
rebuilt counts and checked against the manuscript, for example gripper GPT-4o one-to-one
coverage of 1.42 (end-to-end) and 9.04 (isolated) of the 16 references. Each generated entity
is also checked to have its text shipped, so a reader can inspect the matched requirements; for
the juicer single-call arm the shipped embedded text must also match its stored SHA-256 and the
family it was compared under.

Appendix D.2.1: an end-to-end requirement is compared with the references of the family its
parent scenario was assigned to. Comparing that family (the requirement's block) with the
parent's lifecycle-compatible reference (the scenario compatibility mask) recovers the
scenarios assigned to another reference; each must be that scenario's nearest reference.

The similarities come from ``text-embedding-3-large`` vectors, which are not distributed.
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from reference_alignment_tables import PUBLISHED_FIG_6, PUBLISHED_TABLE_6, REFERENCES, SCOPES, half_up

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data"
REPEATABILITY = DATA / "repeatability"
PRODUCTS = {
    "juicer": {
        "matrices": REPEATABILITY / "singlecall_assessment" / "reports" / "bipartite_coverage.json",
        "trials": REPEATABILITY / "singlecall_assessment" / "reports" / "bipartite_coverage_trials.csv",
        "calibration": REPEATABILITY / "juicer_repeatability_v1",
    },
    "gripper": {
        "matrices": REPEATABILITY / "gripper_repeatability_v3" / "reports" / "bipartite_coverage.json",
        "trials": REPEATABILITY / "gripper_repeatability_v3" / "reports" / "bipartite_coverage_trials.csv",
        "calibration": REPEATABILITY / "gripper_repeatability_v3",
    },
}
POINT_MAPS = {product: DATA / "cluster_tables" / "pca_point_map" / f"{product}_entity_point_map.csv" for product in PRODUCTS}
ISOLATED_RECORDS = {product: DATA / "exports" / "isolated_requirement_records" / f"isolated_requirement_records_{product}.csv"
                    for product in PRODUCTS}
SINGLECALL_RECORDS = DATA / "exports" / "singlecall_requirement_records" / "singlecall_requirement_records_juicer.csv"
# The isolated-reference archive pins both similarity files by SHA-256.
SIMILARITY_MANIFEST = DATA / "exports" / "isolated_reference_recompute" / "MANIFEST.json"
OUTPUT_JSON = REPEATABILITY / "cross_product_analysis" / "reference_matching_regenerated.json"
COUNTS = ("generated_node_count", "reference_node_count", "generated_node_support_count", "reference_node_coverage_count",
          "nearest_reference_occupancy_count", "threshold_maximum_cardinality_count", "maximum_similarity_hungarian_count",
          "edge_count", "allowed_pair_count")
# Single-call trials (juicer only) have no scenario stage, so no parent links.
SINGLECALL = "singlecall"
EXAMPLE = ("gripper", "gpt-4o_t0")
# Appendix D.2.1: scenarios assigned to their nearest rather than lifecycle reference, of all
# confirmatory end-to-end parent scenarios.
PUBLISHED_D_2_1 = {"juicer": (1, 600), "gripper": (5, 600)}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rebuild_trial(blocks: list[dict[str, Any]], threshold: float, mode: str) -> dict[str, int]:
    counts = dict.fromkeys(COUNTS, 0)
    nearest: set[str] = set()
    for block in blocks:
        generated, references = block["generated_entity_ids"], block["reference_ids"]
        shape = (len(generated), len(references))
        similarities = np.asarray(block["similarity_matrix"], dtype=np.float64).reshape(shape)
        allowed = (np.asarray(block["compatibility_matrix"], dtype=bool).reshape(shape) if mode == "constrained"
                   else np.ones(shape, dtype=bool))
        edges = allowed & (similarities >= threshold)
        counts["generated_node_count"] += shape[0]
        counts["reference_node_count"] += shape[1]
        counts["generated_node_support_count"] += int(edges.any(axis=1).sum())
        counts["reference_node_coverage_count"] += int(edges.any(axis=0).sum())
        counts["edge_count"] += int(edges.sum())
        counts["allowed_pair_count"] += int(allowed.sum())
        for row in range(shape[0]):
            columns = np.flatnonzero(allowed[row])
            if not len(columns):
                raise ValueError(f"{generated[row]}: no compatible reference")
            column = int(columns[np.argmax(similarities[row, columns])])
            if similarities[row, column] >= threshold:
                nearest.add(references[column])
        if edges.any():
            matched = maximum_bipartite_matching(csr_matrix(edges.astype(np.int8)), perm_type="column")
            counts["threshold_maximum_cardinality_count"] += int((matched >= 0).sum())
        if shape[0] and shape[1]:
            rows, columns = linear_sum_assignment(-np.where(allowed, similarities, -1.0e6))
            counts["maximum_similarity_hungarian_count"] += sum(
                bool(allowed[r, c] and similarities[r, c] >= threshold) for r, c in zip(rows, columns))
    counts["nearest_reference_occupancy_count"] = len(nearest)
    return counts


def shipped_texts_and_parents(product: str) -> tuple[set[str], dict[str, str]]:
    """Entity ids with shipped text, and each end-to-end requirement's parent scenario."""
    ids: set[str] = set()
    parents: dict[str, str] = {}
    with POINT_MAPS[product].open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["canonical_text"].strip():
                ids.add(row["entity_id"])
            if row["entity_type"] == "requirement_end_to_end":
                parents[row["entity_id"]] = row["parent_scenario_entity_id"]
    with ISOLATED_RECORDS[product].open("r", encoding="utf-8", newline="") as handle:
        ids.update(row["requirement_entity_id"] for row in csv.DictReader(handle) if row["requirement_text"].strip())
    return ids, parents


def singlecall_record_problems(trials: list[dict[str, Any]]) -> tuple[set[str], list[str]]:
    """Shipped single-call texts whose hash or family disagrees with the stored similarities."""
    blocks = {entity: block["block_id"] for trial in trials if trial["arm"] == SINGLECALL
              for block in trial["blocks"] for entity in block["generated_entity_ids"]}
    ids: set[str] = set()
    problems: list[str] = []
    with SINGLECALL_RECORDS.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            entity = row["requirement_entity_id"]
            if row["requirement_text"].strip():
                ids.add(entity)
            if hashlib.sha256(row["canonical_text"].encode("utf-8")).hexdigest() != row["text_sha256"]:
                problems.append(f"{entity}: canonical text hash")
            if blocks.get(entity) != row["scenario_cluster"]:
                problems.append(f"{entity}: family {row['scenario_cluster']} vs block {blocks.get(entity)}")
    return ids, problems


def reassigned_scenarios(trials: list[dict[str, Any]], parents: dict[str, str]) -> tuple[int, int, bool]:
    """Parent scenarios compared under a family other than their lifecycle reference."""
    lifecycle: dict[str, str | None] = {}
    nearest: dict[str, str] = {}
    families: dict[str, set[str]] = defaultdict(set)
    for trial in trials:
        for block in trial["blocks"]:
            if trial["stage"] == "scenario":
                shape = (len(block["generated_entity_ids"]), len(block["reference_ids"]))
                similarities = np.asarray(block["similarity_matrix"], dtype=np.float64).reshape(shape)
                compatible = np.asarray(block["compatibility_matrix"], dtype=bool).reshape(shape)
                for row, entity in enumerate(block["generated_entity_ids"]):
                    columns = np.flatnonzero(compatible[row])
                    lifecycle[entity] = block["reference_ids"][int(columns[0])] if len(columns) == 1 else None
                    nearest[entity] = block["reference_ids"][int(np.argmax(similarities[row]))]
            elif trial["stage"] == "requirements-end-to-end" and trial["arm"] != SINGLECALL:
                for entity in block["generated_entity_ids"]:
                    families[parents[entity]].add(block["block_id"])
    reassigned = [scenario for scenario, family in families.items() if family != {lifecycle[scenario]}]
    to_nearest = all(families[scenario] == {nearest[scenario]} for scenario in reassigned)
    return len(reassigned), len(families), to_nearest


def main() -> None:
    csv.field_size_limit(1 << 30)
    checks = 0
    failures: list[str] = []
    report: dict[str, Any] = {"thresholds": {}, "trial_rows": {}, "table_6": {}, "fig_6_juicer_end_to_end": {},
                              "appendix_d_2_1": {}, "texts": {}}
    rebuilt: dict[str, dict[tuple[str, str, str, str], dict[str, int]]] = {}

    pinned = {entry["arcname"]: entry["sha256"] for entry in load_json(SIMILARITY_MANIFEST)["files"]}
    for product, paths in PRODUCTS.items():
        digest = hashlib.sha256(paths["matrices"].read_bytes()).hexdigest()
        checks += 1
        if digest != pinned[f"02_similarity_matrices/{product}_bipartite_coverage.json"]:
            failures.append(f"{product} similarities: sha256 {digest[:12]} differs from the archive manifest")
        payload = load_json(paths["matrices"])
        thresholds = payload["thresholds"]
        for kind in ("scenario", "requirement"):
            selected = float(load_json(paths["calibration"] / f"{kind}_threshold_calibration.json")["selected"]["threshold"])
            report["thresholds"][f"{product}/{kind}"] = thresholds[kind]
            checks += 1
            if round(selected, 9) != round(thresholds[kind], 9):
                failures.append(f"{product} {kind} threshold: matrices={thresholds[kind]} calibration={selected}")

        rows: dict[tuple[str, str, str, str], dict[str, int]] = {}
        for trial in payload["similarity_matrices"]:
            stage = trial["stage"]
            threshold = thresholds["scenario" if stage == "scenario" else "requirement"]
            for mode in (("constrained", "unconstrained") if stage == "scenario" else ("constrained",)):
                rows[(stage, trial["arm"], trial["perturbation_id"], mode)] = rebuild_trial(trial["blocks"], threshold, mode)
        rebuilt[product] = rows

        stored_rows = 0
        mismatched: list[str] = []
        with paths["trials"].open("r", encoding="utf-8", newline="") as handle:
            for stored in csv.DictReader(handle):
                stored_rows += 1
                key = (stored["stage"], stored["arm"], stored["perturbation_id"], stored["compatibility_mode"])
                got = rows.get(key)
                if got is None or any(got[name] != int(stored[name]) for name in COUNTS):
                    mismatched.append("/".join(key))
        checks += 1
        if mismatched or stored_rows != len(rows):
            failures.append(f"{product} trial rows: {len(mismatched)} of {stored_rows} differ "
                            f"({len(rows)} rebuilt), first {mismatched[:3]}")
        report["trial_rows"][product] = {"stored": stored_rows, "rebuilt": len(rows), "differing": len(mismatched)}
        print(f"  {product:7s} trial rows rebuilt from similarities: {stored_rows - len(mismatched)}/{stored_rows} match "
              f"the stored counts (S, O, H, M, edges, allowed pairs, historical assignment)")

        texts, parents = shipped_texts_and_parents(product)
        if any(trial["arm"] == SINGLECALL for trial in payload["similarity_matrices"]):
            singlecall_texts, problems = singlecall_record_problems(payload["similarity_matrices"])
            texts |= singlecall_texts
            checks += 1
            if problems:
                failures.append(f"{product} single-call records: {len(problems)} problems, first {problems[:3]}")
            report["texts"][f"{product}/singlecall_record_problems"] = len(problems)
        generated = {entity for trial in payload["similarity_matrices"]
                     for block in trial["blocks"] for entity in block["generated_entity_ids"]}
        missing = sorted(generated - texts)
        checks += 1
        if missing:
            failures.append(f"{product}: {len(missing)} generated entities without shipped text, first {missing[:3]}")
        report["texts"][product] = {"generated_entities": len(generated), "generated_entities_without_text": len(missing)}
        print(f"  {product:7s} generated entities with shipped text: {len(generated) - len(missing)}/{len(generated)}")

        reassigned, scenarios, to_nearest = reassigned_scenarios(payload["similarity_matrices"], parents)
        report["appendix_d_2_1"][product] = {"reassigned": reassigned, "scenarios": scenarios, "all_to_nearest_reference": to_nearest}
        checks += 1
        if (reassigned, scenarios) != PUBLISHED_D_2_1[product] or not to_nearest:
            failures.append(f"Appendix D.2.1 {product}: rebuilt={reassigned}/{scenarios} (to nearest: {to_nearest}) "
                            f"published={PUBLISHED_D_2_1[product][0]}/{PUBLISHED_D_2_1[product][1]}")
        print(f"  {product:7s} Appendix D.2.1: {reassigned} of {scenarios} parent scenarios assigned to their nearest "
              f"reference instead of their lifecycle reference")

    for (product, scope), models in PUBLISHED_TABLE_6.items():
        for model, (aligned, occupancy, reach, one_to_one, _off_reference) in models.items():
            trials = [counts for (stage, arm, _, mode), counts in rebuilt[product].items()
                      if stage == scope and arm == model and mode == "constrained"]
            n = len(trials)
            got = {
                "trials": n,
                "aligned_entities": sum(t["generated_node_support_count"] for t in trials),
                "mean_occupancy": sum(t["nearest_reference_occupancy_count"] for t in trials) / n,
                "mean_graph_reach": sum(t["reference_node_coverage_count"] for t in trials) / n,
                "matched_pairs": sum(t["threshold_maximum_cardinality_count"] for t in trials),
            }
            got["mean_one_to_one"] = got["matched_pairs"] / n
            report["table_6"][f"{product}/{scope}/{model}"] = got
            for value, want, label in ((got["aligned_entities"], aligned, "aligned"), (half_up(got["mean_occupancy"]), occupancy, "occupancy"),
                                       (half_up(got["mean_graph_reach"]), reach, "reach"), (half_up(got["mean_one_to_one"]), one_to_one, "one-to-one")):
                checks += 1
                if value != want:
                    failures.append(f"Table 6 {product} {scope} {model} {label}: rebuilt={value} published={want}")

    for arm, percent in PUBLISHED_FIG_6.items():
        trials = [counts["threshold_maximum_cardinality_count"] for (stage, a, _, mode), counts in rebuilt["juicer"].items()
                  if stage == "requirements-end-to-end" and a == arm and mode == "constrained"]
        got = 100.0 * sum(trials) / len(trials) / REFERENCES
        report["fig_6_juicer_end_to_end"][arm] = got
        checks += 1
        if half_up(got, 1) != percent:
            failures.append(f"Fig. 6 {arm}: rebuilt={half_up(got, 1)} published={percent}")

    product, model = EXAMPLE
    for scope in SCOPES:
        got = report["table_6"][f"{product}/{scope}/{model}"]
        print(f"  {product} {model} {scope:24s}: {got['matched_pairs']} one-to-one pairs over {got['trials']} trials "
              f"= {got['mean_one_to_one']:.2f} of {REFERENCES} references")

    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nTable 6, Fig. 6, Appendix D.2.1 and Eqs. D.2-D.7 rebuilt from stored similarities: {checks - len(failures)}/{checks} "
          f"[{'PASS' if not failures else 'FAIL'}]")
    for failure in failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
