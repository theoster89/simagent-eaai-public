"""Clustering sensitivity checks regenerated from the shipped within-block cosine distances.

Recomputes, from ``hac_distance_blocks.npz`` (same block contract as ``hac_clustering.py``):
  (1) the shared- and product-threshold sweep of cluster counts for both products, three
      confirmatory models and three stages (Fig. 9; stored in
      ``cross_product_analysis/juicer_gripper_threshold_sensitivity.csv``);
  (2) the juicer end-to-end requirement sensitivity checks for the three workflow arms and
      the historical single-call arm (stored in
      ``singlecall_assessment/reports/clustering_sensitivity.json``):
        * average-linkage counts over the five-threshold sweep (Fig. 9 juicer panel),
        * average- versus complete-linkage counts at the locked threshold (Fig. A1),
        * similarity-graph connected components at the locked threshold (Appendix A.2 text);
  (3) the cross-product Spearman rank agreement of the three models (Fig. A3; stored in
      ``cross_product_analysis/juicer_gripper_cross_product_analysis.json``), from the
      regenerated cluster counts and the entity-match fractions of the shipped
      constrained-mode bipartite per-trial records.
Fig. A2 plots (K - Kref)/Kref at the calibrated thresholds, i.e. the counts that
``hac_clustering.py`` regenerates.

Cut height = 1 - threshold. Requirement blocks are clustered separately within each frozen
scenario family and the per-family counts are summed per arm; scenario blocks are one per arm.
Connected components join two entities of a block when their cosine similarity
(1 - distance) is at least the threshold.

Not re-executed: embedding the generated text (distances are shipped instead) and the
``text-embedding-3-small`` alternative, which the study never completed.
Security note (workspace Secure-Python rules 1/11): repo-relative constant paths;
``np.load(..., allow_pickle=False)``.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data" / "repeatability"
OUTPUT_JSON = DATA / "cross_product_analysis" / "threshold_sensitivity_regenerated.json"
BLOCKS = {
    "juicer": DATA / "juicer_repeatability_v2" / "clusters" / "hac_distance_blocks.npz",
    "gripper": DATA / "gripper_repeatability_v3" / "clusters" / "hac_distance_blocks.npz",
    "singlecall": DATA / "singlecall_assessment" / "clusters" / "hac_distance_blocks.npz",
}
BIPARTITE = {
    "juicer": DATA / "singlecall_assessment" / "reports" / "bipartite_coverage_trials.csv",
    "gripper": DATA / "gripper_repeatability_v3" / "reports" / "bipartite_coverage_trials.csv",
}
SWEEP_CSV = DATA / "cross_product_analysis" / "juicer_gripper_threshold_sensitivity.csv"
CROSS_JSON = DATA / "cross_product_analysis" / "juicer_gripper_cross_product_analysis.json"
JUICER_SENSITIVITY_JSON = DATA / "singlecall_assessment" / "reports" / "clustering_sensitivity.json"
THRESHOLDS = {
    "juicer": {"scenario": 0.877206135, "requirement": 0.874759345},
    "gripper": {"scenario": 0.85015178, "requirement": 0.87878219},
}
MODELS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
RANK_METRICS = {
    "scenario_cluster_count": ("clusters", "scenario"),
    "requirement_e2e_cluster_count": ("clusters", "requirements-end-to-end"),
    "requirement_isolated_cluster_count": ("clusters", "requirements-isolated"),
    "requirements-end-to-end_entity_match_fraction": ("match", "requirements-end-to-end"),
    "requirements-isolated_entity_match_fraction": ("match", "requirements-isolated"),
}


def load_blocks(path: Path) -> dict[tuple[str, str], list[np.ndarray]]:
    blocks: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    with np.load(path, allow_pickle=False) as archive:
        for key in sorted({name.rsplit("__", 1)[0] for name in archive.files}):
            stage, arm, _family = key.split("__")
            blocks[(stage, arm)].append(np.asarray(archive[f"{key}__condensed"], dtype=np.float64))
    return blocks


def cluster_count(condensed_blocks: list[np.ndarray], threshold: float, method: str) -> int:
    total = 0
    for condensed in condensed_blocks:
        if condensed.size == 0:
            total += 1
            continue
        tree = linkage(condensed, method=method)
        total += int(np.unique(fcluster(tree, t=1.0 - threshold, criterion="distance")).size)
    return total


def component_count(condensed_blocks: list[np.ndarray], threshold: float) -> int:
    total = 0
    for condensed in condensed_blocks:
        similarity = 1.0 - squareform(condensed)
        adjacency = csr_matrix(similarity >= threshold)
        total += int(connected_components(adjacency, directed=False)[0])
    return total


def entity_match_fraction(path: Path) -> dict[tuple[str, str], float]:
    supported: dict[tuple[str, str], float] = defaultdict(float)
    generated: dict[tuple[str, str], float] = defaultdict(float)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["compatibility_mode"] != "constrained":
                continue
            key = (r["stage"], r["arm"])
            supported[key] += float(r["generated_node_count"]) - float(r["unsupported_generated_count"])
            generated[key] += float(r["generated_node_count"])
    return {key: supported[key] / generated[key] for key in generated}


class Checker:
    def __init__(self) -> None:
        self.total = 0
        self.failures: list[str] = []

    def same(self, label: str, got: Any, want: Any, tol: float = 1e-9) -> None:
        self.total += 1
        ok = abs(float(got) - float(want)) <= tol if isinstance(want, float) else got == want
        if not ok:
            self.failures.append(f"{label}: regen={got} stored={want}")


def main() -> None:
    blocks = {name: load_blocks(path) for name, path in BLOCKS.items()}
    check = Checker()
    report: dict[str, Any] = {"cross_product_sweep": [], "juicer_requirement_sensitivity": {}, "rank_agreement": []}

    with SWEEP_CSV.open("r", encoding="utf-8", newline="") as handle:
        sweep_rows = list(csv.DictReader(handle))
    for r in sweep_rows:
        threshold = float(r["threshold"])
        count = cluster_count(blocks[r["product"]][(r["stage"], r["model"])], threshold, "average")
        label = f"sweep {r['product']}/{r['stage']}/{r['model']}@{r['threshold']}"
        check.same(label, count, int(r["cluster_count"]))
        report["cross_product_sweep"].append({**r, "cluster_count_regenerated": count})
    sweep_ok = len(check.failures)
    print(f"(1) cross-product threshold sweep: {len(sweep_rows) - sweep_ok}/{len(sweep_rows)} cluster counts match")

    stored = json.loads(JUICER_SENSITIVITY_JSON.read_text(encoding="utf-8"))
    locked = float(stored["primary_method"]["threshold"])
    arms = {model: blocks["juicer"][("requirements-end-to-end", model)] for model in MODELS}
    arms["singlecall"] = blocks["singlecall"][("requirements-singlecall", "singlecall")]
    before = len(check.failures)
    juicer: dict[str, Any] = {"locked_threshold": locked, "average": {}, "complete": {}, "components": {}, "sweep": {}}
    for arm, arm_blocks in arms.items():
        juicer["average"][arm] = cluster_count(arm_blocks, locked, "average")
        juicer["complete"][arm] = cluster_count(arm_blocks, locked, "complete")
        juicer["components"][arm] = component_count(arm_blocks, locked)
        check.same(f"primary average {arm}", juicer["average"][arm], stored["primary_method"]["cluster_counts"][arm])
        check.same(f"complete linkage {arm}", juicer["complete"][arm], stored["checks"]["linkage_sensitivity"]["complete_cluster_counts"][arm])
        check.same(f"connected components {arm}", juicer["components"][arm], stored["checks"]["density_or_graph_alternative"]["cluster_counts"][arm])
    for result in stored["checks"]["threshold_sweep"]["results"]:
        threshold = float(result["threshold"])
        juicer["sweep"][f"{threshold:.9f}"] = {}
        for arm, arm_blocks in arms.items():
            count = cluster_count(arm_blocks, threshold, "average")
            juicer["sweep"][f"{threshold:.9f}"][arm] = count
            check.same(f"juicer sweep {arm}@{threshold}", count, result["average_linkage_cluster_counts"][arm])
    report["juicer_requirement_sensitivity"] = juicer
    n_juicer = 3 * len(arms) + len(stored["checks"]["threshold_sweep"]["results"]) * len(arms)
    print(f"(2) juicer requirement sensitivity (3 workflow arms + single-call): "
          f"{n_juicer - (len(check.failures) - before)}/{n_juicer} values match")
    for arm in arms:
        print(f"      {arm:18s} average {juicer['average'][arm]:4d}  complete {juicer['complete'][arm]:4d}  "
              f"components {juicer['components'][arm]:3d}")

    match = {product: entity_match_fraction(path) for product, path in BIPARTITE.items()}
    before = len(check.failures)
    n_rank = 0
    cross = json.loads(CROSS_JSON.read_text(encoding="utf-8"))
    for entry in cross["rank_agreement"]:
        metric = entry["metric"]
        if metric not in RANK_METRICS:
            report["rank_agreement"].append({"metric": metric, "status": "not_recomputed"})
            print(f"      rank agreement {metric}: not recomputed")
            continue
        kind, stage = RANK_METRICS[metric]
        values = {}
        for product in ("juicer", "gripper"):
            if kind == "clusters":
                threshold = THRESHOLDS[product]["scenario" if stage == "scenario" else "requirement"]
                values[product] = [cluster_count(blocks[product][(stage, m)], threshold, "average") for m in entry["models_in_fixed_order"]]
            else:
                values[product] = [match[product][(stage, m)] for m in entry["models_in_fixed_order"]]
            for got, want, m in zip(values[product], entry[f"{product}_values"], entry["models_in_fixed_order"]):
                check.same(f"rank {metric} {product} {m}", got, float(want) if kind == "match" else int(want))
                n_rank += 1
        rho = float(spearmanr(values["juicer"], values["gripper"]).statistic)
        check.same(f"rank {metric} spearman rho", rho, float(entry["spearman_rho"]))
        n_rank += 1
        report["rank_agreement"].append({"metric": metric, "values": values, "spearman_rho": rho, "stored_spearman_rho": entry["spearman_rho"]})
        print(f"      rank agreement {metric:46s} rho={rho:+.3f} (stored {entry['spearman_rho']:+.3f})")
    print(f"(3) cross-product rank agreement: {n_rank - (len(check.failures) - before)}/{n_rank} values match")

    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll checks: {check.total - len(check.failures)}/{check.total} [{'PASS' if not check.failures else 'FAIL'}]")
    for failure in check.failures[:40]:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
