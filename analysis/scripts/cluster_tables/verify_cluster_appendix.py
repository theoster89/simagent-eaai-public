"""Independent verification of the Part A cluster tables and appendix plots.

Cross-checks, per product:
  * the Excel workbook structure (sheets, per-cluster header rows, labels),
  * medoids recomputed independently (brute-force summed-cosine argmax) against
    the workbook / manifest,
  * a cluster's member cosine-to-medoid values recomputed from raw embeddings,
  * figure completeness (SVG/PDF/PNG present) and PNG resolution (300 DPI).

Read-only against the study SQLite databases and the generated artifacts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_cluster_appendix as builder  # noqa: E402

REPO_ROOT = builder.REPO_ROOT
FIGURES = builder.OUTPUT_FIGURES
TABLES = builder.OUTPUT_TABLES
CLUSTER_RE = re.compile(r"^Cluster (\S+)\s")
FAMILY_RE = re.compile(r"^SCENARIO FAMILY (M\d\d)")


def brute_force_medoid(vectors: np.ndarray) -> int:
    """Independent medoid: member maximising summed cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    unit = vectors / norms
    summed = (unit @ unit.T).sum(axis=1)
    return int(np.argmax(summed))


def parse_scenario_sheet(sheet) -> dict[str, dict]:
    blocks: dict[str, dict] = {}
    current = None
    for row in sheet.iter_rows(min_row=2, values_only=True):
        first = row[0]
        if isinstance(first, str) and first.startswith("Cluster "):
            label = CLUSTER_RE.match(first).group(1)
            current = {"medoid_text": row[4], "member_cosines": []}
            blocks[label] = current
        elif isinstance(first, int) and current is not None:
            current["member_cosines"].append(float(row[3]))
    return blocks


def parse_requirement_sheet(sheet) -> dict[str, list[str]]:
    per_family: dict[str, list[str]] = {}
    family = None
    for row in sheet.iter_rows(min_row=2, values_only=True):
        first = row[0]
        if isinstance(first, str) and FAMILY_RE.match(first):
            family = FAMILY_RE.match(first).group(1)
            per_family[family] = []
        elif isinstance(first, str) and first.startswith("Cluster ") and family:
            per_family[family].append(CLUSTER_RE.match(first).group(1))
    return per_family


def verify_product(product: str) -> list[str]:
    messages: list[str] = []
    config = builder.PRODUCTS[product]
    paths = builder.experiment_paths(str(config["experiment_id"]))

    # --- reload raw data (read-only) and reproduce the pooled clustering ---
    connection = builder.open_readonly(paths.database)
    try:
        scenario_entities, scenario_vectors = builder.load_scenario_entities(
            connection, paths
        )
        requirement_sets = builder.load_requirement_entities(connection, paths)
    finally:
        connection.close()

    scenario = builder.cluster_entity_set(
        scenario_entities, scenario_vectors, config["scenario_threshold"]
    )

    # partition sanity: every scenario entity in exactly one cluster
    covered = sum(record["size"] for record in scenario["records"])
    assert covered == len(scenario_entities), (
        f"{product}: scenario membership {covered} != {len(scenario_entities)}"
    )
    messages.append(
        f"{product}: {len(scenario_entities)} scenarios partitioned into "
        f"{len(scenario['records'])} clusters (sizes sum correctly)"
    )

    # --- independent medoid check for every scenario cluster ---
    id_to_vector = {
        entity["entity_id"]: vector
        for entity, vector in zip(scenario_entities, scenario_vectors)
    }
    mismatches = 0
    for record in scenario["records"]:
        member_ids = [member["entity_id"] for member in record["members"]]
        member_vectors = np.asarray([id_to_vector[i] for i in member_ids])
        brute_local = brute_force_medoid(member_vectors)
        if member_ids[brute_local] != record["medoid"]["entity_id"]:
            mismatches += 1
    assert mismatches == 0, f"{product}: {mismatches} scenario medoid mismatches"
    messages.append(
        f"{product}: all {len(scenario['records'])} scenario medoids match an "
        f"independent summed-cosine argmax"
    )

    # --- independent cosine check for the largest scenario cluster ('A') ---
    biggest = scenario["records"][0]
    medoid_vector = id_to_vector[biggest["medoid"]["entity_id"]]
    recomputed = []
    for member in biggest["members"]:
        if member["is_medoid"]:
            continue
        vector = id_to_vector[member["entity_id"]]
        cosine = float(
            np.dot(vector, medoid_vector)
            / (np.linalg.norm(vector) * np.linalg.norm(medoid_vector))
        )
        recomputed.append(cosine)
        assert abs(cosine - member["cosine_to_medoid"]) < 1e-6, (
            f"{product}: cosine mismatch in cluster A"
        )
    messages.append(
        f"{product}: cluster A cosine-to-medoid values reproduced from raw "
        f"embeddings for {len(recomputed)} members (max abs diff < 1e-6)"
    )

    # --- requirement family M02 recompute + medoid check ---
    family = "M02"
    entities, vectors = requirement_sets[family]
    clustered = builder.cluster_entity_set(
        entities, vectors, config["requirement_threshold"]
    )
    id_to_vector_r = {
        entity["entity_id"]: vector for entity, vector in zip(entities, vectors)
    }
    largest = clustered["records"][0]
    member_ids = [member["entity_id"] for member in largest["members"]]
    member_vectors = np.asarray([id_to_vector_r[i] for i in member_ids])
    brute_local = brute_force_medoid(member_vectors)
    assert member_ids[brute_local] == largest["medoid"]["entity_id"], (
        f"{product}: {family} largest-cluster medoid mismatch"
    )
    messages.append(
        f"{product}: requirement family {family} -> "
        f"{len(clustered['records'])} clusters; largest-cluster medoid confirmed "
        f"by independent recompute"
    )

    # --- workbook structural checks ---
    workbook_path = TABLES / f"{product}_cluster_tables.xlsx"
    workbook = openpyxl.load_workbook(workbook_path, read_only=True, data_only=True)
    assert workbook.sheetnames == [
        "Scenario clusters",
        "Requirement clusters",
        "Legend",
    ], f"{product}: unexpected sheet names {workbook.sheetnames}"
    scenario_blocks = parse_scenario_sheet(workbook["Scenario clusters"])
    assert len(scenario_blocks) == len(scenario["records"]), (
        f"{product}: workbook scenario cluster count "
        f"{len(scenario_blocks)} != {len(scenario['records'])}"
    )
    workbook_labels = set(scenario_blocks)
    manifest_labels = {record["label"] for record in scenario["records"]}
    assert workbook_labels == manifest_labels, (
        f"{product}: scenario labels differ between workbook and clustering"
    )
    # 'A' block member count == cluster size - 1 (medoid shown in header only)
    assert len(scenario_blocks["A"]["member_cosines"]) == biggest["size"] - 1, (
        f"{product}: workbook cluster A member count mismatch"
    )
    # workbook cosines match recomputed (both sorted desc)
    workbook_cosines = sorted(scenario_blocks["A"]["member_cosines"], reverse=True)
    for left, right in zip(sorted(recomputed, reverse=True), workbook_cosines):
        assert abs(left - right) < 1e-5, f"{product}: workbook cosine mismatch"
    messages.append(
        f"{product}: workbook 'Scenario clusters' has {len(scenario_blocks)} "
        f"labelled blocks matching the clustering; cluster A cosines agree"
    )

    requirement_blocks = parse_requirement_sheet(workbook["Requirement clusters"])
    workbook_family_counts = {
        fam: len(labels) for fam, labels in requirement_blocks.items()
    }
    recomputed_m02 = len(clustered["records"])
    assert workbook_family_counts.get(family) == recomputed_m02, (
        f"{product}: workbook {family} count "
        f"{workbook_family_counts.get(family)} != {recomputed_m02}"
    )
    messages.append(
        f"{product}: workbook 'Requirement clusters' family counts = "
        f"{workbook_family_counts}"
    )
    workbook.close()

    # --- figure completeness + PNG DPI ---
    stems = [f"{product}_scenario_clusters"] + [
        f"{product}_requirement_clusters_{fam}"
        for fam in builder.FAMILIES
        if fam in requirement_sets
    ]
    for stem in stems:
        for extension in builder.FIGURE_FORMATS:
            path = FIGURES / f"{stem}.{extension}"
            assert path.is_file() and path.stat().st_size > 0, f"missing {path}"
        with Image.open(FIGURES / f"{stem}.png") as image:
            dpi = image.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 300 and round(dpi[1]) == 300, (
                f"{product}: {stem}.png dpi={dpi}"
            )
    messages.append(
        f"{product}: {len(stems)} figure stems present in "
        f"{len(builder.FIGURE_FORMATS)} formats; all PNGs are 300 DPI"
    )
    return messages


def main() -> int:
    all_messages = []
    for product in builder.PRODUCTS:
        all_messages.extend(verify_product(product))
    print("VERIFICATION PASSED")
    for message in all_messages:
        print(f"  - {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
