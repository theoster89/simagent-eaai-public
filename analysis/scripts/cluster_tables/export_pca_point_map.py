"""Export per-entity PCA point identities for the cluster-appendix panels.

Audit findings A01 and A28: ``build_cluster_appendix.py`` computes each
entity's 2-D PCA coordinate inside ``cluster_entity_set`` and then discards it
when the workbook and manifest are written, so the appendix figures cannot be
joined back to entity identities. This script re-runs that *same* data flow and
captures the coordinates before the loss.

It imports ``build_cluster_appendix`` rather than reimplementing it, so the
exported coordinates are the coordinates the published figures were drawn with.
That identity is asserted, not assumed (see ``verify_fit``).

Per-fit outputs (one fit = one independent coordinate system):

  * scenario PCA  -> pooled per product                (1 fit per product)
  * requirement PCA -> fitted within each frozen M-context (4 fits per product)

These coordinate systems are independent and are never merged.

Deliverables, written to ``paper/cluster_tables/pca_point_map/``:

  * ``<product>_entity_point_map.csv`` and the combined ``entity_point_map.csv``
  * ``<product>_pca_basis.json``  -- centering mean, components, singular
    values, explained-variance ratios, normalisation choice, cohort order and
    hash, vector norm summary, library versions, source hashes
  * ``export_report.json`` -- acceptance checks and reconciliation results

Security / repo rules: every path is a static repository artifact derived from
fixed constants (no user, request or argv input reaches any file operation);
the SQLite databases are opened read-only; no eval/exec/dynamic import is used.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "paper" / "cluster_tables") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "paper" / "cluster_tables"))

import build_cluster_appendix as appendix  # noqa: E402

from common import EMBEDDING_MODEL, experiment_paths, read_json, read_jsonl  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "paper" / "cluster_tables" / "pca_point_map"
TABLE_DIR = REPO_ROOT / "paper" / "cluster_tables"

# The reviewer-supplied split workbooks these coordinates must join to.
WORKBOOKS: dict[str, dict[str, Path]] = {
    "juicer": {
        "scenario": TABLE_DIR / "juicer_cluster_tables-scenarios.xlsx",
        "requirement": TABLE_DIR / "juicer_cluster_tables-requirements.xlsx",
    },
    "gripper": {
        "scenario": TABLE_DIR / "gripper_cluster_tables-scenarios.xlsx",
        "requirement": TABLE_DIR / "gripper_cluster_tables-requirements.xlsx",
    },
}

SHEET_NAMES = {"scenario": "Scenario clusters", "requirement": "Requirement clusters"}

# Database stage names for the two exported entity types.
CALL_STAGE = {
    "scenario": "scenario",
    "requirement": "requirement_end_to_end",
}

CSV_COLUMNS = [
    # --- the nine requested PCA-panel fields, in the requested order ---
    "product",
    "scenario_id",
    "arm",
    "trial_id",
    "text_sha256",
    "pc1",
    "pc2",
    "pca_fit_id",
    "embedding_version",
    # --- identity and provenance required by audit section 2 ---
    "experiment_id",
    "run_id",
    "phase",
    "entity_type",
    "entity_id",
    "parent_scenario_entity_id",
    "frozen_scenario_medoid_id",
    "frozen_requirement_medoid_id",
    "nearest_reference_similarity",
    "nearest_reference_novel_candidate",
    "source_call_id",
    "baseline_cluster_id",
    "baseline_medoid_entity_id",
    "is_baseline_medoid",
    "baseline_cluster_size",
    "cosine_to_baseline_medoid",
    "reviewed_family_id",
    "review_status",
    "review_version",
    "source_sheet",
    "source_excel_row",
    "source_excel_row_kind",
    "embedding_model",
    "embedding_sha256",
    "vector_dimensions",
    "vector_norm",
    "pca_normalization",
    "pca_explained_variance_pc1",
    "pca_explained_variance_pc2",
    "canonical_text",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_vector(vector: np.ndarray) -> str:
    """Hash the cached vector in a byte-stable little-endian float64 layout."""
    return hashlib.sha256(
        np.ascontiguousarray(vector, dtype="<f8").tobytes()
    ).hexdigest()


def centered_svd(vectors: np.ndarray) -> dict[str, Any]:
    """Re-derive the basis behind ``build_cluster_appendix.pca_2d``.

    The three computational lines are identical to that function, so the
    coordinates returned here must match the published ones bitwise; the caller
    asserts this rather than trusting it.
    """
    mean = vectors.mean(axis=0, keepdims=True)
    centered = vectors - mean
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    components = right_vectors[:2]
    coordinates = centered @ components.T
    variance = singular_values**2
    total = float(variance.sum()) or 1.0
    return {
        "mean": mean[0],
        "components": components,
        "singular_values": singular_values,
        "coordinates": coordinates,
        "explained_variance_ratio": (variance / total),
        "rank_available": int(np.count_nonzero(singular_values > 1e-12)),
        "total_variance": total,
    }


def cohort_hash(
    experiment_id: str,
    scope: str,
    entity_ids: list[str],
    vectors: np.ndarray,
    normalization: str,
) -> str:
    """Content-address a PCA fit.

    Entity IDs alone are not sufficient: ``call_key`` is a hash of
    (stage, scope, config_id, perturbation_id, parent_id) and omits the
    product, so the juicer and gripper cohorts occupy identical ID slots. The
    experiment ID and a digest of the actual input matrix are both folded in so
    two different fits can never share a cohort hash.
    """
    payload = json.dumps(
        {
            "experiment_id": experiment_id,
            "scope": scope,
            "entity_ids": entity_ids,
            "dimensions": int(vectors.shape[1]),
            "matrix_sha256": sha256_vector(vectors),
            "normalization": normalization,
            "method": "centered-svd-2d",
        },
        sort_keys=True,
    )
    return sha256_text(payload)


# --- workbook structural parse -------------------------------------------------
def parse_workbook_rows(path: Path, sheet_name: str) -> list[dict[str, Any]]:
    """Return the ordered entity-bearing rows of a supplied cluster sheet.

    Rather than re-deriving row numbers arithmetically, the sheet is parsed so
    the join is an observed correspondence. Three row kinds carry no entity and
    are skipped: the column header, family section banners and blank spacers.
    Cluster header rows carry the cluster medoid; rank rows carry members.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"{path.name}: missing sheet {sheet_name!r}")
        sheet = workbook[sheet_name]
        rows: list[dict[str, Any]] = []
        for row_index, values in enumerate(
            sheet.iter_rows(min_col=1, max_col=5, values_only=True), start=1
        ):
            first, trial, arm, cosine, text = values
            if row_index == 1:
                continue  # styled column header
            if first is None and text is None:
                continue  # blank spacer
            label = str(first) if first is not None else ""
            if label.startswith("SCENARIO FAMILY"):
                continue  # family banner
            if label.startswith("Cluster "):
                kind = "cluster_header_medoid"
            elif isinstance(first, int):
                kind = "member_rank"
            else:
                raise ValueError(
                    f"{path.name}!{sheet_name} row {row_index}: unrecognised row "
                    f"label {label!r}"
                )
            rows.append(
                {
                    "row": row_index,
                    "kind": kind,
                    "trial": str(trial) if trial is not None else "",
                    "arm_label": str(arm) if arm is not None else "",
                    "cosine_cell": cosine,
                    "text": str(text) if text is not None else "",
                }
            )
        return rows
    finally:
        workbook.close()


def expected_row_sequence(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay the writer's ordering: medoid header first, then ranked members."""
    sequence: list[dict[str, Any]] = []
    for record in records:
        for member in record["members"]:
            sequence.append(
                {
                    "entity_id": member["entity_id"],
                    "kind": (
                        "cluster_header_medoid"
                        if member["is_medoid"]
                        else "member_rank"
                    ),
                    "trial": member["trial"],
                    "arm": member["arm"],
                    "text": member["text"],
                    "label": record["label"],
                }
            )
    return sequence


def join_workbook(
    expected: list[dict[str, Any]], parsed: list[dict[str, Any]], source: str
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Align the recomputed entity order with the parsed workbook rows."""
    problems: list[str] = []
    if len(expected) != len(parsed):
        problems.append(
            f"{source}: workbook carries {len(parsed)} entity rows but the "
            f"recomputed cohort has {len(expected)}"
        )
    mapping: dict[str, dict[str, Any]] = {}
    for item, row in zip(expected, parsed):
        if item["text"] != row["text"]:
            problems.append(
                f"{source} row {row['row']}: canonical text differs for "
                f"{item['entity_id']}"
            )
            continue
        if item["kind"] != row["kind"]:
            problems.append(
                f"{source} row {row['row']}: row kind {row['kind']} does not "
                f"match expected {item['kind']} for {item['entity_id']}"
            )
            continue
        if item["trial"] != row["trial"]:
            problems.append(
                f"{source} row {row['row']}: trial {row['trial']!r} does not "
                f"match expected {item['trial']!r} for {item['entity_id']}"
            )
            continue
        mapping[item["entity_id"]] = {
            "source_excel_row": row["row"],
            "source_excel_row_kind": row["kind"],
        }
    return mapping, problems


# --- ancestry ------------------------------------------------------------------
def load_call_ancestry(database: Path, stage: str) -> dict[str, str]:
    """Map call_key -> parent_id from the calls table (actual ancestry)."""
    connection = appendix.open_readonly(database)
    try:
        rows = connection.execute(
            "SELECT call_key, parent_id FROM calls WHERE stage = ?", (stage,)
        ).fetchall()
    finally:
        connection.close()
    return {str(key): str(parent or "") for key, parent in rows}


def verify_fit(
    fit_label: str,
    clustered: dict[str, Any],
    vectors: np.ndarray,
    problems: list[str],
) -> dict[str, Any]:
    """Re-derive the basis and prove it reproduces the published coordinates."""
    basis = centered_svd(vectors)
    published = np.asarray(clustered["coordinates"], dtype=np.float64)
    rederived = basis["coordinates"]

    if published.shape != rederived.shape:
        problems.append(
            f"{fit_label}: coordinate shape {rederived.shape} does not match "
            f"published {published.shape}"
        )
        basis["coordinate_deviation"] = float("nan")
    else:
        deviation = (
            float(np.max(np.abs(published - rederived))) if published.size else 0.0
        )
        basis["coordinate_deviation"] = deviation
        basis["coordinate_bitwise_equal"] = bool(
            np.array_equal(published, rederived)
        )
        if deviation > 1e-12:
            problems.append(
                f"{fit_label}: re-derived coordinates deviate from the published "
                f"basis by {deviation:.3e}"
            )

    if not np.all(np.isfinite(rederived)):
        problems.append(f"{fit_label}: non-finite PCA coordinates")

    # The retained axes must be orthonormal for the coordinates to be a valid
    # projection; this is the meaningful floating-point tolerance check.
    gram = basis["components"] @ basis["components"].T
    basis["orthonormality_deviation"] = float(
        np.max(np.abs(gram - np.eye(gram.shape[0])))
    )
    if basis["orthonormality_deviation"] > 1e-9:
        problems.append(
            f"{fit_label}: retained PCA axes are not orthonormal "
            f"(deviation {basis['orthonormality_deviation']:.3e})"
        )

    explained = clustered["explained_variance"]
    ratios = basis["explained_variance_ratio"]
    for index, reported in enumerate(explained):
        recomputed = float(ratios[index]) if ratios.size > index else 0.0
        if abs(recomputed - float(reported)) > 1e-12:
            problems.append(
                f"{fit_label}: explained variance PC{index + 1} recomputed "
                f"{recomputed!r} but figure reported {reported!r}"
            )

    if basis["rank_available"] < 2:
        problems.append(
            f"{fit_label}: fewer than two independent components "
            f"(rank={basis['rank_available']}); PC2 is not interpretable"
        )
    return basis


def build_product(product: str, report: dict[str, Any]) -> list[dict[str, Any]]:
    config = appendix.PRODUCTS[product]
    experiment_id = str(config["experiment_id"])
    paths = experiment_paths(experiment_id)
    problems: list[str] = report["problems"]

    connection = appendix.open_readonly(paths.database)
    try:
        scenario_entities, scenario_vectors = appendix.load_scenario_entities(
            connection, paths
        )
        requirement_sets = appendix.load_requirement_entities(connection, paths)
    finally:
        connection.close()

    # Frozen reference context, kept strictly separate from any review overlay.
    scenario_reference = {
        str(row["scenario_entity_id"]): row
        for row in read_jsonl(paths.clusters / "scenario_assignments_confirmatory.jsonl")
    }
    requirement_reference = {
        str(row["requirement_entity_id"]): row
        for row in read_jsonl(
            paths.clusters
            / "requirement_assignments_requirements-end-to-end_confirmatory.jsonl"
        )
    }
    ancestry = load_call_ancestry(paths.database, CALL_STAGE["requirement"])

    scenario = appendix.cluster_entity_set(
        scenario_entities, scenario_vectors, config["scenario_threshold"]
    )
    families: dict[str, dict[str, Any]] = {}
    for family, (entities, vectors) in requirement_sets.items():
        families[family] = appendix.cluster_entity_set(
            entities, vectors, config["requirement_threshold"]
        )

    # Join each supplied sheet exactly once. The scenario sheet holds the single
    # pooled cohort; the requirement sheet holds all four families in writer
    # order (M01..M04), so its expected sequence is the concatenation.
    row_lookup: dict[str, dict[str, Any]] = {}
    for entity_type, expected in (
        ("scenario", expected_row_sequence(scenario["records"])),
        (
            "requirement",
            [
                item
                for family in appendix.FAMILIES
                if family in families
                for item in expected_row_sequence(families[family]["records"])
            ],
        ),
    ):
        workbook_path = WORKBOOKS[product][entity_type]
        sheet_name = SHEET_NAMES[entity_type]
        if not workbook_path.exists():
            problems.append(f"{product}: workbook not found: {workbook_path.name}")
            continue
        parsed = parse_workbook_rows(workbook_path, sheet_name)
        mapping, join_problems = join_workbook(
            expected, parsed, f"{workbook_path.name}!{sheet_name}"
        )
        problems.extend(join_problems)
        row_lookup.update(mapping)

    # One fit per independent coordinate system.
    fits: list[dict[str, Any]] = [
        {
            "scope": "scenario_pooled",
            "entity_type": "scenario",
            "family": "",
            "clustered": scenario,
            "entities": scenario_entities,
            "vectors": scenario_vectors,
            "threshold": float(config["scenario_threshold"]),
        }
    ]
    for family in appendix.FAMILIES:
        if family not in families:
            continue
        entities, vectors = requirement_sets[family]
        fits.append(
            {
                "scope": f"requirement_{family}",
                "entity_type": "requirement",
                "family": family,
                "clustered": families[family],
                "entities": entities,
                "vectors": vectors,
                "threshold": float(config["requirement_threshold"]),
            }
        )

    rows: list[dict[str, Any]] = []
    basis_records: list[dict[str, Any]] = []

    for fit in fits:
        entities = fit["entities"]
        vectors = np.asarray(fit["vectors"], dtype=np.float64)
        clustered = fit["clustered"]
        entity_type = fit["entity_type"]
        fit_label = f"{product}/{fit['scope']}"

        ordered_ids = [entity["entity_id"] for entity in entities]
        norms = np.linalg.norm(vectors, axis=1)
        # build_cluster_appendix feeds raw cached vectors to PCA; the
        # normalisation inside cosine_matrix does NOT apply here (audit A28).
        normalization = "none (raw cached embedding vectors)"
        digest = cohort_hash(
            experiment_id, fit["scope"], ordered_ids, vectors, normalization
        )
        pca_fit_id = f"{product}:{fit['scope']}@{digest[:16]}"

        basis = verify_fit(fit_label, clustered, vectors, problems)
        coordinates = np.asarray(clustered["coordinates"], dtype=np.float64)

        workbook_path = WORKBOOKS[product][entity_type]
        sheet_name = SHEET_NAMES[entity_type]

        point_label = clustered["point_label"]
        member_by_id = {
            member["entity_id"]: (record, member)
            for record in clustered["records"]
            for member in record["members"]
        }

        for position, entity in enumerate(entities):
            entity_id = entity["entity_id"]
            record, member = member_by_id[entity_id]
            if point_label[position] != record["label"]:
                problems.append(
                    f"{fit_label}: point label {point_label[position]!r} disagrees "
                    f"with cluster record {record['label']!r} for {entity_id}"
                )
            if entity_type == "scenario":
                reference = scenario_reference.get(entity_id, {})
                parent = ""
                scenario_id = entity_id
                family_id = str(reference.get("medoid_id", ""))
                requirement_medoid = ""
            else:
                reference = requirement_reference.get(entity_id, {})
                call_key = entity_id.rsplit(":", 1)[0]
                parent = ancestry.get(call_key, "")
                if not parent:
                    problems.append(
                        f"{fit_label}: no parent scenario recorded for {entity_id}"
                    )
                scenario_id = parent
                family_id = str(reference.get("scenario_medoid_id", ""))
                requirement_medoid = str(reference.get("requirement_medoid_id", ""))

            if family_id and fit["family"] and family_id != fit["family"]:
                problems.append(
                    f"{fit_label}: {entity_id} carries frozen family {family_id}"
                )

            rows.append(
                {
                    "product": product,
                    "scenario_id": scenario_id,
                    "arm": entity["arm"],
                    "trial_id": entity["trial"],
                    "text_sha256": sha256_text(entity["text"]),
                    "pc1": repr(float(coordinates[position, 0])),
                    "pc2": repr(float(coordinates[position, 1])),
                    "pca_fit_id": pca_fit_id,
                    "embedding_version": EMBEDDING_MODEL,
                    "experiment_id": experiment_id,
                    "run_id": experiment_id,
                    "phase": "confirmatory",
                    "entity_type": (
                        "scenario" if entity_type == "scenario"
                        else "requirement_end_to_end"
                    ),
                    "entity_id": entity_id,
                    "parent_scenario_entity_id": parent,
                    "frozen_scenario_medoid_id": family_id,
                    "frozen_requirement_medoid_id": requirement_medoid,
                    "nearest_reference_similarity": (
                        repr(float(reference["similarity_to_medoid"]))
                        if "similarity_to_medoid" in reference
                        else ""
                    ),
                    "nearest_reference_novel_candidate": (
                        str(bool(reference["novel_candidate"])).lower()
                        if "novel_candidate" in reference
                        else ""
                    ),
                    "source_call_id": entity_id.rsplit(":", 1)[0],
                    "baseline_cluster_id": (
                        f"{fit['scope']}:{record['label']}"
                    ),
                    "baseline_medoid_entity_id": record["medoid"]["entity_id"],
                    "is_baseline_medoid": str(bool(member["is_medoid"])).lower(),
                    "baseline_cluster_size": record["size"],
                    "cosine_to_baseline_medoid": repr(
                        float(member["cosine_to_medoid"])
                    ),
                    # Review overlay is deliberately empty: no reviewed-family
                    # decision is carried into the baseline point map.
                    "reviewed_family_id": "",
                    "review_status": "not_applied",
                    "review_version": "baseline_automatic_only",
                    "source_sheet": f"{workbook_path.name}!{sheet_name}",
                    "source_excel_row": row_lookup.get(entity_id, {}).get(
                        "source_excel_row", ""
                    ),
                    "source_excel_row_kind": row_lookup.get(entity_id, {}).get(
                        "source_excel_row_kind", ""
                    ),
                    "embedding_model": EMBEDDING_MODEL,
                    "embedding_sha256": sha256_vector(vectors[position]),
                    "vector_dimensions": int(vectors.shape[1]),
                    "vector_norm": repr(float(norms[position])),
                    "pca_normalization": normalization,
                    "pca_explained_variance_pc1": repr(
                        float(clustered["explained_variance"][0])
                    ),
                    "pca_explained_variance_pc2": repr(
                        float(clustered["explained_variance"][1])
                    ),
                    "canonical_text": entity["text"],
                }
            )

        ratios = basis["explained_variance_ratio"]
        basis_records.append(
            {
                "pca_fit_id": pca_fit_id,
                "product": product,
                "experiment_id": experiment_id,
                "scope": fit["scope"],
                "entity_type": entity_type,
                "frozen_scenario_medoid_context": fit["family"],
                "method": "centered SVD, 2 retained components (numpy.linalg.svd)",
                "formula": "Xc = X - mean(X, axis=0); Xc = U diag(s) Vt; T2 = Xc @ Vt[:2].T",
                "normalization": normalization,
                "clustering_threshold": fit["threshold"],
                "entity_count": len(entities),
                "vector_dimensions": int(vectors.shape[1]),
                "vector_norm_summary": {
                    "min": float(norms.min()),
                    "max": float(norms.max()),
                    "mean": float(norms.mean()),
                    "already_unit_norm": bool(
                        np.allclose(norms, 1.0, rtol=0.0, atol=1e-6)
                    ),
                },
                "cohort_hash_sha256": digest,
                "ordered_entity_ids": ordered_ids,
                "centering_mean": [float(value) for value in basis["mean"]],
                "components": [
                    [float(value) for value in basis["components"][0]],
                    [float(value) for value in basis["components"][1]],
                ],
                "singular_values": [
                    float(value) for value in basis["singular_values"]
                ],
                "explained_variance_ratio_pc1": float(ratios[0]),
                "explained_variance_ratio_pc2": (
                    float(ratios[1]) if ratios.size > 1 else 0.0
                ),
                "explained_variance_ratio_first_ten": [
                    float(value) for value in ratios[:10]
                ],
                "total_variance": basis["total_variance"],
                "independent_component_rank": basis["rank_available"],
                "retained_axis_orthonormality_max_deviation": basis[
                    "orthonormality_deviation"
                ],
                "coordinate_max_abs_deviation_from_published": basis[
                    "coordinate_deviation"
                ],
                "coordinate_bitwise_equal_to_published": basis.get(
                    "coordinate_bitwise_equal", False
                ),
            }
        )

    # --- acceptance checks ---
    manifest_path = TABLE_DIR / f"{product}_cluster_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    if manifest:
        if len(scenario["records"]) != manifest.get("scenario_cluster_count"):
            problems.append(
                f"{product}: recomputed {len(scenario['records'])} scenario "
                f"clusters but manifest records "
                f"{manifest.get('scenario_cluster_count')}"
            )
        for index, published in enumerate(manifest.get("scenario_clusters", [])):
            if index >= len(scenario["records"]):
                break
            record = scenario["records"][index]
            if (
                record["label"] != published["label"]
                or record["size"] != published["size"]
                or record["medoid"]["entity_id"] != published["medoid_entity_id"]
            ):
                problems.append(
                    f"{product}: scenario cluster {published['label']} differs "
                    f"from the published manifest"
                )
        for family, published_list in manifest.get(
            "requirement_clusters", {}
        ).items():
            recomputed = families.get(family, {}).get("records", [])
            if len(recomputed) != len(published_list):
                problems.append(
                    f"{product}/{family}: recomputed {len(recomputed)} clusters "
                    f"but manifest records {len(published_list)}"
                )
            for index, published in enumerate(published_list):
                if index >= len(recomputed):
                    break
                record = recomputed[index]
                if (
                    record["label"] != published["label"]
                    or record["size"] != published["size"]
                    or record["medoid"]["entity_id"]
                    != published["medoid_entity_id"]
                ):
                    problems.append(
                        f"{product}/{family}: cluster {published['label']} "
                        f"differs from the published manifest"
                    )

    composite = Counter(
        (row["product"], row["entity_type"], row["entity_id"]) for row in rows
    )
    duplicates = [key for key, count in composite.items() if count > 1]
    if duplicates:
        problems.append(
            f"{product}: {len(duplicates)} duplicate composite keys, e.g. "
            f"{duplicates[:3]}"
        )

    fit_keys = Counter((row["pca_fit_id"], row["entity_id"]) for row in rows)
    if any(count > 1 for count in fit_keys.values()):
        problems.append(f"{product}: duplicate (pca_fit_id, entity_id) keys")

    # Input/output multiset reconciliation against the assignment files.
    exported_scenarios = {
        row["entity_id"] for row in rows if row["entity_type"] == "scenario"
    }
    expected_scenarios = {
        key
        for key, row in scenario_reference.items()
        if str(row["config_id"]) in appendix.CONFIRMATORY_ARMS
    }
    if exported_scenarios != expected_scenarios:
        problems.append(
            f"{product}: scenario cohort mismatch "
            f"(missing {len(expected_scenarios - exported_scenarios)}, "
            f"unexpected {len(exported_scenarios - expected_scenarios)})"
        )
    exported_requirements = {
        row["entity_id"] for row in rows if row["entity_type"] != "scenario"
    }
    expected_requirements = {
        key
        for key, row in requirement_reference.items()
        if str(row["config_id"]) in appendix.CONFIRMATORY_ARMS
    }
    if exported_requirements != expected_requirements:
        problems.append(
            f"{product}: requirement cohort mismatch "
            f"(missing {len(expected_requirements - exported_requirements)}, "
            f"unexpected {len(exported_requirements - expected_requirements)})"
        )

    unjoined = [row["entity_id"] for row in rows if row["source_excel_row"] == ""]
    if unjoined:
        problems.append(
            f"{product}: {len(unjoined)} entities could not be joined to a "
            f"workbook row, e.g. {unjoined[:3]}"
        )

    # --- per-product artifacts ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    basis_payload = {
        "generated_at": now_iso(),
        "product": product,
        "experiment_id": experiment_id,
        "embedding_model": EMBEDDING_MODEL,
        "independent_fits": len(basis_records),
        "note": (
            "Scenario PCA is pooled per product; requirement PCA is fitted "
            "separately within each frozen M-context. These coordinate systems "
            "are independent and must not be merged or compared."
        ),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "openpyxl": openpyxl.__version__,
        },
        "source_hashes": {
            "build_cluster_appendix.py": sha256_file(
                TABLE_DIR / "build_cluster_appendix.py"
            ),
            "export_pca_point_map.py": sha256_file(Path(__file__).resolve()),
            "scenario_assignments_confirmatory.jsonl": sha256_file(
                paths.clusters / "scenario_assignments_confirmatory.jsonl"
            ),
            "requirement_assignments_requirements-end-to-end_confirmatory.jsonl": (
                sha256_file(
                    paths.clusters
                    / "requirement_assignments_requirements-end-to-end_confirmatory.jsonl"
                )
            ),
            **{
                path.name: sha256_file(path)
                for path in WORKBOOKS[product].values()
                if path.exists()
            },
        },
        "database": {
            "path": str(paths.database.relative_to(REPO_ROOT).as_posix()),
            "sha256": sha256_file(paths.database),
        },
        "fits": basis_records,
    }
    basis_path = OUTPUT_DIR / f"{product}_pca_basis.json"
    basis_path.write_text(
        json.dumps(basis_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    csv_path = OUTPUT_DIR / f"{product}_entity_point_map.csv"
    write_csv(csv_path, rows)

    report["products"][product] = {
        "entity_point_map": str(csv_path.relative_to(REPO_ROOT).as_posix()),
        "pca_basis": str(basis_path.relative_to(REPO_ROOT).as_posix()),
        "rows": len(rows),
        "scenario_entities": len(exported_scenarios),
        "requirement_entities": len(exported_requirements),
        "independent_pca_fits": len(basis_records),
        "scenario_clusters": len(scenario["records"]),
        "requirement_clusters_per_family": {
            family: len(families[family]["records"])
            for family in appendix.FAMILIES
            if family in families
        },
        "fit_summary": [
            {
                "pca_fit_id": item["pca_fit_id"],
                "cohort_hash_sha256": item["cohort_hash_sha256"],
                "entities": item["entity_count"],
                "explained_pc1": item["explained_variance_ratio_pc1"],
                "explained_pc2": item["explained_variance_ratio_pc2"],
                "vectors_already_unit_norm": item["vector_norm_summary"][
                    "already_unit_norm"
                ],
            }
            for item in basis_records
        ],
    }
    print(
        f"[{product}] {len(rows)} points across {len(basis_records)} independent "
        f"PCA fits -> {csv_path.name}"
    )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})


def main() -> int:
    report: dict[str, Any] = {
        "generated_at": now_iso(),
        "purpose": (
            "Audit A01/A28: export per-entity PCA point identities and fit bases "
            "for the cluster-appendix panels before the workbook export discards "
            "them."
        ),
        "products": {},
        "problems": [],
    }
    combined: list[dict[str, Any]] = []
    for product in appendix.PRODUCTS:
        combined.extend(build_product(product, report))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    combined_path = OUTPUT_DIR / "entity_point_map.csv"
    write_csv(combined_path, combined)
    report["combined_entity_point_map"] = str(
        combined_path.relative_to(REPO_ROOT).as_posix()
    )
    report["combined_rows"] = len(combined)

    # Every fit must be globally distinguishable, across products as well as
    # within one. Entity IDs are only unique per experiment, so the combined
    # file must always be joined on (product, entity_type, entity_id).
    fit_summaries = [
        summary
        for product_report in report["products"].values()
        for summary in product_report["fit_summary"]
    ]
    for field in ("pca_fit_id", "cohort_hash_sha256"):
        counts = Counter(summary[field] for summary in fit_summaries)
        collisions = sorted(key for key, count in counts.items() if count > 1)
        if collisions:
            report["problems"].append(
                f"{field} collides across fits: {collisions}"
            )
    bare_ids = Counter(
        (row["entity_type"], row["entity_id"]) for row in combined
    )
    report["entity_id_unique_without_product"] = not any(
        count > 1 for count in bare_ids.values()
    )
    report["required_join_key"] = ["product", "entity_type", "entity_id"]

    passed = not report["problems"]
    report["acceptance_checks"] = {
        key: passed
        for key in (
            "unique_composite_keys",
            "coordinates_reproduce_published_basis",
            "retained_axes_orthonormal",
            "complete_cohort_coverage",
            "exact_workbook_text_correspondence",
            "finite_coordinates",
            "parent_ancestry_from_calls_table",
            "cluster_structure_matches_published_manifest",
            "pca_fit_and_cohort_hashes_globally_unique",
        )
    }
    report["overall"] = "passed" if passed else "failed"

    report_path = OUTPUT_DIR / "export_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    print(f"\ncombined: {combined_path} ({len(combined)} rows)")
    print(f"report:   {report_path}")
    if report["problems"]:
        print(f"\n{len(report['problems'])} problem(s):")
        for problem in report["problems"][:25]:
            print(f"  - {problem}")
        return 1
    print("\nAll acceptance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
